# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker side of serialized, fence-acknowledged layer-prefix repair."""

import hashlib
import time
from typing import TYPE_CHECKING

import torch

from vllm.v1.core.layerwise_recovery import layer_number, recovery_enabled
from vllm.v1.outputs import ModelRunnerOutput

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def filter_recovery_attn_groups(attn_groups, end_layer: int):
    return [
        [
            group
            for group in groups
            if all(layer_number(name) < end_layer for name in group.layer_names)
        ]
        for groups in attn_groups
    ]


def _page_digests(
    runner: "GPUModelRunner", checks: list[tuple[int, int]]
) -> list[bytes]:
    # Use the same singleton views and byte widths as the GPU -> CPU copy.
    connector = runner.kv_connector.kv_connector
    handler = connector.connector_worker.worker._store_handler
    result = []
    for gid, block_id in checks:
        (ref,) = handler.layer_refs_per_group[gid]
        data = handler.src_tensors[ref.tensor_idx][block_id, : ref.page_size_bytes]
        if data.element_size() != 1 or data.numel() != ref.page_size_bytes:
            raise ValueError("Invalid singleton recovery page")
        result.append(hashlib.sha256(data.cpu().numpy()).digest())
    return result


def execute_recovery(
    runner: "GPUModelRunner",
    scheduler_output: "SchedulerOutput",
    input_batch: "InputBatch",
    model_inputs: dict,
) -> ModelRunnerOutput:
    """Return an acknowledgement only after all queued GPU writes complete."""
    end_layer = scheduler_output.layerwise_recovery_end_layer
    if not recovery_enabled(runner.vllm_config) or end_layer is None:
        raise ValueError("Unexpected layerwise recovery subbatch")
    if len(input_batch.req_ids) != 1:
        raise ValueError("Layerwise recovery requires an isolated request")
    rid = input_batch.req_ids[0]
    started = time.perf_counter_ns()
    started_cpu = time.thread_time_ns()
    error = None
    try:
        language_model = getattr(runner.model, "language_model", runner.model)
        language_model.model.forward_prefix(
            model_inputs["input_ids"],
            model_inputs["positions"],
            end_layer,
            inputs_embeds=model_inputs.get("inputs_embeds"),
        )
        runner.postprocess_num_computed_tokens(input_batch)
        # Aligned chunks need no post-copy, and upper layers must not be copied.
        runner.model_state.postprocess_state(input_batch.idx_mapping, 0)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:1000]
    runner.kv_connector.finish_forward()
    kv_output = runner.kv_connector.post_forward(scheduler_output.finished_req_ids)
    runner.step_timing.forward_end()
    enqueued = time.perf_counter_ns()
    enqueued_cpu = time.thread_time_ns()
    # A failing fence raises, withholding the ack and quarantining the lease.
    torch.accelerator.synchronize()
    completed = time.perf_counter_ns()
    completed_cpu = time.thread_time_ns()
    digests = None
    if error is None and scheduler_output.layerwise_recovery_checks:
        try:
            digests = _page_digests(runner, scheduler_output.layerwise_recovery_checks)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:1000]
    verified = time.perf_counter_ns()
    if scheduler_output.layerwise_recovery_last_chunk or error is not None:
        runner._remove_request(rid)
    return ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        kv_connector_output=kv_output,
        layerwise_recovery_completed=rid,
        layerwise_recovery_error=error,
        layerwise_recovery_digests=digests,
        layerwise_recovery_timings={
            "repair_enqueue_ns": enqueued - started,
            "repair_fence_ns": completed - enqueued,
            "repair_digest_ns": verified - completed,
            "repair_enqueue_cpu_ns": enqueued_cpu - started_cpu,
            "repair_fence_cpu_ns": completed_cpu - enqueued_cpu,
        },
    )
