# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native allocator/scheduler contracts; these tests never initialize CUDA."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.layerwise_recovery import (
    LayerwiseCacheRecovery,
    recovery_enabled,
    validate_recovery_config,
)
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test


@pytest.fixture(
    params=((False, False), (True, False)),
    ids=("native-allocation", "batch-allocation"),
)
def cache(request):
    batch_allocation, depth_first_eviction = request.param
    full = FullAttentionSpec(
        block_size=4, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    linear = MambaSpec(
        block_size=4,
        shapes=((16, 3), (1, 4, 4)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=full.page_size_bytes,
        mamba_cache_mode="align",
    )
    groups = [
        KVCacheGroupSpec([f"model.layers.{i}.attn"], full if i % 4 == 3 else linear)
        for i in range(8)
    ]
    config = KVCacheConfig(
        num_blocks=96,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )
    manager = KVCacheManager(config, 32, 4, 4, enable_caching=True)
    manager.coordinator.batch_layer_allocation = batch_allocation
    recovery = LayerwiseCacheRecovery(
        manager, max_chunk_tokens=4, depth_first_eviction=depth_first_eviction
    )
    yield manager, recovery
    if recovery.active is not None:
        recovery.active.in_flight = False  # Fake worker has no GPU writes.
        recovery.forget(recovery.active.request.request_id)
    recovery.finish_handoff()
    assert all(
        block.is_null or block.ref_cnt == 0 for block in manager.block_pool.blocks
    )
    assert manager.block_pool.get_num_free_blocks() == 95
    assert not torch.cuda.is_initialized()


def request(rid="target", tokens=9):
    req = Request(rid, list(range(tokens)), SamplingParams(max_tokens=2), None)
    req.block_hashes = [BlockHash(bytes([i + 1]) * 32) for i in range(tokens // 4)]
    return req


def seed(manager, req, *, low=0, high=8, tokens=8):
    pool = manager.block_pool
    for gid, group in enumerate(manager.kv_cache_config.kv_cache_groups):
        if not low <= gid < high:
            continue
        n = tokens // 4
        blocks = (
            pool.get_new_blocks(n)
            if isinstance(group.kv_cache_spec, FullAttentionSpec)
            else [pool.null_block] * (n - 1) + pool.get_new_blocks(1)
        )
        pool.cache_full_blocks(req, blocks, 0, n, 4, gid)
        pool.free_blocks(b for b in blocks if not b.is_null)


def ack(req, error=None):
    return ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        layerwise_recovery_completed=req.request_id,
        layerwise_recovery_error=error,
    )


def test_repair_stays_unpublished_until_last_fenced_chunk_and_native_apc_resumes(cache):
    manager, recovery = cache
    req = request()
    seed(manager, req, low=4)
    before = recovery._hits(req, 8)
    first = recovery.schedule(req)
    lease = recovery.active
    assert first.layerwise_recovery_end_layer == 4
    assert first.total_num_scheduled_tokens == 4
    assert not first.layerwise_recovery_last_chunk
    assert req.num_computed_tokens == 0
    assert all(b.ref_cnt > 0 for b in lease.retained)
    assert not any(b.block_hash for b in lease.allocated)
    recovery.complete(first, ack(req))
    assert manager.get_computed_blocks(req)[1] == 0
    second = recovery.schedule(req)
    assert second.scheduled_cached_reqs.num_computed_tokens == [4]
    assert second.layerwise_recovery_last_chunk
    recovery.complete(second, ack(req))
    assert recovery.active is None and recovery.handoff is lease
    recovery.finish_handoff(set())
    assert recovery.handoff is lease
    assert all(b.ref_cnt > 0 for b in lease.retained)
    hits, tokens, _ = manager.get_computed_blocks(req)
    assert tokens == 8
    assert all(list(hits.blocks[gid]) == before[gid][0] for gid in range(4, 8))
    # Native admission acquires references before the handoff drops its pins.
    assert manager.allocate_slots(req, 1, tokens, hits) is not None
    recovery.finish_handoff({req.request_id})
    assert recovery.stats["handoffs_admitted"] == 1
    assert recovery.stats["handoff_native_cached_tokens"] == 8
    assert all(b.ref_cnt > 0 for b in lease.retained)
    manager.free(req)
    assert recovery.stats["repair_layer_tokens"] == 32
    assert recovery.stats["skipped_upper_layer_tokens"] == 32


def test_low_pages_can_have_a_different_owner_before_new_repair_destinations(cache):
    manager, recovery = cache
    req = request()
    seed(manager, req)
    pool = manager.block_pool
    victims = [
        b for blocks, _ in recovery._hits(req, 8)[:4] for b in blocks if not b.is_null
    ]
    old_ids = {b.block_id for b in victims}
    pool.touch(victims)
    pool.evict_blocks(old_ids)
    pool.free_blocks(victims)
    pressure = pool.get_new_blocks(len(old_ids))
    try:
        assert {b.block_id for b in pressure} == old_ids
        recovery.schedule(req)
        lease = recovery.active
        assert not old_ids.intersection(b.block_id for b in lease.allocated)
        assert all(b.ref_cnt == 1 for b in pressure)
    finally:
        pool.free_blocks(pressure)


def test_depth_policy_preserves_pinned_pages_and_prefers_low_depth_over_lru(cache):
    manager, recovery = cache
    req = request()
    seed(manager, req, low=7)
    seed(manager, req, low=0, high=1)
    pool = manager.block_pool
    low = recovery._hits(req, 8)[0][0][-1]
    upper = recovery._hits(req, 8)[7][0]
    bare = pool.get_new_blocks(pool.get_num_free_blocks() - 3)
    try:
        selected = pool.get_new_blocks(1)
        assert selected == [low]
        assert all(b.block_hash is not None for b in upper)
        pool.free_blocks(selected)
        pool.touch(upper)
        try:
            assert not {
                b.block_id for b in pool.free_block_queue.get_all_free_blocks()
            }.intersection(b.block_id for b in upper)
        finally:
            pool.free_blocks(upper)
    finally:
        pool.free_blocks(bare)


def test_insufficient_headroom_falls_back_without_pins_or_publication(cache):
    manager, recovery = cache
    req = request()
    seed(manager, req, low=4)
    pressure = manager.block_pool.get_new_blocks(
        manager.block_pool.get_num_free_blocks() - 5
    )
    try:
        assert recovery.schedule(req) is None
        assert recovery.active is None
        assert recovery.stats["allocation_fallbacks"] > 0
    finally:
        manager.block_pool.free_blocks(pressure)


@pytest.mark.parametrize("during_flight", [False, True])
def test_cancellation_releases_only_after_acknowledged_gpu_completion(
    cache, during_flight
):
    manager, recovery = cache
    req = request()
    seed(manager, req, low=4)
    output = recovery.schedule(req)
    lease = recovery.active
    if not during_flight:
        recovery.complete(output, ack(req))
    recovery.forget(req.request_id)
    if during_flight:
        assert recovery.active is lease
        assert all(b.ref_cnt > 0 for b in lease.allocated)
        recovery.complete(output, ack(req))
    assert recovery.active is None
    assert not any(b.block_hash for b in lease.allocated)
    assert manager.get_computed_blocks(req)[1] == 0


def test_failed_gpu_fence_ack_is_quarantined_not_published(cache):
    manager, recovery = cache
    req = request()
    seed(manager, req, low=4)
    output = recovery.schedule(req)
    lease = recovery.active
    with pytest.raises(RuntimeError, match="fence acknowledgement"):
        recovery.complete(output, ModelRunnerOutput(req_ids=[], req_id_to_index={}))
    assert recovery.active is lease and lease.in_flight
    assert not any(b.block_hash for b in lease.allocated)
    assert all(b.ref_cnt > 0 for b in lease.allocated)


def test_compute_failure_with_successful_fence_returns_to_native_cold_path(cache):
    manager, recovery = cache
    req = request()
    seed(manager, req, low=4)
    output = recovery.schedule(req)
    result = ack(req, "injected compute failure")
    result.layerwise_recovery_timings = {"repair_fence_ns": 1234}
    recovery.complete(output, result)
    assert recovery.active is None
    assert recovery.stats["repair_fence_ns"] == 1234
    assert recovery.stats["repair_attempted_subbatches"] == 1
    assert recovery.stats["repair_layer_tokens"] == 0
    assert recovery.schedule(req) is None
    assert manager.get_computed_blocks(req)[1] == 0


def test_partial_publication_failure_removes_all_published_destinations(cache):
    manager, recovery = cache
    req = request()
    seed(manager, req, low=4)
    recovery.max_chunk_tokens = 8
    output = recovery.schedule(req)
    lease = recovery.active
    original = manager.block_pool.cache_full_blocks
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected publication failure")
        return original(*args, **kwargs)

    with patch.object(manager.block_pool, "cache_full_blocks", side_effect=fail_second):
        recovery.complete(output, ack(req))
    assert recovery.active is None
    assert recovery.stats["publication_fallbacks"] == 1
    assert all(b.block_hash is None for b in lease.allocated)
    assert manager.get_computed_blocks(req)[1] == 0


def test_scheduler_routes_repair_without_advancing_user_or_other_running_request(cache):
    manager, recovery = cache
    req = request()
    seed(manager, req, low=4)
    scheduler = object.__new__(Scheduler)
    scheduler.current_step = 0
    scheduler._pause_state = PauseState.UNPAUSED
    scheduler.layerwise_recovery = recovery
    scheduler.waiting = FCFSRequestQueue([req])
    scheduler.skipped_waiting = FCFSRequestQueue()
    other = request("other")
    other.num_computed_tokens = 7
    scheduler.running = [other]
    scheduler.max_num_running_reqs = 2
    scheduler.finished_req_ids = {"old"}
    scheduler.prev_step_scheduled_req_ids = {other.request_id}
    output = scheduler.schedule()
    assert output.finished_req_ids == {"old"}
    assert len(scheduler.waiting) == 1
    assert req.num_computed_tokens == 0 and other.num_computed_tokens == 7
    assert scheduler.update_from_output(output, ack(req)) == {}
    assert req.num_computed_tokens == 0 and other.num_computed_tokens == 7


def test_later_mamba_checkpoint_does_not_masquerade_as_an_earlier_one(cache):
    manager, recovery = cache
    req = request(tokens=13)
    seed(manager, req, low=4, high=7, tokens=12)
    seed(manager, req, low=7, tokens=8)
    output = recovery.schedule(req)
    assert output.layerwise_recovery_end_layer == 7
    assert recovery.active.num_tokens == 8


def test_worker_fences_before_ack_and_never_samples_or_runs_upper_layers():
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.layerwise_recovery import execute_recovery

    events = []
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={"layerwise_cache_recovery": True}
        ),
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(
                    forward_prefix=lambda *args, **kwargs: events.append(
                        ("prefix", args[-1])
                    )
                )
            )
        ),
        postprocess_num_computed_tokens=lambda batch: events.append("computed"),
        model_state=SimpleNamespace(
            postprocess_state=lambda *args: events.append("state")
        ),
        kv_connector=SimpleNamespace(finish_forward=lambda: events.append("finish")),
        step_timing=SimpleNamespace(forward_end=lambda: None),
        _remove_request=lambda rid: events.append(("remove", rid)),
    )
    output = SchedulerOutput.make_empty()
    output.layerwise_recovery_end_layer = 4
    output.layerwise_recovery_last_chunk = True
    batch = SimpleNamespace(req_ids=["target"], idx_mapping=None)
    with patch.object(
        torch.accelerator, "synchronize", side_effect=lambda: events.append("fence")
    ):
        result = execute_recovery(
            runner, output, batch, {"input_ids": [1], "positions": [0]}
        )
    assert events == [
        ("prefix", 4),
        "computed",
        "state",
        "finish",
        "fence",
        ("remove", "target"),
    ]
    assert result.layerwise_recovery_completed == "target"
    assert result.sampled_token_ids == []


def test_worker_failed_fence_does_not_ack_or_recycle_its_request_slot():
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.layerwise_recovery import execute_recovery

    runner = Mock()
    runner.vllm_config.additional_config = {"layerwise_cache_recovery": True}
    output = SchedulerOutput.make_empty()
    output.layerwise_recovery_end_layer = 4
    output.layerwise_recovery_last_chunk = True
    batch = SimpleNamespace(req_ids=["target"], idx_mapping=None)
    with (
        patch.object(
            torch.accelerator, "synchronize", side_effect=RuntimeError("fence")
        ),
        pytest.raises(RuntimeError, match="fence"),
    ):
        execute_recovery(runner, output, batch, {"input_ids": [1], "positions": [0]})
    runner._remove_request.assert_not_called()


def test_opt_in_rejects_non_boolean_switch():
    assert not recovery_enabled(SimpleNamespace(additional_config={}))
    with pytest.raises(ValueError, match="boolean"):
        recovery_enabled(
            SimpleNamespace(additional_config={"layerwise_cache_recovery": "true"})
        )


def test_sparse_recurrent_scratch_uses_only_aligned_chunk_end_columns(cache):
    manager, recovery = cache
    req = request(tokens=17)
    seed(manager, req, low=4, tokens=16)
    recovery.max_chunk_tokens = 8
    output = recovery.schedule(req)
    assert output.layerwise_recovery_end_layer == 4
    tables = recovery.active.destinations
    assert [b.is_null for b in tables[0]] == [True, False, True, False]
    assert not any(b.is_null for b in tables[3])
    assert len(recovery.active.allocated) == 10


def test_handoff_allows_cold_peers_but_defers_peers_needing_another_repair(cache):
    manager, recovery = cache
    first = request()
    seed(manager, first, low=4)
    recovery.max_chunk_tokens = 8
    output = recovery.schedule(first)
    recovery.complete(output, ack(first))
    assert recovery.handoff is not None
    cold = request("cold", tokens=1)
    recovery.prepare(cold, allow_allocate=False)
    assert cold.request_id in recovery.attempted
    peer = request("peer")
    peer.block_hashes = [BlockHash(b"x" * 32), BlockHash(b"y" * 32)]
    seed(manager, peer, low=4)
    free_before = manager.block_pool.get_num_free_blocks()
    recovery.prepare(peer, allow_allocate=False)
    assert recovery.active is None and recovery.handoff is not None
    assert peer.request_id not in recovery.attempted
    assert manager.block_pool.get_num_free_blocks() == free_before
    recovery.finish_handoff()
    recovery.prepare(peer)
    assert recovery.active is not None


def test_model_prefix_forward_stops_at_cut_and_accepts_prepared_text_embeddings():
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model

    called = []

    class Layer(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, *, positions, hidden_states, residual):
            called.append(self.index)
            return hidden_states + 1, residual

    model = SimpleNamespace(
        start_layer=0,
        end_layer=4,
        layers=torch.nn.ModuleList([Layer(i) for i in range(4)]),
        embed_input_ids=Mock(
            side_effect=AssertionError("must use provided embeddings")
        ),
    )
    embeddings = torch.tensor([[2.0]])
    result = Qwen3_5Model.forward_prefix(
        model, None, torch.tensor([0]), 2, inputs_embeds=embeddings
    )
    assert result.item() == 4.0
    assert called == [0, 1]
    assert embeddings.item() == 2.0


@pytest.mark.parametrize("field", ["async", "eager", "tp", "grouping", "prefix"])
def test_unsupported_execution_configuration_is_rejected(cache, field):
    manager, _ = cache
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_grouping="per_layer",
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            prefix_cache_retention_interval=0,
            use_kda_recoverssm=False,
            enable_mamba_fine_grained_prefix_cache=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            hf_text_config=SimpleNamespace(
                model_type="qwen3_5_text", num_hidden_layers=8
            ),
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False, policy="fcfs"),
        speculative_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        lora_config=None,
        use_v2_model_runner=True,
    )
    validate_recovery_config(config, manager.kv_cache_config)
    if field == "async":
        config.scheduler_config.async_scheduling = True
    elif field == "eager":
        config.model_config.enforce_eager = False
    elif field == "tp":
        config.parallel_config.tensor_parallel_size = 2
    elif field == "grouping":
        config.cache_config.kv_cache_grouping = "auto"
    else:
        config.cache_config.enable_prefix_caching = False
    with pytest.raises(ValueError, match="requires"):
        validate_recovery_config(config, manager.kv_cache_config)


@pytest.mark.parametrize(
    "cancel,blocked", [(False, False), (True, False), (False, True)]
)
def test_native_scheduler_repair_admission_decode_and_cancel_lifecycle(
    cache, tmp_path, monkeypatch, cancel, blocked
):
    """Use a real Scheduler and local config only; no model/network/GPU needed."""
    from transformers import Qwen3_5TextConfig

    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.structured_output import StructuredOutputManager

    model = Qwen3_5TextConfig(
        num_hidden_layers=8,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=1,
        max_position_embeddings=32,
        layer_types=[
            "full_attention" if i % 4 == 3 else "linear_attention" for i in range(8)
        ],
    )
    model.architectures = ["Qwen3_5ForCausalLM"]
    model.save_pretrained(tmp_path)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    manager, _ = cache
    kv_config = manager.kv_cache_config
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="bfloat16",
            max_model_len=32,
            enforce_eager=True,
            skip_tokenizer_init=True,
        ),
        cache_config=CacheConfig(
            block_size=4,
            kv_cache_grouping="per_layer",
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            prefix_cache_retention_interval=0,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=2,
            max_num_batched_tokens=8,
            max_model_len=32,
            enable_chunked_prefill=True,
            async_scheduling=False,
            is_encoder_decoder=False,
        ),
        additional_config={"layerwise_cache_recovery": True},
    )
    config.cache_config.num_gpu_blocks = kv_config.num_blocks
    scheduler = Scheduler(
        config, kv_config, StructuredOutputManager(config), block_size=4
    )
    recovery = scheduler.layerwise_recovery
    req = request()
    other = request("other", tokens=9 if blocked else 1)
    other.session_id = "lifecycle-cold"
    if blocked:
        other.block_hashes = [BlockHash(bytes([99 + i]) * 32) for i in range(2)]
    seed(scheduler.kv_cache_manager, req, low=4)
    try:
        if blocked:
            scheduler.add_request(other)
            scheduler.add_request(req)
        else:
            scheduler.add_request(req)
            scheduler.add_request(other)
        output = scheduler.schedule()
        assert output.layerwise_recovery_end_layer == 4
        assert req.num_computed_tokens == other.num_computed_tokens == 0
        if cancel:
            scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
            assert recovery.active is not None
        scheduler.update_from_output(output, ack(req))
        assert recovery.active is None
        output = scheduler.schedule()
        if blocked:
            assert output.num_scheduled_tokens == {other.request_id: 8}
            assert recovery.handoff is not None
            assert all(b.ref_cnt > 0 for b in recovery.handoff.allocated)
            scheduler.update_from_output(
                output,
                ModelRunnerOutput(
                    req_ids=[other.request_id],
                    req_id_to_index={other.request_id: 0},
                    sampled_token_ids=[[]],
                ),
            )
            output = scheduler.schedule()
        if cancel:
            assert req.request_id not in output.num_scheduled_tokens
            assert req.request_id in output.finished_req_ids
        else:
            data = {data.req_id: data for data in output.scheduled_new_reqs}
            assert data[req.request_id].num_computed_tokens == 8
            assert output.num_scheduled_tokens[req.request_id] == 1
            assert recovery.handoff is None
            assert recovery.stats["handoff_native_cached_tokens"] == 8
        assert output.num_scheduled_tokens[other.request_id] == 1
        ids = list(output.num_scheduled_tokens)
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=ids,
                req_id_to_index={rid: i for i, rid in enumerate(ids)},
                sampled_token_ids=[[7] for rid in ids],
            ),
        )
        if blocked:
            assert recovery._checkpoint_key(other, 8) in recovery.policy.records
        if not cancel:
            output = scheduler.schedule()
            assert output.num_scheduled_tokens == {
                req.request_id: 1,
                other.request_id: 1,
            }
            ids = list(output.num_scheduled_tokens)
            scheduler.update_from_output(
                output,
                ModelRunnerOutput(
                    req_ids=ids,
                    req_id_to_index={rid: i for i, rid in enumerate(ids)},
                    sampled_token_ids=[[8] for rid in ids],
                ),
            )
            assert req.is_finished()
        scheduler.finish_requests(other.request_id, RequestStatus.FINISHED_ABORTED)
        assert not scheduler.requests
        assert not recovery.attempted
        assert all(
            b.is_null or b.ref_cnt == 0
            for b in scheduler.kv_cache_manager.block_pool.blocks
        )
    finally:
        scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
        scheduler.shutdown()


def checkpoint_seed(manager, recovery, rid, session, salt):
    req = request(rid)
    req.session_id = session
    req.block_hashes = [BlockHash(bytes([salt + i]) * 32) for i in range(2)]
    seed(manager, req)
    recovery.observe_checkpoints(req, 8)
    assert recovery._checkpoint_key(req, 8) in recovery.policy.records
    return req


@pytest.mark.parametrize(
    "cache", ((False, True), (True, True)), indirect=True, ids=("native", "batch")
)
def test_depth_first_evicts_full_and_gdn_before_deeper_layers(cache):
    manager, recovery = cache
    old = checkpoint_seed(manager, recovery, "old", "session", 10)
    new = checkpoint_seed(manager, recovery, "new", "session", 20)
    pool = manager.block_pool
    layers_by_page = {
        block.block_id: layer
        for req in (old, new)
        for layer, (blocks, _) in enumerate(recovery._hits(req, 8))
        for block in blocks
        if not block.is_null
    }
    bare = [
        b for b in pool.free_block_queue.get_all_free_blocks() if b.block_hash is None
    ]
    pool.touch(bare)
    allocated = []
    try:
        allocated = pool.get_new_blocks(10)
        # Each prefix has one state at each GDN layer and two KV pages at layer 3.
        victim_layers = [layers_by_page[b.block_id] for b in allocated]
        assert victim_layers == [0, 0, 1, 1, 2, 2, 3, 3, 3, 3]
        for req in (old, new):
            assert [n for _, n in recovery._hits(req, 8)] == [0] * 4 + [8] * 4
        assert recovery.policy.counters["older_checkpoints_retired"] == 0
    finally:
        pool.free_blocks(allocated + bare)
    recovery.prepare(old)
    assert recovery.active is not None
    assert recovery.active.end_layer == 4


def test_checkpoint_lru_retires_old_whole_boundary_before_last_layers(cache):
    manager, recovery = cache
    old = checkpoint_seed(manager, recovery, "old", "session", 10)
    new = checkpoint_seed(manager, recovery, "new", "session", 20)
    pool = manager.block_pool
    bare = [
        b for b in pool.free_block_queue.get_all_free_blocks() if b.block_hash is None
    ]
    pool.touch(bare)
    allocated = []
    try:
        allocated = pool.get_new_blocks(1)
        assert recovery._checkpoint_key(old, 8) not in recovery.policy.records
        assert recovery._checkpoint_key(new, 8) in recovery.policy.records
        assert all(n == 0 for _, n in recovery._hits(old, 8))
        assert all(n == 8 for _, n in recovery._hits(new, 8))
        assert recovery.policy.counters["older_checkpoints_retired"] == 1
        assert recovery.policy.counters["last_checkpoint_layer_pages"] == 0
    finally:
        pool.free_blocks(allocated + bare)


def test_last_checkpoint_falls_back_to_actual_layer_depth_only(cache):

    manager, recovery = cache
    req = checkpoint_seed(manager, recovery, "only", "session", 10)
    pool = manager.block_pool
    bare = [
        b for b in pool.free_block_queue.get_all_free_blocks() if b.block_hash is None
    ]
    pool.touch(bare)
    allocated = []
    recovery.policy.depths = (4, 0, 5, 1, 6, 2, 7, 3)
    try:
        allocated = pool.get_new_blocks(1)
        assert recovery.policy.fallback_by_depth[0] == 1
        assert recovery.policy.counters["older_checkpoints_retired"] == 0
        assert recovery._hits(req, 8)[1][1] == 0
        assert recovery._hits(req, 8)[7][1] == 8
        assert allocated[0].block_hash is None
    finally:
        pool.free_blocks(allocated + bare)


def test_recent_hit_changes_checkpoint_lru_not_token_or_group_order(cache):
    manager, recovery = cache
    old = checkpoint_seed(manager, recovery, "old", "session", 10)
    new = checkpoint_seed(manager, recovery, "new", "session", 20)
    assert manager.get_computed_blocks(old)[1] == 8
    pool = manager.block_pool
    bare = [
        b for b in pool.free_block_queue.get_all_free_blocks() if b.block_hash is None
    ]
    pool.touch(bare)
    allocated = []
    try:
        allocated = pool.get_new_blocks(1)
        assert recovery._checkpoint_key(old, 8) in recovery.policy.records
        assert recovery._checkpoint_key(new, 8) not in recovery.policy.records
        assert all(n == 8 for _, n in recovery._hits(old, 8))
    finally:
        pool.free_blocks(allocated + bare)


def test_another_sessions_only_checkpoint_is_not_retired_as_an_old_one(cache):
    manager, recovery = cache
    only = checkpoint_seed(manager, recovery, "only", "other-session", 5)
    old = checkpoint_seed(manager, recovery, "old", "session", 10)
    new = checkpoint_seed(manager, recovery, "new", "session", 20)
    pool = manager.block_pool
    bare = [
        b for b in pool.free_block_queue.get_all_free_blocks() if b.block_hash is None
    ]
    pool.touch(bare)
    allocated = []
    try:
        allocated = pool.get_new_blocks(1)
        assert all(n == 8 for _, n in recovery._hits(only, 8))
        assert all(n == 8 for _, n in recovery._hits(new, 8))
        assert recovery._checkpoint_key(old, 8) not in recovery.policy.records
    finally:
        pool.free_blocks(allocated + bare)


def test_retiring_owner_preserves_shared_last_checkpoint_bytes(cache):
    manager, recovery = cache
    old = checkpoint_seed(manager, recovery, "old", "session", 10)
    new = checkpoint_seed(manager, recovery, "new", "session", 20)
    shared = request("shared")
    shared.session_id = "other-session"
    shared.block_hashes = old.block_hashes.copy()
    assert manager.get_computed_blocks(shared)[1] == 8
    old_key = recovery._checkpoint_key(old, 8)
    assert recovery.policy._retire(old_key) == 0
    assert recovery.policy.counters["retirement_shared_pages_kept"] > 0
    assert all(n == 8 for _, n in recovery._hits(shared, 8))
    assert all(n == 8 for _, n in recovery._hits(new, 8))
    assert len(recovery.policy.sessions["other-session"]) == 1


def test_retirement_preserves_active_references_and_counts_them(cache):
    manager, recovery = cache
    old = checkpoint_seed(manager, recovery, "old", "session", 10)
    checkpoint_seed(manager, recovery, "new", "session", 20)
    pool = manager.block_pool
    block = recovery._hits(old, 8)[0][0][-1]
    old_hash = block.block_hash
    pool.touch([block])
    try:
        recovery.policy._retire(recovery._checkpoint_key(old, 8))
        assert block.ref_cnt == 1 and block.block_hash == old_hash
        assert recovery.policy.counters["retirement_referenced_pages_kept"] == 1
    finally:
        pool.free_blocks([block])


def test_native_hash_invalidation_and_reset_remove_policy_reverse_edges(cache):
    manager, recovery = cache
    req = checkpoint_seed(manager, recovery, "only", "session", 10)
    pool = manager.block_pool
    key = recovery._checkpoint_key(req, 8)
    block = recovery._hits(req, 8)[0][0][-1]
    pool.evict_blocks({block.block_id})
    assert not recovery.policy.records[key].complete
    assert block.block_id not in recovery.policy.by_block
    assert pool.reset_prefix_cache()
    assert not recovery.policy.records and not recovery.policy.by_block
    assert not recovery.policy.sessions


def test_older_checkpoint_retirement_keeps_prefix_pages_used_by_newer_boundary(cache):
    manager, recovery = cache
    old = request("old", tokens=5)
    old.session_id = "session"
    seed(manager, old, tokens=4)
    recovery.observe_checkpoints(old, 4)
    new = request("new", tokens=9)
    new.session_id = "session"
    seed(manager, new, tokens=8)
    recovery.observe_checkpoints(new, 8)
    assert len(recovery.policy.sessions["session"]) == 2
    old_key = recovery._checkpoint_key(old, 4)
    assert recovery.policy._retire(old_key) == 6  # Six GDN states, shared Full KV kept.
    assert recovery.policy.counters["retirement_shared_pages_kept"] == 2
    assert all(n == 8 for _, n in recovery._hits(new, 8))
    assert len(recovery.policy.sessions["session"]) == 1


def test_cow_checkpoint_relocation_keeps_all_session_reverse_owners(cache):
    manager, recovery = cache
    original = checkpoint_seed(manager, recovery, "original", "session", 10)
    shared = request("shared")
    shared.session_id = "other-session"
    shared.block_hashes = original.block_hashes.copy()
    assert manager.get_computed_blocks(shared)[1] == 8
    pool = manager.block_pool
    source = recovery._hits(original, 8)[0][0][-1]
    destination = pool.get_new_blocks(1)[0]
    try:
        pool.move_block_hashes(source, destination)
        assert source.block_id not in recovery.policy.by_block
        assert len(recovery.policy.by_block[destination.block_id]) == 2
        for req in (original, shared):
            key = recovery._checkpoint_key(req, 8)
            assert recovery.policy.records[key].complete
            assert destination.block_id in recovery.policy.records[key].members
            assert all(n == 8 for _, n in recovery._hits(req, 8))
        assert recovery.policy.counters["checkpoint_members_relocated"] == 2
    finally:
        pool.free_blocks([destination])


def test_native_allocate_and_free_register_checkpoint_without_manual_observer(cache):
    manager, recovery = cache
    req = request("native")
    req.session_id = "native-session"
    assert manager.allocate_slots(req, 8) is not None
    req.num_computed_tokens = 8  # Fake completed GPU work; metadata uses native path.
    manager.free(req)
    key = recovery._checkpoint_key(req, 8)
    assert key in recovery.policy.records
    assert all(n == 8 for _, n in recovery._hits(req, 8))
    assert req.request_id not in recovery.observed
