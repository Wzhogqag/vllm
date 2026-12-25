# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.worker.gpu.layerwise_recovery import (
    execute_recovery,
    filter_recovery_attn_groups,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("failure", [None, "model", "fence", "width"])
def test_isolated_repair_receipts(monkeypatch, failure):
    runner = Mock()
    runner.vllm_config.additional_config = {"layerwise_cache_recovery": True}
    prefix = runner.model.language_model.model.forward_prefix
    if failure == "model":
        prefix.side_effect = ValueError("unavailable")
    monkeypatch.setattr(torch.accelerator, "synchronize", runner.fence)
    handler = runner.kv_connector.kv_connector.connector_worker.worker._store_handler
    handler.layer_refs_per_group = [
        [NS(tensor_idx=0, page_size_bytes=5 if failure == "width" else 3)]
    ]
    handler.src_tensors = [torch.arange(8, dtype=torch.int8).reshape(2, 4)]
    out = NS(
        layerwise_recovery_end_layer=4,
        finished_req_ids={"old"},
        layerwise_recovery_last_chunk=True,
        layerwise_recovery_checks=[(0, 1)],
    )
    batch = NS(req_ids=["q"], idx_mapping=[0])
    inputs = {"input_ids": 1, "positions": 2}
    if failure == "fence":
        runner.fence.side_effect = RuntimeError("no ack")
        with pytest.raises(RuntimeError, match="no ack"):
            execute_recovery(runner, out, batch, inputs)
        runner._remove_request.assert_not_called()
        return
    result = execute_recovery(runner, out, batch, inputs)
    prefix.assert_called_once_with(1, 2, 4, inputs_embeds=None)
    runner.kv_connector.post_forward.assert_called_once_with({"old"})
    assert result.kv_connector_output is runner.kv_connector.post_forward.return_value
    runner.fence.assert_called_once()
    runner._remove_request.assert_called_once_with("q")
    assert result.layerwise_recovery_completed == "q"
    assert bool(result.layerwise_recovery_error) == bool(failure)
    assert result.layerwise_recovery_digests == (
        None if failure else [hashlib.sha256(bytes([4, 5, 6])).digest()]
    )
    assert not result.sampled_token_ids
    groups = [[NS(layer_names=[f"model.layers.{d}.attn"])] for d in [5, 0, 3, 4]]
    filtered = filter_recovery_attn_groups(groups, 4)
    assert filtered == [[], groups[1], groups[2], []]
