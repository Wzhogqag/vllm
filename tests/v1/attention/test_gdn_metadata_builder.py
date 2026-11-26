# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GDNAttentionMetadataBuilder.build() — specifically the
reclassification of non-spec decodes as prefills when spec decodes exist.
Covers the fix for https://github.com/vllm-project/vllm/issues/34845.
"""

from dataclasses import dataclass, fields
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MambaSpec

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


@dataclass
class GDNBuildTestCase:
    """Specification for a GDN metadata builder classification test."""

    seq_lens: list[int]
    query_lens: list[int]
    num_decode_draft_tokens: list[int] | None  # None = no spec config
    num_speculative_tokens: int
    expected_num_decodes: int
    expected_num_prefills: int
    expected_num_prefill_tokens: int
    expected_num_spec_decodes: int


GDN_BUILD_TEST_CASES = {
    # The original #34845 crash: non-spec query_len=1 + spec decode
    "mixed_decode_and_spec_decode": GDNBuildTestCase(
        seq_lens=[65, 20],
        query_lens=[1, 3],
        num_decode_draft_tokens=[-1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=1,
        expected_num_spec_decodes=1,
    ),
    # All requests are spec decodes — no reclassification needed
    "pure_spec_decode": GDNBuildTestCase(
        seq_lens=[50, 30],
        query_lens=[3, 3],
        num_decode_draft_tokens=[2, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=2,
    ),
    # No speculative config at all — standard decode path
    "pure_regular_decode": GDNBuildTestCase(
        seq_lens=[40, 30, 20],
        query_lens=[1, 1, 1],
        num_decode_draft_tokens=None,
        num_speculative_tokens=0,
        expected_num_decodes=3,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=0,
    ),
    # Multi-token prefill alongside spec decode — no decode to reclassify
    "spec_decode_with_real_prefill": GDNBuildTestCase(
        seq_lens=[100, 20],
        query_lens=[50, 3],
        num_decode_draft_tokens=[-1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=50,
        expected_num_spec_decodes=1,
    ),
    # All three types in one batch — decode gets reclassified
    "prefill_decode_and_spec_decode": GDNBuildTestCase(
        seq_lens=[100, 65, 20],
        query_lens=[50, 1, 3],
        num_decode_draft_tokens=[-1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=2,
        expected_num_prefill_tokens=51,
        expected_num_spec_decodes=1,
    ),
    # Multiple non-spec query_len=1 requests all reclassified
    "multiple_decodes_reclassified": GDNBuildTestCase(
        seq_lens=[40, 50, 60, 20],
        query_lens=[1, 1, 1, 3],
        num_decode_draft_tokens=[-1, -1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=3,
        expected_num_prefill_tokens=3,
        expected_num_spec_decodes=1,
    ),
    # Zero-length padded sequence excluded from counts
    "zero_length_padding_with_spec": GDNBuildTestCase(
        seq_lens=[16, 65, 20],
        query_lens=[0, 1, 3],
        num_decode_draft_tokens=[-1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=1,
        expected_num_spec_decodes=1,
    ),
}


def _create_gdn_builder(
    num_speculative_tokens: int = 0,
    full_cuda_graph: bool = False,
    metadata_reuse: bool = False,
    mode: str = "none",
    dbo: bool = False,
) -> GDNAttentionMetadataBuilder:
    """Metadata classification needs no model download or weights."""
    vllm_config = SimpleNamespace(
        additional_config={"gdn_metadata_reuse": metadata_reuse},
        compilation_config=SimpleNamespace(
            cudagraph_mode=(
                CUDAGraphMode.FULL_AND_PIECEWISE
                if full_cuda_graph
                else CUDAGraphMode.NONE
            ),
            max_cudagraph_capture_size=None,
        ),
        speculative_config=(
            SimpleNamespace(
                num_speculative_tokens=num_speculative_tokens,
                parallel_drafting=False,
            )
            if num_speculative_tokens
            else None
        ),
        parallel_config=SimpleNamespace(
            enable_dbo=dbo,
            decode_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=256),
        cache_config=SimpleNamespace(mamba_cache_mode=mode),
    )
    mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    return GDNAttentionMetadataBuilder(
        kv_cache_spec=mamba_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


def _build(
    builder: GDNAttentionMetadataBuilder,
    batch_spec: BatchSpec,
    num_decode_draft_tokens: list[int] | None = None,
) -> GDNAttentionMetadata:
    """Build GDN attention metadata, optionally with spec-decode kwargs."""
    common = create_common_attn_metadata(batch_spec, BLOCK_SIZE, DEVICE)
    kwargs: dict = {}
    if num_decode_draft_tokens is not None:
        kwargs["num_decode_draft_tokens_cpu"] = torch.tensor(
            num_decode_draft_tokens, dtype=torch.int32
        )
        kwargs["num_accepted_tokens"] = torch.ones(
            batch_spec.batch_size, dtype=torch.int32, device=DEVICE
        )
    return builder.build(common_prefix_len=0, common_attn_metadata=common, **kwargs)


@pytest.mark.parametrize(
    "test_case", GDN_BUILD_TEST_CASES.values(), ids=GDN_BUILD_TEST_CASES.keys()
)
def test_gdn_build_classification(test_case: GDNBuildTestCase):
    """Test that GDN metadata builder classifies requests correctly."""
    builder = _create_gdn_builder(test_case.num_speculative_tokens)
    batch = BatchSpec(seq_lens=test_case.seq_lens, query_lens=test_case.query_lens)
    meta = _build(builder, batch, test_case.num_decode_draft_tokens)

    assert meta.num_decodes == test_case.expected_num_decodes
    assert meta.num_prefills == test_case.expected_num_prefills
    assert meta.num_prefill_tokens == test_case.expected_num_prefill_tokens
    assert meta.num_spec_decodes == test_case.expected_num_spec_decodes


def test_has_initial_state_after_reclassification():
    """After reclassification, num_prefills > 0 so the prefill kernel path
    should compute has_initial_state. For the reclassified request with
    context_lens > 0, the corresponding entry must be True."""
    builder = _create_gdn_builder(num_speculative_tokens=2)
    batch = BatchSpec(seq_lens=[65, 20], query_lens=[1, 3])
    meta = _build(builder, batch, num_decode_draft_tokens=[-1, 2])

    assert meta.num_prefills > 0, "reclassification should produce prefills"
    assert meta.has_initial_state is not None
    # req0 has context_lens = 65 - 1 = 64 > 0, so has_initial_state[0] = True
    assert meta.has_initial_state[0].item() is True


def test_full_cudagraph_spec_metadata_uses_request_count():
    """FULL cudagraph token padding must not pad request-indexed metadata."""
    num_speculative_tokens = 3
    builder = _create_gdn_builder(
        num_speculative_tokens=num_speculative_tokens,
        full_cuda_graph=True,
    )
    batch = BatchSpec(seq_lens=[80, 96], query_lens=[4, 4])
    meta = _build(builder, batch, num_decode_draft_tokens=[3, 3])

    assert meta.num_spec_decodes == batch.batch_size
    assert meta.num_spec_decode_tokens == batch.compute_num_tokens()
    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor.shape == (
        batch.batch_size,
        num_speculative_tokens + 1,
    )
    assert meta.spec_sequence_masks is not None
    assert meta.spec_sequence_masks.shape == (batch.batch_size,)
    assert meta.spec_query_start_loc is not None
    assert meta.spec_query_start_loc.shape == (batch.batch_size + 1,)
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.shape == (batch.batch_size,)


@pytest.fixture(autouse=True)
def cpu_metadata(monkeypatch):
    """Exercise CPU metadata without downloading a model or initializing CUDA."""
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
    from vllm.utils import torch_utils
    from vllm.v1.attention.backends import utils as attention_utils

    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(attention_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(
        qwen_gdn_linear_attn,
        "_resolve_gdn_prefill_backend",
        lambda _: ("triton", "triton"),
    )


@pytest.fixture
def reuse_builder():
    def create(enabled=True, mode="align", graph=False, spec=False, dbo=False):
        return _create_gdn_builder(
            num_speculative_tokens=2 if spec else 0,
            full_cuda_graph=graph,
            metadata_reuse=enabled,
            mode=mode,
            dbo=dbo,
        )

    return create


def _assert_metadata_equal(actual, expected):
    def compare(left, right):
        if isinstance(right, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(right, dict):
            assert left.keys() == right.keys()
            for key in right:
                compare(left[key], right[key])
        else:
            assert left == right

    for field in fields(expected):
        compare(getattr(actual, field.name), getattr(expected, field.name))


@pytest.mark.parametrize("mode", ["none", "align", "all"])
@pytest.mark.parametrize("queries", [[1, 1], [4, 8], [1, 8], [1, 0]])
def test_gdn_reuse_matches_independent_group_builds(reuse_builder, mode, queries):
    """Reuse batch work without inheriting another group's physical IDs."""
    first, second = reuse_builder(mode=mode), reuse_builder(mode=mode)
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[33, 48 if queries[1] else 0], query_lens=queries),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    )
    # Cover a non-contiguous table with distinct IDs for the second group.
    table = torch.arange(12, dtype=torch.int32).reshape(2, 6)[:, ::2] + 100
    table = torch.stack((table, table), dim=-1)[:, :, 0]
    other = common.replace(block_table_tensor=table)
    baseline = reuse_builder(enabled=False, mode=mode).build(0, other)
    original = first.build(0, common)
    updated = second.update_block_table(original, table, other.slot_mapping)
    _assert_metadata_equal(updated, baseline)
    assert updated is not original
    if original.num_prefills:
        assert updated.chunk_indices is original.chunk_indices
        assert updated.batch_ptr is original.batch_ptr
    assert not torch.equal(
        updated.non_spec_state_indices_tensor,
        original.non_spec_state_indices_tensor,
    )


@pytest.mark.parametrize("changed", ["enabled", "graph", "spec", "dbo"])
def test_gdn_reuse_preserves_unsupported_paths(reuse_builder, changed):
    kwargs = {changed: changed != "enabled"}
    builder = reuse_builder(**kwargs)
    assert not builder.supports_update_block_table
    assert not hasattr(builder, "mamba_aligned_state_indices")


def test_gdn_aligned_precompute_is_consumed_per_step(reuse_builder):
    builder = reuse_builder()
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[33, 48], query_lens=[1, 8]),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    )
    baseline = reuse_builder(enabled=False).build(0, common)
    builder.mamba_aligned_state_indices = torch.tensor([[2], [5]], dtype=torch.int32)
    _assert_metadata_equal(builder.build(0, common), baseline)
    assert builder.mamba_aligned_state_indices is None
    next_step = common.replace(block_table_tensor=common.block_table_tensor + 100)
    _assert_metadata_equal(
        builder.build(0, next_step),
        reuse_builder(enabled=False).build(0, next_step),
    )


@pytest.mark.parametrize("enabled,expected_builds", [(False, [1, 1]), (True, [1, 0])])
def test_v2_gdn_reuse_is_local_to_each_batch(reuse_builder, enabled, expected_builds):
    """The real V2 builder loop must share once and rebuild on the next step."""
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
    from vllm.v1.worker.utils import AttentionGroup

    builders = [reuse_builder(enabled=enabled) for _ in range(2)]
    groups = []
    for i, builder in enumerate(builders):
        builder.build = Mock(wraps=builder.build)
        group = AttentionGroup(GDNAttentionBackend, [str(i)], builder.kv_cache_spec, 0)
        group.metadata_builders = [builder]
        groups.append([group])
    config = KVCacheConfig(
        1000,
        [],
        [KVCacheGroupSpec([str(i)], b.kv_cache_spec) for i, b in enumerate(builders)],
    )
    for offset in (0, 1000):
        queries = [1, 8] if offset == 0 else [4, 8]
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[33, 48], query_lens=queries),
            BLOCK_SIZE,
            DEVICE,
        )
        tables = [common.block_table_tensor + offset + i * 100 for i in range(2)]
        actual = build_attn_metadata(
            groups,
            2,
            sum(queries),
            common.query_start_loc,
            common.query_start_loc_cpu,
            8,
            common.seq_lens,
            48,
            tables,
            torch.stack([common.slot_mapping] * 2),
            config,
        )
        for i, table in enumerate(tables):
            expected = reuse_builder(enabled=False).build(
                0,
                common.replace(block_table_tensor=table),
            )
            _assert_metadata_equal(actual[str(i)], expected)
    assert [b.build.call_count for b in builders] == [2 * n for n in expected_builds]
    assert not torch.cuda.is_initialized()


def test_v2_gdn_different_group_batches_are_not_shared(reuse_builder):
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.utils import AttentionGroup

    class GroupBatches(ModelSpecificAttnMetadata):
        def __init__(self):
            self.masks = [torch.tensor([False, True]), torch.tensor([True, True])]

        def get_extra_common_attn_kwargs(self, kv_cache_group_id, num_reqs):
            return {"is_prefilling": self.masks[kv_cache_group_id]}

    builders = [reuse_builder() for _ in range(2)]
    groups = []
    for i, builder in enumerate(builders):
        builder.build = Mock(wraps=builder.build)
        group = AttentionGroup(GDNAttentionBackend, [str(i)], builder.kv_cache_spec, 0)
        group.metadata_builders = [builder]
        groups.append([group])
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[33, 48], query_lens=[1, 8]),
        BLOCK_SIZE,
        DEVICE,
    )
    config = KVCacheConfig(
        1000,
        [],
        [KVCacheGroupSpec([str(i)], b.kv_cache_spec) for i, b in enumerate(builders)],
    )
    build_attn_metadata(
        groups,
        2,
        9,
        common.query_start_loc,
        common.query_start_loc_cpu,
        8,
        common.seq_lens,
        48,
        [common.block_table_tensor] * 2,
        torch.stack([common.slot_mapping] * 2),
        config,
        model_specific_attn_metadata=GroupBatches(),
    )
    assert [b.build.call_count for b in builders] == [1, 1]
