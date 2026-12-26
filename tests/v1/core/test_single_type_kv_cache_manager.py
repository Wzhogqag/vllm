# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
from unittest.mock import patch

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import JointBlockLookup
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    RSWAManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    RSWASpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def _layer_manager(
    batched, ordered=False, order=None, size=4, *, slots=128, columns=16
):
    full = FullAttentionSpec(
        block_size=size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    linear = MambaSpec(
        block_size=size,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        page_size_padded=full.page_size_bytes,
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        num_blocks=slots + 1,
        kv_cache_tensors=[],
        hybrid_per_layer=batched,
        layer_ordered_release=ordered,
        kv_cache_groups=[
            KVCacheGroupSpec([f"model.layers.{i}"], full if i % 4 == 3 else linear)
            for i in (range(8) if order is None else order)
        ],
        prefix_cache_retention_interval=0,
    )
    return KVCacheManager(
        config,
        max_model_len=columns * size,
        scheduler_block_size=size,
        hash_block_size=size,
    )


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
def test_per_layer_release_queue_and_pressure(ordered, deferred):
    order = [7, 0, 4, 2, 3, 6, 1, 5]
    manager = _layer_manager(True, ordered, order)
    pool = manager.block_pool
    req = Request("r", list(range(9)), SamplingParams(max_tokens=2), None)
    req.block_hashes = [BlockHash(bytes([i]) * 32) for i in (1, 2)]
    assert manager.allocate_slots(req, 8) is not None
    groups = manager.coordinator.get_blocks("r")
    assert [len(g) for g in groups] == [2] * len(order)
    pinned = groups[0][0]
    pool.touch([pinned])
    if deferred:
        blocks = manager.pop_blocks_for_free(req)
        assert all(b.ref_cnt for b in blocks if not b.is_null)
        pool.free_blocks(reversed(blocks))
    else:
        manager.free(req)
    sequence = sorted(order) if ordered else (order[::-1] if deferred else order)
    expected = [
        b.block_id
        for layer in sequence
        for b in reversed(groups[order.index(layer)])
        if not b.is_null and b is not pinned and b.block_hash is not None
    ]
    queue = pool.free_block_queue.get_all_free_blocks()
    assert pinned.ref_cnt == 1 and len({b.block_id for b in queue}) == 127
    assert len(expected) >= 9
    assert [b.block_id for b in queue[-len(expected) :]] == expected
    assert all(b.block_hash is None for b in queue[: -len(expected)])
    taken = pool.get_new_blocks(127)
    assert [b.block_id for b in taken[-len(expected) :]] == expected
    assert all(b.ref_cnt == 1 and b.block_hash is None for b in taken)
    pool.free_blocks([*taken, pinned])
    assert pool.get_num_free_blocks() == 128


def test_per_layer_retire_linear_without_releasing_full():
    manager = _layer_manager(True, True, [3, 2, 1, 0])
    pool = manager.block_pool
    groups = manager.coordinator.single_type_managers
    old = []
    for i, group in enumerate(groups):
        pages = pool.get_new_blocks(2)
        group.req_to_blocks["r"] = pages
        old.append(pages[0])
        pool._insert_block_hash(
            make_block_hash_with_group_id(BlockHash(b"x" * 32), i), pages[0], 4
        )
    manager.remove_skipped_blocks("r", 8)
    queue = pool.free_block_queue.get_all_free_blocks()
    assert [b.block_id for b in queue[-3:]] == [b.block_id for b in old[:0:-1]]
    assert old[0].ref_cnt == 1
    assert all(g.req_to_blocks["r"][1].ref_cnt == 1 for g in groups)


def _restore_case(missing, absent=(), duplicate=()):
    manager = _layer_manager(True, True, [0, 1, 2, 3])
    req = Request("mix", list(range(17)), SamplingParams(max_tokens=2), None)
    req.block_hashes = [BlockHash(bytes([i]) * 32) for i in range(4)]
    cpu = BlockPool(num_gpu_blocks=129, enable_caching=True, hash_block_size=4)
    for gid in range(4):
        for col, h in enumerate(req.block_hashes):
            key = (gid, col)
            if key in absent:
                continue
            for pool in (cpu, manager.block_pool):
                if key not in duplicate and (pool is cpu) != (key in missing):
                    continue
                page = pool.get_new_blocks(1)[0]
                pool._insert_block_hash(
                    make_block_hash_with_group_id(h, gid), page, (col + 1) * 4
                )
                pool.free_blocks([page])
    return manager, req, JointBlockLookup(manager.block_pool, cpu)


@pytest.mark.parametrize(
    "missing",
    [
        {(0, 3)},
        {(3, 1), (3, 2)},
        {(3, 0), (3, 3), (1, 3)},
        {(g, c) for g in range(4) for c in range(4)},
    ],
)
def test_per_layer_restore_columns(missing):
    manager, req, lookup = _restore_case(missing)
    blocks, local, _, plan = manager.get_joint_blocks(req, lookup)
    assert local == 0 and plan.tokens == 16
    assert {(g, c) for g, holes in plan.holes.items() for c in holes} == {
        (g, c) for g, c in missing if g == 3 or c == 3
    }
    assert all(b.pool is lookup.gpu for group in blocks.blocks for b in group)
    assert (
        manager.allocate_slots(
            req,
            0,
            new_computed_blocks=blocks,
            num_external_computed_tokens=16,
            delay_cache_blocks=True,
            restore=plan,
        )
        is not None
    )
    table = manager.get_blocks(req.request_id).blocks
    for g, pages in enumerate(table):
        for col, page in enumerate(pages):
            if g != 3 and col < 3:
                assert page.is_null
            else:
                assert (page.block_hash is None) == ((g, col) in missing)
                assert page.ref_cnt == 1
    manager.cache_blocks(req, 16)
    manager.free(req)
    manager.new_step_starts()
    assert manager.get_computed_blocks(req)[1] == 16
    assert lookup.gpu.get_num_free_blocks() == lookup.cpu.get_num_free_blocks() == 128


def test_per_layer_restore_27b_geometry():
    manager = _layer_manager(True, True, range(64), 784)
    cpu = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=784)
    gpu = manager.block_pool
    req = Request("single", list(range(3137)), SamplingParams(max_tokens=1), None)
    req.block_hashes = [BlockHash(bytes([i]) * 32) for i in range(4)]
    for group in range(64):
        for col in range(4) if group % 4 == 3 else (3,):
            pool = gpu if group else cpu
            page = pool.get_new_blocks(1)[0]
            pool._insert_block_hash(
                make_block_hash_with_group_id(req.block_hashes[col], group),
                page,
                (col + 1) * 784,
            )
            pool.free_blocks([page])
    assert manager.get_computed_blocks(req)[1] == 0
    blocks, local, _, plan = manager.get_joint_blocks(req, JointBlockLookup(gpu, cpu))
    assert local == 0 and plan.tokens == 3136 and plan.holes == {0: {3: cpu.blocks[1]}}
    assert sum(not p.is_null for pages in blocks.blocks for p in pages) == 111
    assert (
        manager.allocate_slots(
            req,
            0,
            new_computed_blocks=blocks,
            num_external_computed_tokens=3136,
            delay_cache_blocks=True,
            restore=plan,
        )
        is not None
    )
    assert gpu.get_num_free_blocks() == 16
    manager.cache_blocks(req, 3136)
    manager.free(req)
    manager.new_step_starts()
    assert (
        manager.get_computed_blocks(req)[1] == 3136 and gpu.get_num_free_blocks() == 128
    )


def test_per_layer_restore_oracle():
    rng = random.Random(48)
    coords = [(g, c) for g in range(4) for c in range(4)]
    for _ in range(80):
        states = {
            k: rng.choice(["gpu", "cpu", "both", "gpu", "absent"]) for k in coords
        }
        missing, absent, duplicate = (
            {k for k, v in states.items() if v == s} for s in ("cpu", "absent", "both")
        )
        manager, req, lookup = _restore_case(missing, absent, duplicate)
        _, local, _, plan = manager.get_joint_blocks(req, lookup)
        for n in range(4, -1, -1):
            required = {(3, c) for c in range(n)} | (
                {(g, n - 1) for g in range(3)} if n else set()
            )
            if not required & absent:
                break
        assert (plan.tokens if plan else local) == 4 * n
        assert (
            {(g, c) for g, holes in plan.holes.items() for c in holes}
            if plan
            else set()
        ) == required & missing
        assert (
            lookup.gpu.get_num_free_blocks() == lookup.cpu.get_num_free_blocks() == 128
        )


@pytest.mark.parametrize("free", [6, 7])
def test_per_layer_restore_capacity(free):
    manager, req, lookup = _restore_case({(3, 1), (0, 3)})
    held = lookup.gpu.get_new_blocks(128 - free - 16)
    # Hold blank pages and earlier Linear states outside the matched endpoint.
    unused = [
        p
        for p in lookup.gpu.free_block_queue.get_all_free_blocks()
        if p.block_hash is None
        or (
            int.from_bytes(p.block_hash[-4:], "big") != 3
            and p.block_hash_num_tokens != 16
        )
    ]
    pinned = unused[: lookup.gpu.get_num_free_blocks() - free]
    lookup.gpu.touch(pinned)
    blocks, _, _, plan = manager.get_joint_blocks(req, lookup)
    assert plan is not None
    result = manager.allocate_slots(
        req,
        0,
        new_computed_blocks=blocks,
        num_external_computed_tokens=16,
        delay_cache_blocks=True,
        restore=plan,
    )
    assert (result is None) == (free == 6)
    assert lookup.gpu.get_num_free_blocks() == (free if result is None else 0)
    if result is not None:
        manager.free(req)
    lookup.gpu.free_blocks(held + pinned)
    assert lookup.gpu.get_num_free_blocks() == 128


def test_per_layer_duplicate_release_index():
    with pytest.raises(ValueError, match="unique"):
        _layer_manager(True, True, [0, 0, 2, 3])


@pytest.mark.parametrize(
    "batched,ordered", [(False, False), (True, False), (True, True)]
)
def test_per_layer_joint_prefix_hit_after_release(batched, ordered):
    manager = _layer_manager(batched, ordered)

    def request(name):
        req = Request(name, list(range(9)), SamplingParams(max_tokens=2), None)
        req.block_hashes = [BlockHash(bytes([i]) * 32) for i in (1, 2)]
        return req

    first = request("first")
    assert manager.allocate_slots(first, 8) is not None
    manager.free(first)
    manager.new_step_starts()
    second = request("second")
    blocks, hit, _ = manager.get_computed_blocks(second)
    assert hit == 8
    assert (
        manager.allocate_slots(
            second, 1, num_new_computed_tokens=hit, new_computed_blocks=blocks
        )
        is not None
    )
    manager.free(second)
    assert manager.block_pool.get_num_free_blocks() == 128


@pytest.mark.parametrize("checkpoint", [False, True])
def test_per_layer_batch_matches_native_allocation(checkpoint):
    native, batched = (
        _layer_manager(False).coordinator,
        _layer_manager(True).coordinator,
    )
    if checkpoint:
        for coordinator in (native, batched):
            coordinator.single_type_managers[4]._checkpoints["r"] = (4, 0)
    pool = batched.block_pool
    with patch.object(pool, "get_new_blocks", wraps=pool.get_new_blocks) as get:
        for tokens in (8, 8, 9, 16):
            get.reset_mock()
            expected = native.allocate_new_blocks("r", tokens, tokens)
            actual = batched.allocate_new_blocks("r", tokens, tokens)
            assert [[b.block_id for b in g] for g in actual] == [
                [b.block_id for b in g] for g in expected
            ]
            assert pool.get_num_free_blocks() == native.block_pool.get_num_free_blocks()
            if not checkpoint:
                assert get.call_count == int(any(actual))
            elif tokens == 8 and any(actual):
                assert get.call_count == 8
    for coordinator in (native, batched):
        coordinator.free("r")
    assert [b.block_id for b in pool.get_new_blocks(128)] == [
        b.block_id for b in native.block_pool.get_new_blocks(128)
    ]


def test_external_computed_blocks_do_not_corrupt_free_pool():
    block_size = 4
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    block_pool = BlockPool(
        num_gpu_blocks=10,
        enable_caching=False,
        hash_block_size=block_size,
    )
    manager = FullAttentionManager(
        spec,
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    request_id = "request"
    manager.allocate_new_blocks(
        request_id,
        num_tokens=3 * block_size,
        num_tokens_main_model=3 * block_size,
    )
    num_free_blocks = block_pool.get_num_free_blocks()

    # Speculative allocations can exceed the blocks implied by the eventual
    # external computed-token count. This must not request a negative number
    # of blocks, which inflates the free-queue counter.
    manager.allocate_external_computed_blocks(
        request_id,
        num_local_computed_tokens=0,
        num_external_computed_tokens=block_size,
    )

    assert block_pool.get_num_free_blocks() == num_free_blocks
    assert len(manager.req_to_blocks[request_id]) == 3


def test_mamba_speculative_block_relocation_requires_exclusive_ownership():
    spec = MambaSpec(
        block_size=4,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_speculative_blocks=1,
    )
    block_pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=4)
    manager = MambaManager(
        spec,
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=4,
    )
    block = block_pool.get_new_blocks(1)[0]
    blocks = [block]

    manager._relocate_speculative_block(blocks, 0)

    assert blocks == [block_pool.null_block, block]
    assert block.ref_cnt == 1

    pinned_block = block_pool.get_new_blocks(1)[0]
    block_pool.touch((pinned_block,))
    with pytest.raises(AssertionError, match="exclusively owned and unhashed"):
        manager._relocate_speculative_block([pinned_block], 0)


def test_mamba_retirement_crosses_null_gaps():
    spec = MambaSpec(
        block_size=4,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=4)
    manager = MambaManager(
        spec,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=4,
    )
    old, committed, in_flight = pool.get_new_blocks(3)
    manager.req_to_blocks["r"] = [old, pool.null_block, committed, in_flight]

    # The state at token 12 and the following in-flight state must survive.
    for _ in range(2):
        manager.remove_skipped_blocks("r", processed_computed_tokens=12)
        assert manager.req_to_blocks["r"] == [
            pool.null_block,
            pool.null_block,
            committed,
            in_flight,
        ]
        assert old.ref_cnt == 0
        assert committed.ref_cnt == in_flight.ref_cnt == 1
        assert pool.get_num_free_blocks() == 5

    manager.free("r")
    manager.req_to_blocks["r"] = pool.get_new_blocks(2)
    manager.remove_skipped_blocks("r", processed_computed_tokens=5)
    assert manager.req_to_blocks["r"][0].is_null
    assert manager.req_to_blocks["r"][1].ref_cnt == 1


@pytest.mark.parametrize("block_size", [3584, 4608])
@pytest.mark.parametrize("in_flight_chunks", [0, 1, 2])
def test_mamba_retirement_bounds_prefill_states(block_size, in_flight_chunks):
    spec = MambaSpec(
        block_size=block_size,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_speculative_blocks=5,
    )
    pool = BlockPool(num_gpu_blocks=1000, enable_caching=True, hash_block_size=256)
    manager = MambaManager(
        spec,
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    initial_free = pool.get_num_free_blocks()
    chunk = 8192 // block_size * block_size
    peak_held = 0
    # Replay full prefill chunks with an async committed-token lag.
    for target in range(chunk, 480031 + 1, chunk):
        computed = target - chunk
        committed = max(0, computed - in_flight_chunks * chunk)
        manager.remove_skipped_blocks("r", committed)
        manager.get_num_blocks_to_allocate(
            "r", target + 5, [], computed, computed, target
        )
        manager.allocate_new_blocks("r", target + 5, target)
        peak_held = max(peak_held, initial_free - pool.get_num_free_blocks())

    # Five speculative blocks, current/previous states, and bounded in-flight states.
    assert peak_held == 7 + in_flight_chunks
    manager.free("r")
    assert pool.get_num_free_blocks() == initial_free


def get_sliding_window_manager(
    sliding_window_spec,
    block_pool,
    enable_caching=True,
    needs_kv_cache_zeroing=False,
):
    # Tests don't exercise admission gating; pass a large cap that is a no-op.
    return SlidingWindowManager(
        sliding_window_spec,
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=sliding_window_spec.block_size,
        needs_kv_cache_zeroing=needs_kv_cache_zeroing,
        max_admission_blocks_per_request=10**9,
    )


def get_chunked_local_attention_manager(
    chunked_local_attention_spec,
    block_pool,
    enable_caching=True,
    needs_kv_cache_zeroing=False,
):
    return ChunkedLocalAttentionManager(
        chunked_local_attention_spec,
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=chunked_local_attention_spec.block_size,
        needs_kv_cache_zeroing=needs_kv_cache_zeroing,
        max_admission_blocks_per_request=10**9,
    )


def test_circular_buffer_allocates_one_block_for_the_request_lifetime():
    block_size = 4
    spec = CircularBufferSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
    )
    block_pool = BlockPool(
        num_gpu_blocks=10, enable_caching=True, hash_block_size=block_size
    )
    manager = CircularBufferManager(
        spec,
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
        needs_kv_cache_zeroing=True,
        max_admission_blocks_per_request=1,
    )
    request_id = "request"

    assert (
        manager.get_num_blocks_to_allocate(
            request_id,
            num_tokens=128,
            new_computed_blocks=[block_pool.blocks[1]],
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=128,
        )
        == 1
    )
    blocks = manager.allocate_new_blocks(
        request_id, num_tokens=128, num_tokens_main_model=128
    )
    assert len(blocks) == 1
    assert not manager.records_new_block_ids
    assert manager.take_new_block_ids() == []

    for num_tokens in (256, 1024):
        assert (
            manager.get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                [],
                total_computed_tokens=num_tokens - 1,
                num_local_computed_tokens=0,
                num_tokens_main_model=num_tokens,
            )
            == 0
        )
        assert manager.allocate_new_blocks(request_id, num_tokens, num_tokens) == []

    manager.cache_blocks(request_id, 1024, replay_boundaries=(0,))
    manager.remove_skipped_blocks(request_id, 1024)
    assert manager.get_num_common_prefix_blocks(request_id) == 0
    assert manager.get_num_skipped_tokens(1024) == 0
    assert manager.req_to_blocks[request_id] == blocks


def test_sliding_window_records_new_blocks_for_zeroing():
    block_size = 2
    spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )
    block_pool = BlockPool(
        num_gpu_blocks=10, enable_caching=False, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(
        spec,
        block_pool,
        enable_caching=False,
        needs_kv_cache_zeroing=True,
    )

    blocks = manager.allocate_new_blocks(
        "request", num_tokens=4, num_tokens_main_model=4
    )

    assert manager.records_new_block_ids
    assert manager.take_new_block_ids() == [block.block_id for block in blocks]
    assert manager.take_new_block_ids() == []


def test_chunked_local_attention_records_new_blocks_for_zeroing():
    block_size = 2
    spec = ChunkedLocalAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,
    )
    block_pool = BlockPool(
        num_gpu_blocks=10, enable_caching=False, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(
        spec,
        block_pool,
        enable_caching=False,
        needs_kv_cache_zeroing=True,
    )

    blocks = manager.allocate_new_blocks(
        "request", num_tokens=4, num_tokens_main_model=4
    )

    assert manager.records_new_block_ids
    assert manager.take_new_block_ids() == [block.block_id for block in blocks]
    assert manager.take_new_block_ids() == []


def test_chunked_local_attention_possible_cached_prefix():
    block_size = 2
    chunked_local_attention_spec = ChunkedLocalAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(
        chunked_local_attention_spec, block_pool
    )

    def run_one_case(block_is_cached, tail_token, expect_length):
        block_hash_list = [
            BlockHash(str(i).encode()) for i in range(len(block_is_cached))
        ]

        block_pool.cached_block_hash_to_block._cache.clear()

        # Mock the block pool with the cached blocks
        for i, (block_hash, is_cached) in enumerate(
            zip(block_hash_list, block_is_cached)
        ):
            if is_cached:
                block_pool.cached_block_hash_to_block.insert(
                    make_block_hash_with_group_id(block_hash, 0),
                    block_pool.blocks[i + 10],
                )

        computed_blocks = manager.find_longest_cache_hit(
            block_hashes=block_hash_list,
            max_length=len(block_hash_list) * block_size + tail_token,
            kv_cache_group_ids=[0],
            block_pool=block_pool,
            kv_cache_spec=chunked_local_attention_spec,
            drop_eagle_block=False,
            alignment_tokens=block_size,
        )[0][0]
        assert len(computed_blocks) == expect_length

        assert all(
            block == block_pool.null_block
            for block in computed_blocks[: (expect_length - 1) // 2]
        )

    run_one_case([True], 0, 1)
    run_one_case([True], 1, 1)
    run_one_case([True, False], 0, 2)
    run_one_case([True, False], 1, 2)
    run_one_case([True, True], 0, 2)
    run_one_case([True, True], 1, 2)
    run_one_case([True, True, False], 0, 2)
    run_one_case([True, True, False], 1, 2)
    run_one_case([True, True, True], 0, 3)
    run_one_case([True, True, True], 1, 3)
    run_one_case([True, True, True, False], 0, 4)
    run_one_case([True, True, True, False], 1, 4)
    run_one_case([random.choice([True, False])] * 8 + [True], 1, 9)
    run_one_case([random.choice([True, False])] * 8 + [False], 1, 8)
    run_one_case([random.choice([True, False])] * 8 + [True, True], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [True, False], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [True, False], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, True], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, True], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, False], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, False], 1, 10)


def test_sliding_window_possible_cached_prefix():
    block_size = 2
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    def run_one_case(block_is_cached, expect_length):
        block_hash_list = [
            BlockHash(str(i).encode()) for i in range(len(block_is_cached))
        ]

        block_pool.cached_block_hash_to_block._cache.clear()

        # Mock the block pool with the cached blocks
        for i, (block_hash, is_cached) in enumerate(
            zip(block_hash_list, block_is_cached)
        ):
            if is_cached:
                block_pool.cached_block_hash_to_block.insert(
                    make_block_hash_with_group_id(block_hash, 0),
                    block_pool.blocks[i + 10],
                )

        computed_blocks = manager.find_longest_cache_hit(
            block_hashes=block_hash_list,
            max_length=len(block_hash_list) * block_size,
            kv_cache_group_ids=[0],
            block_pool=block_pool,
            kv_cache_spec=sliding_window_spec,
            drop_eagle_block=False,
            alignment_tokens=block_size,
        )[0][0]
        assert len(computed_blocks) == expect_length

        assert all(
            block == block_pool.null_block
            for block in computed_blocks[: expect_length - 2]
        )
        for i in range(2):
            if i < expect_length:
                block_index = expect_length - i - 1
                assert computed_blocks[block_index].block_id == block_index + 10

    run_one_case([False] * 10, 0)
    run_one_case([True], 1)
    run_one_case([True, False], 1)
    run_one_case([True, True], 2)
    run_one_case([True, True, False], 2)
    run_one_case([True, True, True], 3)
    run_one_case([True, True, True, False], 3)
    run_one_case(
        [True, True, False, True, False, False, True, True, False, True, True, True], 12
    )
    run_one_case(
        [True, True, False, True, False, False, True, True, False, False, False], 8
    )
    run_one_case(
        [True, True, False, True, False, False, True, True, False, False, False, True],
        8,
    )


def test_sliding_window_cache_hit_with_finer_hash_alignment():
    """Sliding-window lookup uses full blocks with finer hybrid-cache hashes."""
    hash_block_size = 2
    block_size = 4
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=8,
    )
    block_pool = BlockPool(
        num_gpu_blocks=100,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)
    block_hashes = [BlockHash(str(i).encode()) for i in range(4)]

    # Each physical block uses the last chained hash in its block-size view.
    for block_hash, block in zip(
        (block_hashes[1], block_hashes[3]), block_pool.blocks[10:12]
    ):
        block_pool.cached_block_hash_to_block.insert(
            make_block_hash_with_group_id(block_hash, 0), block
        )

    computed_blocks, hit_length = manager.find_longest_cache_hit(
        block_hashes=block_hashes,
        max_length=8,
        kv_cache_group_ids=[0],
        block_pool=block_pool,
        kv_cache_spec=sliding_window_spec,
        drop_eagle_block=False,
        alignment_tokens=hash_block_size,
    )

    assert hit_length == 8
    assert computed_blocks[0] == block_pool.blocks[10:12]


def test_chunked_local_attention_remove_skipped_blocks():
    attention_spec = ChunkedLocalAttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,
    )

    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=2)

    manager = get_chunked_local_attention_manager(attention_spec, block_pool)

    null_block_id = block_pool.null_block.block_id

    def id_to_block_table(ids) -> list[KVCacheBlock]:
        return [
            KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
            for id_ in ids
        ]

    def assert_block_id(block_table: list[KVCacheBlock], ids: list[int]):
        for block, id_ in zip(block_table, ids):
            if id_ == null_block_id:
                assert block == block_pool.null_block
            else:
                assert block.block_id == id_

    original_block_ids = [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
    ]
    block_table = id_to_block_table(original_block_ids)
    manager.req_to_blocks["test"] = block_table

    manager.remove_skipped_blocks("test", 0)
    assert_block_id(block_table, original_block_ids)

    # For 4th token (0-indexed), token 0-3 is out of the local attention window.
    manager.remove_skipped_blocks("test", 4)
    assert_block_id(block_table, [null_block_id] * 2)

    # For 6th token (0-indexed), token 4 - 6 are in local attention window,
    # token 0 - 3 are out, 2 blocks can be removed.
    manager.remove_skipped_blocks("test", 6)
    assert_block_id(block_table, [null_block_id] * 2 + original_block_ids[2:])
    # For 12th token (0-indexed),
    # token 0-11 are out, 6 block can be removed.
    manager.remove_skipped_blocks("test", 12)
    assert_block_id(block_table, [null_block_id] * 6)


def test_sliding_window_remove_skipped_blocks():
    sliding_window_spec = SlidingWindowSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )

    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=2)

    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    null_block_id = block_pool.null_block.block_id

    def id_to_block_table(ids) -> list[KVCacheBlock]:
        return [
            KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
            for id_ in ids
        ]

    def assert_block_id(block_table: list[KVCacheBlock], ids: list[int]):
        for block, id_ in zip(block_table, ids):
            if id_ == null_block_id:
                assert block == block_pool.null_block
            else:
                assert block.block_id == id_

    original_block_ids = [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
    ]
    block_table = id_to_block_table(original_block_ids)
    manager.req_to_blocks["test"] = block_table

    manager.remove_skipped_blocks("test", 0)
    assert_block_id(block_table, original_block_ids)

    # 4 tokens are computed. Only token 0 is out of the sliding window. As
    # block 1000 also contains token 1 that is in the sliding window, block 1000
    # cannot be removed.
    manager.remove_skipped_blocks("test", 4)
    assert_block_id(block_table, original_block_ids)

    # 5 tokens are computed. Token 0 & 1 are out of the sliding window.
    # Block 1000 can be removed.
    manager.remove_skipped_blocks("test", 5)
    assert_block_id(block_table, [null_block_id] + original_block_ids[1:])

    # 6 tokens are computed. Token 0-2 are out of the sliding window.
    # Cannot remove new block as the block 1001 is still used by token 3.
    manager.remove_skipped_blocks("test", 6)
    assert_block_id(block_table, [null_block_id] + original_block_ids[1:])

    # 7 tokens are computed. Token 0-3 are out of the sliding window.
    # Block 1001 can be removed and block 1000 is already removed.
    manager.remove_skipped_blocks("test", 7)
    assert_block_id(block_table, [null_block_id] * 2 + original_block_ids[2:])

    # 11 tokens are computed. Token 0-7 are out of the sliding window.
    # Block 1002 & 1003 can be removed now. Block 1003 represents a longer
    # sequence, and is expected to be evicted earlier than 1002, so the order
    # of removed blocks should be [1003, 1002].
    manager.remove_skipped_blocks("test", 11)
    assert_block_id(block_table, [null_block_id] * 4 + original_block_ids[4:])


def test_rswa_remove_skipped_blocks_gap_range():
    block_size = 4
    rswa_spec = RSWASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        rswa_window=8,
    )
    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=4)
    manager = RSWAManager(
        rswa_spec,
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )

    null_block_id = block_pool.null_block.block_id
    original_block_ids = list(range(1000, 1010))
    block_table = [
        KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
        for id_ in original_block_ids
    ]
    manager.req_to_blocks["test"] = block_table

    prefix_len = 16

    # Without num_prompt_tokens, R-SWA does not evict gap blocks.
    manager.remove_skipped_blocks("test", 28)
    assert [b.block_id for b in block_table] == original_block_ids

    # Gap = block 4 only (tokens [16, 20) fall in the gap).
    manager.remove_skipped_blocks("test", 28, num_prompt_tokens=prefix_len)
    expected = original_block_ids.copy()
    expected[4] = null_block_id
    assert [b.block_id for b in block_table] == expected

    # Window moves: blocks 5 and 6 also enter the gap; block 4 is already null.
    manager.remove_skipped_blocks("test", 36, num_prompt_tokens=prefix_len)
    expected[5] = null_block_id
    expected[6] = null_block_id
    assert [b.block_id for b in block_table] == expected


def test_get_num_blocks_to_allocate():
    block_size = 2
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,  # Placeholder value, not related to test result
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)
    cached_blocks_1 = [KVCacheBlock(i + 1) for i in range(10)]
    cached_blocks_2 = [block_pool.null_block for _ in range(5)] + [
        KVCacheBlock(i + 1) for i in range(5)
    ]

    assert (
        manager.get_num_blocks_to_allocate(
            "1", 20 * block_size, cached_blocks_1, 0, 0, 20 * block_size
        )
        == 20
    )
    assert (
        manager.get_num_blocks_to_allocate(
            "2", 20 * block_size, cached_blocks_2, 0, 0, 20 * block_size
        )
        == 15
    )


def test_evictable_cached_blocks_not_double_allocated():
    block_size = 2
    sliding_window_length = 2 * block_size
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=sliding_window_length,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    request_id = "req"
    evictable_block = block_pool.blocks[1]  # ref_cnt == 0, eviction candidate

    num_blocks_to_allocate = manager.get_num_blocks_to_allocate(
        request_id=request_id,
        num_tokens=2 * block_size,
        new_computed_blocks=[evictable_block],
        total_computed_tokens=block_size,
        num_local_computed_tokens=block_size,
        num_tokens_main_model=2 * block_size,
    )
    # Free capacity check should count evictable cached blocks, but allocation
    # should only allocate the truly new block.
    assert num_blocks_to_allocate == 2

    manager.add_local_computed_blocks(
        request_id,
        [evictable_block],
        num_local_computed_tokens=block_size,
        num_external_computed_tokens=0,
    )
    new_blocks = manager.allocate_new_blocks(
        request_id, num_tokens=4, num_tokens_main_model=4
    )
    assert len(new_blocks) == 1
    assert len(manager.req_to_blocks[request_id]) == 2


def test_chunked_local_attention_get_num_blocks_to_allocate():
    block_size = 2
    attention_spec = ChunkedLocalAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,  # Placeholder value, not related to test result
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(attention_spec, block_pool)
    cached_blocks_1 = [KVCacheBlock(i + 1) for i in range(10)]
    cached_blocks_2 = [block_pool.null_block for _ in range(5)] + [
        KVCacheBlock(i + 1) for i in range(5)
    ]

    assert (
        manager.get_num_blocks_to_allocate(
            "1", 20 * block_size, cached_blocks_1, 0, 0, 20 * block_size
        )
        == 20
    )
    assert (
        manager.get_num_blocks_to_allocate(
            "2", 20 * block_size, cached_blocks_2, 0, 0, 20 * block_size
        )
        == 15
    )


def test_predictor_matches_allocator_blocks_calculation_with_admission_cap():
    """In forward steps, `get_num_blocks_to_allocate` must return exactly what
    `allocate_new_blocks` will pull; otherwise `block_pool.get_new_blocks`
    raises `ValueError: Cannot get N free blocks from the pool`.
    """
    block_size = 2
    sliding_window = 8  # 4-block live window
    cap = sliding_window // block_size

    spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=sliding_window,
    )
    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = SlidingWindowManager(
        spec,
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=spec.block_size,
        max_admission_blocks_per_request=cap,
    )

    request_id = "req"
    total_computed = 0
    # Walk through request forward steps. Check num_blocks returned by
    # `get_num_blocks_to_allocate` matches what `allocate_new_blocks` pulls
    for num_tokens in (4, 8, 12, 16):
        predicted = manager.get_num_blocks_to_allocate(
            request_id=request_id,
            num_tokens=num_tokens,
            new_computed_blocks=[],
            total_computed_tokens=total_computed,
            num_local_computed_tokens=0,
            num_tokens_main_model=num_tokens,
        )
        new_blocks = manager.allocate_new_blocks(
            request_id, num_tokens=num_tokens, num_tokens_main_model=num_tokens
        )
        assert predicted == len(new_blocks), (
            f"num_tokens={num_tokens}: predictor returned {predicted} "
            f"but allocator pulled {len(new_blocks)}"
        )
        total_computed = num_tokens


@pytest.mark.parametrize("missing,end", [({3}, 4), ({0, 1, 2, 3}, 4), ({0, 6}, 7)])
@pytest.mark.parametrize("mismatch", [False, True])
def test_repair_multichunk_permuted_groups(missing, end, mismatch):
    from types import SimpleNamespace

    from vllm.v1.core.layerwise_recovery import LayerwiseCacheRecovery
    from vllm.v1.outputs import ModelRunnerOutput

    order = [7, 0, 4, 2, 3, 6, 1, 5]
    manager = _layer_manager(True, order=order)
    pool = manager.block_pool
    req = Request("recover", list(range(29)), SamplingParams(max_tokens=2), None)
    req.block_hashes = [BlockHash(bytes([i]) * 32) for i in range(7)]
    cache = SimpleNamespace(
        reading=set(),
        writing=set(),
        policy={},
        lost={},
    )
    layers = SimpleNamespace(
        cache=cache,
        prepare=lambda *args: True,
        committed=lambda: None,
    )
    external = {}
    lookup = JointBlockLookup(pool, None, external.get)
    recovery = LayerwiseCacheRecovery(manager, lookup, layers, 8)
    assert cache.depths == tuple(order)
    shared = []
    for gid, depth in enumerate(order):
        for col in range(7) if depth % 4 == 3 else (6,):
            key = make_block_hash_with_group_id(req.block_hashes[col], gid)
            if depth in missing and (col == 6 or col == 1):
                cache.lost[key] = bytes([depth, col]) * 16
                continue
            if depth == 3 and col == 4:
                # This lower Full page only exists on another tier. Its
                # recomputed temporary copy must not shadow the original.
                external[key] = 20
                continue
            (b,) = pool.get_new_blocks(1)
            pool._insert_block_hash(key, b, (col + 1) * 4)
            shared.append((key, b))
    chunks = [8, 4, 8, 4, 4]
    for n in chunks[:-1]:
        req.num_computed_tokens += n
        recovery.record_chunk(req, n)
    req.num_computed_tokens = 0
    assert not recovery.prepare(req, 0)
    assert recovery.stats["missing_history"]
    req.num_computed_tokens = 28
    recovery.record_chunk(req, chunks[-1])
    req.num_computed_tokens = 4
    recovery.record_chunk(req, 4)
    req.num_computed_tokens = 8
    recovery.record_chunk(req, 4)
    req.num_computed_tokens = 0
    assert recovery.prepare(req, 0)
    assert recovery.active.end_layer == end
    expected = list(cache.lost.values())
    if mismatch:
        expected[-1] = b"x" * 32
    for i, n in enumerate(chunks):
        work = recovery.schedule()
        assert work.total_num_scheduled_tokens == n
        assert work.layerwise_recovery_end_layer == end
        last = i == len(chunks) - 1
        assert len(work.layerwise_recovery_checks or ()) == (
            len(expected) if last else 0
        )
        recovery.complete(
            work,
            ModelRunnerOutput(
                req_ids=[],
                req_id_to_index={},
                layerwise_recovery_completed="recover",
                layerwise_recovery_digests=expected if last else None,
            ),
        )
    assert not recovery.active
    assert all(
        pool.cached_block_hash_to_block.get_one_block(k) is None for k in external
    )
    assert all(b.ref_cnt == 1 and b.block_hash == k for k, b in shared)
    pool.free_blocks([b for _, b in shared])
    assert pool.get_num_free_blocks() == 128
    if mismatch:
        assert recovery.stats["digest_fallbacks"] == 1 and cache.lost
        assert not recovery.prepare(req, 0)
        assert all(
            pool.cached_block_hash_to_block.get_one_block(k) is None for k in cache.lost
        )
        return
    assert not cache.lost
    assert manager.get_joint_blocks(req, lookup)[3].tokens == 28
    assert recovery.stats["repair_layer_tokens"] == 28 * end


@pytest.mark.parametrize(
    "step, length, done, held, expected_gap",
    [
        (22553, 21376, 19600, 3696, 16),
        (23375, 6144, 5488, 3680, 32),
        (24012, 63296, 54880, 3584, 32),
        (25146, 103744, 101920, 3696, 16),
        (25214, 103744, 101920, 3712, 32),
        (37062, 42048, 39984, 3712, 32),
        (46843, 84160, 78400, 3632, 32),
        (46891, 84160, 78400, 3632, 32),
        (68381, 53888, 47040, 3600, 16),
        (68411, 53888, 47040, 3600, 16),
        (111442, 118208, 109760, 3584, 32),
    ],
)
def test_tier_peak_pressure_snapshots(step, length, done, held, expected_gap, tmp_path):
    """Freeze peers at the observed occupancy. This is not historical telemetry."""
    import json

    from vllm.v1.core.kv_cache_manager import AllocationTrace

    manager = _layer_manager(True, False, range(64), 784, slots=3712, columns=180)
    pool = manager.block_pool
    req = Request(str(step), [7] * length, SamplingParams(max_tokens=1), None)
    req.block_hashes = [BlockHash(i.to_bytes(32, "big")) for i in range(length // 784)]
    # A single step has no input state. Later steps have two live states.
    own = done // 784 * 16 + (48 if done <= 7840 else 96)
    peer = pool.get_new_blocks(held - own)
    trace = AllocationTrace(256)
    manager.allocation_trace = trace
    for group in manager.coordinator.single_type_managers:
        if isinstance(group, MambaManager):
            group.trace_totals = trace.linear
    first = min(done, 7840)
    assert manager.allocate_slots(req, first, peak_extra=48) is None
    assert manager.allocate_slots(req, first, full_sequence_must_fit=True) is not None
    req.num_computed_tokens = first
    while req.num_computed_tokens < done:
        manager.new_step_starts()
        n = min(7840, done - req.num_computed_tokens)
        assert manager.allocate_slots(req, n) is not None
        req.num_computed_tokens += n
    assert 3712 - pool.get_num_free_blocks() == held
    manager.new_step_starts()
    end = min(done + 7840, length // 784 * 784)
    if end == done:
        end = length
    assert manager.allocate_slots(req, end - done) is None
    failed = trace.rows[-1]
    assert failed["event"] == "step_budget" and failed["gap"] == expected_gap
    assert failed["released"] == (0 if done <= 7840 else 48)
    gates = [e for e in trace.rows if e["event"] == "sequence"]
    assert gates[0]["gap"] > 0 and gates[1]["gap"] == 0
    (tmp_path / "snapshot.json").write_text(
        json.dumps(
            dict(
                step=step,
                held=held,
                done=done,
                peer=len(peer),
                next_tokens=end - done,
                peak=gates[0],
                old=gates[1],
                failed=failed,
            )
        )
    )
    # A release of exactly the shortage suffices. Do not free old states twice.
    pool.free_blocks(peer[:expected_gap])
    assert manager.allocate_slots(req, end - done) is not None
    assert pool.get_num_free_blocks() == 0
    manager.free(req)
    pool.free_blocks(peer[expected_gap:])
    assert pool.get_num_free_blocks() == 3712
