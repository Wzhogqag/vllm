# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration tests for SimpleCPUOffloadConnector with real models."""

import os
import time

import pytest

from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig
from vllm.platforms import current_platform

if not current_platform.is_cuda_alike():
    pytest.skip("Requires CUDA or ROCm", allow_module_level=True)

# Small models for default CI / local runs (accuracy only).
SMALL_MODELS = [
    "meta-llama/Llama-3.2-1B-Instruct",
    "google/gemma-3-1b-it",
]

# Large models for optional perf runs only (slow to load and execute).
PERF_MODELS = [
    "meta-llama/Llama-3.1-8B",
    "openai/gpt-oss-20b",
]


@pytest.mark.skipif(
    not os.getenv("HYBRID_27B_MODEL"), reason="Needs admitted TP1 and staged 27B model"
)
def test_layer_restore_27b(monkeypatch):
    from vllm.v1.core.kv_cache_utils import get_group_id
    from vllm.v1.kv_cache_interface import MambaSpec

    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    restore = os.environ["HYBRID_VERSION"] == "3"
    concurrency = int(os.environ.get("HYBRID_TEST_CONCURRENCY", "1"))
    transfer = (
        KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "lazy_offload": True,
                "cpu_bytes_to_use": 2 << 30,
            },
        )
        if restore
        else None
    )
    llm = LLM(
        model=os.environ["HYBRID_27B_MODEL"],
        dtype="bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend="uni",
        max_model_len=8704,
        max_num_seqs=concurrency,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=2 << 30,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        prefix_cache_retention_interval=0,
        enforce_eager=True,
        attention_backend="FLASH_ATTN",
        limit_mm_per_prompt={"image": 0, "video": 0},
        generation_config="vllm",
        seed=1234,
        async_scheduling=False,
        disable_hybrid_kv_cache_manager=False,
        kv_transfer_config=transfer,
        additional_config={
            "hybrid_per_layer": True,
            "layer_ordered_release": True,
            "hybrid_layer_restore": restore,
            "gdn_prefill_backend": "triton",
        },
    )
    core = llm.llm_engine.engine_core.engine_core
    try:
        scheduler = core.scheduler
        manager = scheduler.kv_cache_manager
        pool = manager.block_pool
        groups = manager.kv_cache_config.kv_cache_groups
        assert len(groups) == 64 and set(manager.coordinator.group_block_sizes) == {784}
        initial = pool.get_num_free_blocks()
        params = SamplingParams(
            temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
        )
        prompt = list(range(1000, 4137))

        def run(tokens):
            result = llm.generate(
                [TokensPrompt(prompt_token_ids=tokens)], params, use_tqdm=False
            )[0]
            return result.outputs[0].token_ids

        reference = run(prompt)
        assert run(prompt) == reference
        print("greedy", reference)
        if not restore:
            return
        offload = scheduler.layer_connector.scheduler_manager
        cpu = offload.cpu_block_pool
        keys = [
            p.block_hash
            for p in pool.blocks
            if p.block_hash is not None
            and (
                p.block_hash_num_tokens == 3136
                or (
                    p.block_hash_num_tokens < 3136
                    and not isinstance(
                        groups[get_group_id(p.block_hash)].kv_cache_spec, MambaSpec
                    )
                )
            )
        ]
        assert len(keys) == 112
        linear = [
            k
            for k in keys
            if isinstance(groups[get_group_id(k)].kv_cache_spec, MambaSpec)
        ]
        full = [k for k in keys if k not in linear]
        assert len(linear) == 48
        gpu_get = pool.cached_block_hash_to_block.get_one_block
        cpu_get = cpu.cached_block_hash_to_block.get_one_block
        print("natural lazy coverage", sum(cpu_get(k) is not None for k in keys))
        # Widen only the test scan window to seed controlled cases via real DMA.
        offload._cursor = None
        offload._target_free = len(pool.blocks)
        run([48, 49, 50])
        offload._target_free = 0
        for _ in range(1000):
            if not offload.has_pending_stores():
                break
            llm.llm_engine.step()
        assert not offload.has_pending_stores() and all(cpu_get(k) for k in keys)
        loads = []
        batches = []
        original = offload.build_connector_meta

        def record(output):
            meta = original(output)
            loads.extend(meta.load_gpu_blocks)
            if meta.load_gpu_blocks:
                reqs = meta.load_event_to_reqs[meta.load_event]
                batches.append(
                    [
                        offload._reqs_to_load[rid].transfer_meta.cpu_block_ids
                        for rid in reqs
                    ]
                )
            return meta

        monkeypatch.setattr(offload, "build_connector_meta", record)
        for missing in ([linear[0]], [linear[1], full[1], full[3]], keys):
            loads.clear()
            pool.evict_blocks({gpu_get(k).block_id for k in missing})
            assert run(prompt) == reference
            assert len(loads) == len(missing) and all(gpu_get(k) for k in keys)
            assert pool.get_num_free_blocks() == initial
            loads.clear()
            assert run(prompt) == reference and not loads
        pool.evict_blocks({gpu_get(linear[0]).block_id})
        cpu.evict_blocks({cpu_get(linear[0]).block_id})
        assert run(prompt) == reference and not loads
        if concurrency > 1:
            # The same two CPU sources must stay pinned until all copies finish.
            shared = [linear[2], full[2]]
            # The preceding local recomputation can leave duplicate GPU hashes.
            # Remove every replica of each key so both holes really exist.
            replicas = [
                {p.block_id for p in pool.blocks if p.block_hash == k} for k in shared
            ]
            print("shared_gpu_replicas", [len(ids) for ids in replicas])
            assert all(replicas)
            pool.evict_blocks(set.union(*replicas))
            assert all(gpu_get(k) is None and cpu_get(k) for k in shared)
            sources = {cpu_get(k).block_id for k in shared}
            loads.clear()
            batches.clear()
            outputs = llm.generate(
                [TokensPrompt(prompt_token_ids=prompt) for _ in range(concurrency)],
                params,
                use_tqdm=False,
            )
            assert len(outputs) == concurrency
            assert all(o.outputs[0].token_ids == reference for o in outputs)
            print("shared_cpu_batches", batches)
            assert len(batches) == 1 and len(batches[0]) == concurrency
            assert all(set(ids) == sources for ids in batches[0])
            assert len(set(loads)) == len(loads) == concurrency * len(shared), loads
            assert all(gpu_get(k) for k in shared)
            assert not offload._reqs_to_load and not offload._load_event_to_reqs
            assert all(cpu_get(k).ref_cnt == 0 for k in shared)
            assert pool.get_num_free_blocks() == initial
            print("concurrent_loads", len(loads))
    finally:
        core.shutdown()


def _make_llm(model: str, lazy: bool, cpu_bytes_to_use: int) -> LLM:
    kv_transfer_config = KVTransferConfig(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": cpu_bytes_to_use,
            "lazy_offload": lazy,
        },
    )
    return LLM(
        model=model,
        kv_cache_memory_bytes=40 << 30,  # 40 GiB
        disable_hybrid_kv_cache_manager=False,
        enable_prefix_caching=True,
        kv_transfer_config=kv_transfer_config,
    )


def _flush_gpu_cache(llm: LLM, sampling_params: SamplingParams, seed: int = 0):
    """Generate enough filler requests to allocate the entire GPU KV cache.

    This pushes all prior blocks through the free queue so that the lazy
    cursor offloads them to CPU before they are evicted.
    """
    cache_config = llm.llm_engine.vllm_config.cache_config
    num_gpu_blocks = cache_config.num_gpu_blocks
    block_size = cache_config.block_size
    # Use 1.2x GPU capacity to give the lazy cursor enough scheduling steps
    # to walk past all target blocks near the tail of the free queue.
    total_tokens_needed = int(num_gpu_blocks * block_size * 1.5)

    # Use token-id prompts so each filler is unique (no prefix sharing).
    # Split into multiple requests to stay under max_model_len.
    max_tokens_per_req = 4096
    num_fillers = (total_tokens_needed + max_tokens_per_req - 1) // max_tokens_per_req
    batch_size = 10
    for i in range(0, num_fillers, batch_size):
        batch_end = min(i + batch_size, num_fillers)
        filler_prompts = []
        for j in range(i, batch_end):
            ids = [seed * num_fillers + j + 1] * max_tokens_per_req
            filler_prompts.append(TokensPrompt(prompt_token_ids=ids))
        llm.generate(filler_prompts, sampling_params, use_tqdm=False)


def _accuracy_test(llm: LLM, lazy: bool = False):
    """Verify that CPU-loaded KV produces correct output."""
    sampling_params = SamplingParams(max_tokens=1, temperature=0)
    prompt = "hi " * 2000 + "Let's count to ten. One, two, three, "

    # Cold run — populate GPU cache and trigger CPU offload
    cold_output = llm.generate(prompt, sampling_params, use_tqdm=False)[0]

    # CPU hit runs
    test_count = 10
    success_count = 0
    expected = cold_output.outputs[0].text
    for i in range(test_count):
        if lazy:
            _flush_gpu_cache(llm, sampling_params, seed=i)
        time.sleep(2)  # let engine core drain pending transfers

        # Reset GPU prefix cache so next run must load from CPU
        if not llm.reset_prefix_cache():
            print(f"GPU prefix cache reset failed for iteration {i}")

        output = llm.generate(prompt, sampling_params, use_tqdm=False)[0]
        if output.outputs[0].text == expected:
            success_count += 1

    assert success_count >= 0.5 * test_count, (
        f"Accuracy too low: {success_count}/{test_count} matched '{expected}'"
    )


def _latency_test(llm: LLM, lazy: bool = False):
    """Verify CPU cache hit is faster than cold compute."""
    sampling_params = SamplingParams(max_tokens=1, seed=42)
    prompt_token_ids = [0] * 10001

    num_times_cpu_better = 0
    num_tests = 10
    for i in range(num_tests):
        prompt_token_ids[0] = i
        prompts = [TokensPrompt(prompt_token_ids=prompt_token_ids)]

        # Cold
        time.sleep(2)  # let engine core drain pending transfers
        if not llm.reset_prefix_cache():
            print(f"GPU prefix cache reset failed for iteration {i}")
        start = time.time()
        llm.generate(prompts, sampling_params, use_tqdm=False)
        cold_time = time.time() - start

        if lazy:
            _flush_gpu_cache(llm, sampling_params, seed=i)
        else:
            # Eager mode: GPU hit ensures store completion is processed.
            llm.generate(prompts, sampling_params, use_tqdm=False)

        time.sleep(2)  # let engine core drain pending transfers
        if not llm.reset_prefix_cache():
            print(f"GPU prefix cache reset failed for iteration {i}")

        # CPU hit
        start = time.time()
        llm.generate(prompts, sampling_params, use_tqdm=False)
        cpu_time = time.time() - start

        if cpu_time < cold_time:
            num_times_cpu_better += 1

    assert num_times_cpu_better >= 0.8 * num_tests, (
        f"CPU hit only faster {num_times_cpu_better}/{num_tests} times"
    )


@pytest.mark.optional
@pytest.mark.slow_test
@pytest.mark.parametrize("model", SMALL_MODELS)
def test_simple_cpu_offload_accuracy(model: str):
    """Store to CPU, reset GPU, load from CPU; verify output matches baseline."""
    llm = _make_llm(model, False, 1 << 30)  # 1GB
    try:
        _accuracy_test(llm, lazy=False)
    finally:
        del llm


@pytest.mark.optional
@pytest.mark.slow_test
@pytest.mark.parametrize("model", PERF_MODELS)
def test_simple_cpu_offload_perf_latency(model: str):
    """CPU KV hit should beat cold prefill on long context (large models only)."""
    llm = _make_llm(model, False, 10 << 30)  # 10GB
    try:
        _latency_test(llm, lazy=False)
    finally:
        del llm


@pytest.mark.optional
@pytest.mark.slow_test
@pytest.mark.parametrize("model", SMALL_MODELS)
def test_simple_cpu_offload_accuracy_lazy(model: str):
    """Lazy mode: flush GPU cache to trigger CPU offload, then verify hit."""
    # CPU must be larger than GPU KV cache to avoid evicting offloaded blocks.
    llm = _make_llm(model, True, 80 << 30)  # 80GB
    try:
        _accuracy_test(llm, lazy=True)
    finally:
        del llm


@pytest.mark.optional
@pytest.mark.slow_test
@pytest.mark.parametrize("model", PERF_MODELS)
def test_simple_cpu_offload_perf_latency_lazy(model: str):
    """Lazy mode: CPU KV hit should beat cold prefill (large models only)."""
    # CPU must be larger than GPU KV cache to avoid evicting offloaded blocks.
    llm = _make_llm(model, True, 80 << 30)  # 80GB
    try:
        _latency_test(llm, lazy=True)
    finally:
        del llm
