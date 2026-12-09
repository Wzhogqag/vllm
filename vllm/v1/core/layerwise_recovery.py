# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, serialized prefix-layer repair for singleton Qwen hybrid caches."""

import heapq
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import KVCacheBlock, get_group_id
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.request import Request

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.outputs import ModelRunnerOutput


def layer_number(name: str) -> int:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    if match is None:
        raise ValueError(f"Layerwise recovery requires indexed layers: {name}")
    return int(match[1])


def recovery_enabled(config: "VllmConfig") -> bool:
    additional = config.additional_config
    value = (
        additional.get("layerwise_cache_recovery", False)
        if isinstance(additional, dict)
        else False
    )
    if not isinstance(value, bool):
        raise ValueError("layerwise_cache_recovery must be a boolean")
    return value


def validate_recovery_config(config: "VllmConfig", kv: KVCacheConfig) -> None:
    """Reject execution modes outside the first serving implementation."""
    cache, parallel = config.cache_config, config.parallel_config
    requirements = {
        "per_layer grouping": cache.kv_cache_grouping == "per_layer",
        "prefix caching": cache.enable_prefix_caching,
        "align Mamba cache": cache.mamba_cache_mode == "align",
        "latest-boundary retention": cache.prefix_cache_retention_interval == 0,
        "V2 runner": config.use_v2_model_runner,
        "eager execution": config.model_config.enforce_eager,
        "dense Qwen3.5-compatible architecture": (
            config.model_config.hf_text_config.model_type == "qwen3_5_text"
        ),
        "TP1/PP1/DP1/DCP1/PCP1": all(
            getattr(parallel, name) == 1
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "decode_context_parallel_size",
                "prefill_context_parallel_size",
            )
        ),
        "synchronous scheduling": not config.scheduler_config.async_scheduling,
        "FCFS scheduling": config.scheduler_config.policy == "fcfs",
        "no DBO": not parallel.enable_dbo,
        "no speculative decoding": config.speculative_config is None,
        "no KV/EC transfer": (
            config.kv_transfer_config is None and config.ec_transfer_config is None
        ),
        "no LoRA": config.lora_config is None,
        "no RecoverSSM": not cache.use_kda_recoverssm,
        "no fine-grained Mamba hash hits": (
            not cache.enable_mamba_fine_grained_prefix_cache
        ),
    }
    failed = [name for name, valid in requirements.items() if not valid]
    if failed:
        raise ValueError("Layerwise cache recovery requires " + ", ".join(failed))
    layers = []
    for group in kv.kv_cache_groups:
        spec = group.kv_cache_spec
        if (
            len(group.layer_names) != 1
            or type(spec) not in (FullAttentionSpec, MambaSpec)
            or group.host_resident
            or group.is_eagle_group
            or (isinstance(spec, MambaSpec) and spec.num_speculative_blocks != 0)
        ):
            raise ValueError("Layerwise recovery requires singleton Full/GDN groups")
        layers.append(layer_number(group.layer_names[0]))
    if sorted(layers) != list(
        range(config.model_config.hf_text_config.num_hidden_layers)
    ):
        raise ValueError(
            "Layerwise recovery requires complete contiguous layer coverage"
        )
    if len({g.kv_cache_spec.block_size for g in kv.kv_cache_groups}) != 1:
        raise ValueError("Layerwise recovery requires a common aligned block size")


class DepthEvictionPolicy:
    """Keep unreferenced upper-layer pages longer, with LRU within a depth."""

    def __init__(self, pool: "BlockPool", depths: tuple[int, ...]):
        self.pool = pool
        self.depths = depths
        self.evicted_by_group: Counter[int] = Counter()
        self.selection_ns = 0

    def take(self, count: int) -> list[KVCacheBlock]:
        started = time.perf_counter_ns()
        queue = self.pool.free_block_queue
        cursor = queue.fake_free_list_head.next_free_block
        for _ in range(count):
            assert cursor is not None
            if (
                cursor.block_hash is not None
                or cursor.block_id in self.pool._reuse_watchers
            ):
                break
            cursor = cursor.next_free_block
        else:
            result = queue.popleft_n(count)
            self.selection_ns += time.perf_counter_ns() - started
            return result

        def priority(block: KVCacheBlock) -> tuple[int, int]:
            if block.block_id in self.pool._reuse_watchers:
                return (2, 0)
            if block.block_hash is None:
                return (0, 0)
            return (1, self.depths[get_group_id(block.block_hash)])

        result = heapq.nsmallest(count, queue.get_all_free_blocks(), key=priority)
        for block in result:
            assert block.ref_cnt == 0 and not block.is_null
            queue.remove(block)
            if block.block_hash is not None:
                self.evicted_by_group[get_group_id(block.block_hash)] += 1
        self.selection_ns += time.perf_counter_ns() - started
        return result


@dataclass
class RepairLease:
    request: Request
    end_layer: int
    num_tokens: int
    destinations: tuple[list[KVCacheBlock], ...]
    retained: list[KVCacheBlock]
    allocated: list[KVCacheBlock]
    computed: int = 0
    in_flight: bool = False
    cancelled: bool = False


class LayerwiseCacheRecovery:
    """Own repair pages until a worker acknowledges a completed GPU fence.

    The source request stays waiting. Repair subbatches contain only that
    request and never sample a token. Ordinary scheduling resumes after the
    complete prefix has been atomically published or the lease rolled back.
    """

    def __init__(
        self,
        manager: "KVCacheManager",
        max_chunk_tokens: int,
        *,
        depth_first_eviction: bool = False,
    ):
        if not isinstance(depth_first_eviction, bool):
            raise ValueError("layerwise_depth_first_eviction must be a boolean")
        self.manager = manager
        self.pool = manager.block_pool
        self.groups = manager.kv_cache_config.kv_cache_groups
        self.block_size = manager.coordinator.scheduler_block_size
        self.max_chunk_tokens = max_chunk_tokens // self.block_size * self.block_size
        if self.max_chunk_tokens == 0:
            raise ValueError("Recovery token budget must fit an aligned cache block")
        self.depths = tuple(layer_number(g.layer_names[0]) for g in self.groups)
        from vllm.v1.core.checkpoint_eviction import CheckpointEvictionPolicy

        self.policy = CheckpointEvictionPolicy(self, depth_first=depth_first_eviction)
        self.pool.layerwise_eviction_policy = self.policy
        self.audit_callback = None
        self.observed: dict[str, dict[int, tuple[int, bool]]] = {}
        self.last_native_hit: dict[str, int] = {}
        self.active: RepairLease | None = None
        self.handoff: RepairLease | None = None
        self.attempted: set[str] = set()
        self.stats: Counter[str] = Counter()

    def emit(self, event: str, **data) -> None:
        if self.audit_callback is not None:
            self.audit_callback({"event": event, **data})

    def _checkpoint_key(self, request: Request, length: int):
        if not request.session_id or length <= 0:
            return None
        return (
            request.session_id,
            request.block_hashes[length // self.pool.hash_block_size - 1],
        )

    def note_cache_hit(self, request: Request, blocks, length: int) -> None:
        if (
            self.handoff is not None
            and self.handoff.request.request_id == request.request_id
        ):
            self.last_native_hit[request.request_id] = length
        key = self._checkpoint_key(request, length)
        if key is not None:
            existing = self.policy.records.get(key)
            members = (
                existing.members
                if existing is not None and existing.complete
                else {b.block_id for group in blocks for b in group if not b.is_null}
            )
            self.policy.register(key, length, members)

    def observe_checkpoints(self, request: Request, computed: int) -> None:
        if not request.session_id:
            return
        started = time.perf_counter_ns()
        started_cpu = time.thread_time_ns()
        lengths = {
            n // self.block_size * self.block_size
            for n in (
                *self.manager.coordinator.get_replay_boundaries(request),
                request.shared_prefix_boundary,
            )
        }
        checked = self.observed.setdefault(request.request_id, {})
        stamp = (computed // self.block_size, computed >= request.num_prompt_tokens)
        for length in sorted(lengths):
            if length <= 0 or length > computed or checked.get(length) == stamp:
                continue
            checked[length] = stamp
            key = self._checkpoint_key(request, length)
            existing = self.policy.records.get(key)
            if existing is not None and existing.complete:
                continue
            hits = self._hits(request, length)
            if all(n == length for _, n in hits):
                self.note_cache_hit(
                    request, tuple(blocks for blocks, _ in hits), length
                )
        self.stats["checkpoint_observe_ns"] += time.perf_counter_ns() - started
        self.stats["checkpoint_observe_cpu_ns"] += time.thread_time_ns() - started_cpu

    def _hits(self, request: Request, length: int):
        coordinator = self.manager.coordinator
        hits = []
        for gid, manager in enumerate(coordinator.single_type_managers):
            blocks, tokens = type(manager).find_longest_cache_hit(
                block_hashes=request.block_hashes,
                max_length=length,
                kv_cache_group_ids=[gid],
                block_pool=self.pool,
                kv_cache_spec=manager.kv_cache_spec,
                drop_eagle_block=False,
                alignment_tokens=self.block_size,
                dcp_world_size=1,
                pcp_world_size=1,
            )
            hits.append((blocks[0], tokens))
        return hits

    def prepare(self, request: Request, *, allow_allocate: bool = True) -> None:
        if request.request_id in self.attempted:
            return
        self.attempted.add(request.request_id)
        if (
            request.num_computed_tokens != 0
            or request.mm_features
            or request.prompt_embeds is not None
            or request.prompt_token_ids is None
            or not self.manager.prefix_cache_lookup_enabled(request)
        ):
            return
        started = time.perf_counter_ns()
        started_cpu = time.thread_time_ns()
        try:
            hits = self._hits(request, request.num_tokens - 1)
            common = self.manager.coordinator.find_longest_cache_hit(
                request.block_hashes, request.num_tokens - 1
            )[1]
            candidates = sorted({n for _, n in hits if n > common}, reverse=True)
            for length in candidates:
                # A later recurrent checkpoint does not imply an earlier one.
                exact = self._hits(request, length)
                end = max(
                    (
                        self.depths[gid] + 1
                        for gid, (_, n) in enumerate(exact)
                        if n < length
                    ),
                    default=0,
                )
                if end == 0 or end >= len(self.groups):
                    continue
                if not allow_allocate:
                    # Another repaired request owns the handoff. Cold/full-hit
                    # peers can still enter its normal batch; a peer needing
                    # repair must be rechecked on the next scheduling turn.
                    self.attempted.discard(request.request_id)
                    return
                retained = list(
                    {
                        b.block_id: b
                        for gid, (blocks, _) in enumerate(exact)
                        if self.depths[gid] >= end
                        for b in blocks
                        if not b.is_null
                    }.values()
                )
                count = length // self.block_size
                recurrent_columns = {
                    min(start + self.max_chunk_tokens, length) // self.block_size - 1
                    for start in range(0, length, self.max_chunk_tokens)
                }
                columns = [
                    ()
                    if depth >= end
                    else (
                        sorted(recurrent_columns)
                        if isinstance(group.kv_cache_spec, MambaSpec)
                        else range(count)
                    )
                    for depth, group in zip(self.depths, self.groups)
                ]
                required = sum(map(len, columns))
                unpinned = sum(b.ref_cnt == 0 for b in retained)
                if required > self.pool.get_num_free_blocks() - unpinned:
                    self.stats["allocation_fallbacks"] += 1
                    continue
                self.pool.touch(retained)
                allocated = []
                try:
                    allocated = self.pool.get_new_blocks(required)
                    iterator = iter(allocated)
                    destinations = []
                    for indices in columns:
                        blocks = [self.pool.null_block] * count
                        for index in indices:
                            blocks[index] = next(iterator)
                        destinations.append(blocks)
                    self.active = RepairLease(
                        request, end, length, tuple(destinations), retained, allocated
                    )
                except BaseException:
                    self.pool.free_blocks(allocated)
                    self.pool.free_blocks(retained)
                    raise
                self.stats["repairs_started"] += 1
                self.stats["retained_pages"] += len(retained)
                self.stats["destination_pages"] += required
                self.stats["peak_destination_pages"] = max(
                    self.stats["peak_destination_pages"], required
                )
                self.stats["peak_retained_pages"] = max(
                    self.stats["peak_retained_pages"], len(retained)
                )
                self.emit(
                    "repair_plan",
                    request=request.request_id,
                    session=request.session_id,
                    boundary=length,
                    native_common=common,
                    end_layer=end,
                    group_hit_tokens=[n for _, n in exact],
                    missing_layers=sorted(
                        self.depths[g] for g, (_, n) in enumerate(exact) if n < length
                    ),
                )
                return
        finally:
            self.stats["plan_ns"] += time.perf_counter_ns() - started
            self.stats["plan_cpu_ns"] += time.thread_time_ns() - started_cpu

    def schedule(self, request: Request | None) -> SchedulerOutput | None:
        if self.handoff is not None:
            return None
        if self.active is None and request is not None:
            self.prepare(request)
        lease = self.active
        if lease is None:
            return None
        if lease.in_flight:
            raise RuntimeError("Layerwise repair requires one in-flight subbatch")
        if lease.cancelled:
            self._release(published=False)
            return None
        count = min(self.max_chunk_tokens, lease.num_tokens - lease.computed)
        output = SchedulerOutput.make_empty()
        rid = lease.request.request_id
        output.num_scheduled_tokens = {rid: count}
        output.total_num_scheduled_tokens = count
        output.num_common_prefix_blocks = [0] * len(self.groups)
        output.layerwise_recovery_end_layer = lease.end_layer
        output.layerwise_recovery_last_chunk = (
            lease.computed + count == lease.num_tokens
        )
        ids = tuple([b.block_id for b in group] for group in lease.destinations)
        if lease.computed == 0:
            output.scheduled_new_reqs = [
                NewRequestData.from_request(
                    lease.request,
                    ids,
                    prefill_token_ids=list(lease.request.all_token_ids),
                )
            ]
            if self.manager.kv_cache_config.needs_kv_cache_zeroing:
                output.new_block_ids_to_zero = [b.block_id for b in lease.allocated]
        else:
            output.scheduled_cached_reqs = CachedRequestData(
                req_ids=[rid],
                resumed_req_ids=set(),
                new_token_ids=[],
                all_token_ids={},
                new_block_ids=[None],
                num_computed_tokens=[lease.computed],
                num_output_tokens=[0],
            )
        lease.in_flight = True
        return output

    def complete(self, output: SchedulerOutput, result: "ModelRunnerOutput") -> None:
        lease = self.active
        if lease is None or not lease.in_flight:
            raise RuntimeError("Unexpected layerwise repair completion")
        if result.layerwise_recovery_completed != lease.request.request_id:
            # No fence acknowledgement: keep all pages quarantined.
            raise RuntimeError("Missing layerwise repair GPU fence acknowledgement")
        count = min(self.max_chunk_tokens, lease.num_tokens - lease.computed)
        if (
            output.num_scheduled_tokens != {lease.request.request_id: count}
            or output.layerwise_recovery_end_layer != lease.end_layer
            or result.sampled_token_ids
        ):
            raise RuntimeError("Inconsistent layerwise repair completion")
        lease.in_flight = False
        self.stats["repair_attempted_subbatches"] += 1
        self.stats["repair_attempted_layer_tokens"] += count * lease.end_layer
        for name, value in (result.layerwise_recovery_timings or {}).items():
            self.stats[name] += value
        if lease.cancelled or result.layerwise_recovery_error is not None:
            self.stats["cancelled" if lease.cancelled else "compute_fallbacks"] += 1
            if result.layerwise_recovery_error is not None:
                logger.warning(
                    "Layerwise repair failed for %s; native recompute fallback: %s",
                    lease.request.request_id,
                    result.layerwise_recovery_error,
                )
            self._release(published=False)
            return
        lease.computed += count
        self.stats["repair_layer_tokens"] += count * lease.end_layer
        self.stats["skipped_upper_layer_tokens"] += count * (
            len(self.groups) - lease.end_layer
        )
        self.stats["repair_subbatches"] += 1
        if lease.computed < lease.num_tokens:
            return
        started = time.perf_counter_ns()
        started_cpu = time.thread_time_ns()
        try:
            for gid, blocks in enumerate(lease.destinations):
                if self.depths[gid] >= lease.end_layer:
                    continue
                # Only the final recurrent checkpoint is valid after chunking.
                mask = None
                if isinstance(self.groups[gid].kv_cache_spec, MambaSpec):
                    mask = [False] * (len(blocks) - 1) + [True]
                self.pool.cache_full_blocks(
                    lease.request,
                    blocks,
                    0,
                    len(blocks),
                    self.block_size,
                    gid,
                    block_mask=mask,
                )
            self.stats["repairs_published"] += 1
            hits = self._hits(lease.request, lease.num_tokens)
            if all(n == lease.num_tokens for _, n in hits):
                self.note_cache_hit(
                    lease.request, tuple(b for b, _ in hits), lease.num_tokens
                )
            self.emit(
                "repair_publish",
                request=lease.request.request_id,
                session=lease.request.session_id,
                boundary=lease.num_tokens,
                end_layer=lease.end_layer,
            )
        except Exception:
            self._release(published=False)
            self.stats["publication_fallbacks"] += 1
            logger.exception("Layerwise repair publication rolled back")
        else:
            self._release(published=True)
        finally:
            self.stats["publish_ns"] += time.perf_counter_ns() - started
            self.stats["publish_cpu_ns"] += time.thread_time_ns() - started_cpu

    def _release(self, *, published: bool) -> None:
        lease = self.active
        assert lease is not None and not lease.in_flight
        started = time.perf_counter_ns()
        started_cpu = time.thread_time_ns()
        if not published:
            self.pool.evict_blocks({b.block_id for b in lease.allocated})
        if published:
            self.handoff = lease
        else:
            self.pool.free_blocks(lease.allocated)
            self.pool.free_blocks(lease.retained)
        self.active = None
        self.stats["release_ns"] += time.perf_counter_ns() - started
        self.stats["release_cpu_ns"] += time.thread_time_ns() - started_cpu

    def forget(self, request_id: str) -> None:
        self.attempted.discard(request_id)
        self.observed.pop(request_id, None)
        self.last_native_hit.pop(request_id, None)
        if self.handoff is not None and self.handoff.request.request_id == request_id:
            self.finish_handoff()
        if self.active is not None and self.active.request.request_id == request_id:
            self.active.cancelled = True
            if not self.active.in_flight:
                self.stats["cancelled"] += 1
                self._release(published=False)

    def finish_handoff(self, admitted=None) -> None:
        """Called after native admission has had an opportunity to pin hits."""
        lease = self.handoff
        if lease is not None:
            rid = lease.request.request_id
            if admitted is not None and rid not in admitted:
                self.stats["handoff_wait_steps"] += 1
                return
            if admitted is not None:
                hit = self.last_native_hit.get(rid, 0)
                self.stats["handoffs_admitted"] += 1
                self.stats["handoff_native_cached_tokens"] += hit
                self.stats["handoff_zero_hit_admissions"] += int(hit == 0)
                self.emit(
                    "repair_admission",
                    request=rid,
                    session=lease.request.session_id,
                    published_tokens=lease.num_tokens,
                    native_cached_tokens=hit,
                )
            started = time.perf_counter_ns()
            started_cpu = time.thread_time_ns()
            self.pool.free_blocks(lease.allocated)
            self.pool.free_blocks(lease.retained)
            self.handoff = None
            self.stats["release_ns"] += time.perf_counter_ns() - started
            self.stats["release_cpu_ns"] += time.thread_time_ns() - started_cpu

    def snapshot(self) -> dict:
        return {
            "counters": dict(self.stats),
            "evicted_by_group": dict(self.policy.evicted_by_group),
            "eviction_selection_ns": self.policy.selection_ns,
            "evicted_bytes": sum(
                count * self.groups[gid].kv_cache_spec.page_size_bytes
                for gid, count in self.policy.evicted_by_group.items()
            ),
            "active": self.active is not None,
            "handoff": self.handoff is not None,
            "checkpoint_policy": self.policy.snapshot(),
        }
