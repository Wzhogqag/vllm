# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, serialized prefix-layer repair for singleton Qwen hybrid caches."""

import functools
import re
import time
from collections import Counter, OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from itertools import accumulate
from typing import TYPE_CHECKING, NamedTuple

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, LayerRestore
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.layerwise_policy import (
    LayerwiseCosts,
    discount_ancestors,
    select_last_copies,
)
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.request import Request

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        LayerOffload,
    )
    from vllm.v1.core.kv_cache_coordinator import JointBlockLookup
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput


def layer_number(name: str) -> int:
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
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
        "per_layer grouping": kv.hybrid_per_layer,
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
        "bounded tiered transfer": (
            config.kv_transfer_config is not None
            and config.kv_transfer_config.kv_connector == "OffloadingConnector"
            and config.additional_config.get("hybrid_layer_restore") is True
            and config.ec_transfer_config is None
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


class RestoreEstimate(NamedTuple):
    local_tokens: int
    transfer_us: float
    use_local: tuple[KVCacheBlocks, int, int] | None = None


class RepairCandidate(NamedTuple):
    cols: int
    missing: list[int]
    local: list[dict[int, KVCacheBlock]]
    external: dict[int, dict[int, KVCacheBlock]]
    chunks: tuple[int, ...]
    expected: dict[tuple[int, int], bytes | int]


class RepairStart(NamedTuple):
    start: int
    chunks: tuple[int, ...]
    sources: dict[int, list[KVCacheBlock]]


@dataclass
class PausedPrefill:
    """One private, completed boundary. Only the recurrent states stay pinned."""

    owner: Request
    end: int
    rows: "KVCacheBlocks"
    hashes: tuple[BlockHash, ...]
    states: list[KVCacheBlock]


@dataclass
class RepairLease:
    request: Request
    end_layer: int
    num_tokens: int
    destinations: tuple[list[KVCacheBlock], ...]
    retained: list[KVCacheBlock]
    allocated: list[KVCacheBlock]
    low_count: int
    hashes: tuple[BlockHash, ...]
    receiving: bool
    chunks: tuple[int, ...]
    expected: dict[tuple[int, int], bytes | int]
    start: int = 0
    chunk_index: int = 0
    computed: int = 0
    in_flight: bool = False
    cancelled: bool = False
    # Check indices after the missing pages, paired with an original GPU
    # check index or the digest of the actual CPU / file source.
    overlaps: dict[int, int | bytes | None] = field(default_factory=dict)


class LayerwiseCacheRecovery:
    """Own private cache rows during serialized, fence-acknowledged recovery.

    First promote and pin the high layers. Never change the real request's
    counters or reuse an existing row as a destination for recomputation.
    Only publish after all upper loads and all lower forwards complete.
    """

    def __init__(
        self,
        manager: "KVCacheManager",
        lookup: "JointBlockLookup",
        layers: "LayerOffload",
        max_chunk_tokens: int,
        *,
        peak_admission: bool = False,
        resume_prefill: bool = False,
        cold_prefill: str = "full",
        verify_sources: bool = False,
        joint_staging: bool = False,
        cost_repair: bool = False,
        cost_eviction: bool = False,
        time_admission: bool = False,
        batch_eviction: bool = False,
        time_repair: bool = False,
        metadata_only: bool = False,
        costs_us: dict[str, float] | None = None,
    ):
        self.manager = manager
        self.pool = manager.block_pool
        self.lookup = lookup
        self.layers = layers
        self.groups = manager.kv_cache_config.kv_cache_groups
        self.block_size = self.pool.hash_block_size
        if any(g.kv_cache_spec.block_size != self.block_size for g in self.groups):
            raise ValueError("Recovery requires matching hash geometry")
        self.max_chunk_tokens = max_chunk_tokens // self.block_size * self.block_size
        if not self.max_chunk_tokens:
            raise ValueError("Recovery requires at least one aligned block per step")
        self.depths = tuple(layer_number(g.layer_names[0]) for g in self.groups)
        self.layers.cache.depths = self.depths
        widths = []
        for group in self.groups:
            spec = group.kv_cache_spec
            if isinstance(spec, MambaSpec):
                widths.append(replace(spec, page_size_padded=None).page_size_bytes)
            else:
                assert isinstance(spec, FullAttentionSpec)
                widths.append(spec.unpadded_page_size_bytes)
        self.layers.cache.page_bytes = tuple(widths)
        self.time_admission = time_admission
        self.time_repair = time_repair
        if metadata_only and verify_sources:
            raise ValueError("Choose metadata-only or full source verification")
        self.metadata_only = self.layers.cache.metadata_only = metadata_only
        self.costs = (
            LayerwiseCosts.parse(costs_us, metadata_only=metadata_only)
            if time_repair or time_admission or batch_eviction
            else None
        )
        self.pending_io: tuple[str, int, int] | None = None
        self.layers.cache.verify_sources = not metadata_only and (
            verify_sources or time_repair or time_admission or batch_eviction
        )
        self.layers.joint_staging = joint_staging
        self.cost_repair = cost_repair
        # A prefix hash identifies tokens, not the numerical history of a
        # particular cache row. Replay is a hint. Only matching bytes authorize
        # publication, even if a more recent producer used different batches.
        self.history: OrderedDict[BlockHash, tuple[int, ...]] = OrderedDict()
        self.history_limit = len(self.pool.blocks) * 4
        self.paths: OrderedDict[BlockHash, tuple[BlockHash, ...]] = OrderedDict()
        self.path_columns = 0
        self.layers.cache.rank_eviction = self._rank_eviction if cost_eviction else None
        self.layers.cache.rank_primary = batch_eviction
        if batch_eviction:
            self.layers.cache.rank_eviction = self._rank_batch
        self.linear = {
            i
            for i, g in enumerate(self.groups)
            if isinstance(g.kv_cache_spec, MambaSpec)
        }
        self.anchor = max(self.linear, key=self.depths.__getitem__)
        self.active: RepairLease | None = None
        self.attempted: set[str] = set()
        self.audit_callback = None
        self.stats: Counter[str] = Counter()
        self.peak_admission = peak_admission or time_admission
        self.resume_prefill = resume_prefill
        self.paused: PausedPrefill | None = None
        self.completed: dict[str, tuple[int, BlockHash]] = {}
        if cold_prefill not in ("full", "wait", "aligned") or (
            cold_prefill != "full" and not self.peak_admission
        ):
            raise ValueError(
                "Cold prefill requires full, or wait/aligned with peak admission"
            )
        self.cold_prefill = cold_prefill
        self.window: tuple[Request, int] | None = None
        if (self.peak_admission or resume_prefill) and any(
            isinstance(g.kv_cache_spec, MambaSpec)
            and g.kv_cache_spec.num_prefill_checkpoint_blocks
            for g in self.groups
        ):
            raise ValueError("Prefill controls require boundary-only Mamba states")

    def _pause_event(self, event: str, point: PausedPrefill, reason: str) -> None:
        self.stats[event] += 1
        if (trace := self.manager.allocation_trace) is not None:
            trace.emit(
                event,
                owner=point.owner.request_id,
                prefix=point.end,
                pinned=len(point.states),
                reason=reason,
            )

    def release_pause(self, reason: str) -> None:
        point = self.paused
        if point is None:
            return
        self.paused = None
        self.layers.resume_watch = None
        self.pool.free_blocks(point.states)
        if reason == "resumed":
            self.stats["resumed_tokens"] += point.end
            self._pause_event("resumed", point, reason)
        else:
            self._pause_event("pause_discarded", point, reason)

    def pause(self, request: Request) -> None:
        """Called by the sync scheduler only after the last worker fence."""
        end = request.num_computed_tokens
        cols = end // self.block_size
        completed = self.completed.pop(request.request_id, None)
        if (
            not self.resume_prefill
            or not 0 < end < request.num_prompt_tokens
            or end % self.block_size
            or request.num_in_flight_tokens
            or request.num_output_tokens
            or request.mm_features
            or request.prompt_embeds is not None
            or not self.manager.prefix_cache_lookup_enabled(request)
            or len(request.block_hashes) < cols
            or completed != (end, request.block_hashes[cols - 1])
        ):
            return
        rows = []
        states = []
        watch = set()
        for gid, row in enumerate(self.manager.get_blocks(request.request_id).blocks):
            if len(row) != cols:
                return
            if gid in self.linear:
                state = row[-1]
                if state.is_null or state.ref_cnt <= 0:
                    return
                if state.block_hash is not None and state.block_hash != (
                    make_block_hash_with_group_id(request.block_hashes[cols - 1], gid)
                ):
                    return
                states.append(state)
                rows.append([self.pool.null_block] * (cols - 1) + [state])
            else:
                for i, page in enumerate(row):
                    if (
                        page.is_null
                        or page.ref_cnt <= 0
                        or page.block_hash_num_tokens != (i + 1) * self.block_size
                        or page.block_hash
                        != make_block_hash_with_group_id(request.block_hashes[i], gid)
                    ):
                        return
                    watch.add(page.block_id)
                rows.append(list(row))
        self.release_pause("replaced")
        self.pool.touch(states)
        self.layers.resume_watch = watch
        self.paused = PausedPrefill(
            request,
            end,
            self.manager.create_kv_cache_blocks(tuple(rows)),
            tuple(request.block_hashes[:cols]),
            states,
        )
        self._pause_event("paused", self.paused, "preempted")

    def resume(self, request: Request) -> PausedPrefill | None:
        """Never reconstruct a paused row from the token hash alone."""
        point = self.paused
        if point is None or point.owner is not request:
            return None
        watch = self.layers.resume_watch
        if (
            not self.manager.prefix_cache_lookup_enabled(request)
            or tuple(request.block_hashes[: len(point.hashes)]) != point.hashes
            or request.num_prompt_tokens <= point.end
            or request.num_output_tokens
            or watch is None
        ):
            self.release_pause("changed_request")
            return None
        for gid, row in enumerate(point.rows.blocks):
            if gid in self.linear:
                if row[-1].ref_cnt <= 0 or row[-1].is_null:
                    self.release_pause("missing_state")
                    return None
                continue
            for i, page in enumerate(row):
                if (
                    page.block_id not in watch
                    or page.block_hash_num_tokens != (i + 1) * self.block_size
                    or page.block_hash
                    != make_block_hash_with_group_id(point.hashes[i], gid)
                ):
                    self.release_pause("reused_history")
                    return None
        return point

    def cold_limit(
        self, request: Request, peers: list[Request], first: int
    ) -> tuple[int | None, int]:
        """Opt-in alternative to waiting for every decoder before starting.

        Reserve each decoder all the way to its output cap. The prefill may
        only use the remaining columns, and only until its next legal stop.
        No restoration, repair or competing prefill uses this exception.
        """
        if (
            self.cold_prefill == "full"
            or self.window is not None
            or self.paused is not None
            or request.num_preemptions
            or request.mm_features
            or request.prompt_embeds is not None
            or request.num_output_tokens
            or not peers
            or any(not p.num_output_tokens for p in peers)
            or not 0 < first < request.num_tokens
            or first % self.block_size
        ):
            return None, 0
        reserve = sum(self.peer_reservation(p, p.max_tokens) for p in peers)
        full = len(self.groups) - len(self.linear)
        if not full:
            return None, 0
        usable = (
            self.pool.get_num_free_blocks()
            - self.manager.watermark_blocks
            - reserve
            - 2 * len(self.linear)
        )
        limit = (usable // full) * self.block_size
        if first <= limit < request.num_tokens:
            return limit, reserve
        return None, 0

    def limit_chunk(
        self,
        request: Request,
        count: int,
        scheduled: dict[str, int],
        running: list[Request],
    ) -> int:
        window = self.window
        if window is None or request is not window[0]:
            return count
        _, end = window
        peers = [p for p in running if p is not request]
        if not any(p.request_id in scheduled for p in peers):
            # Never idle if nobody else can make progress.
            self.window = None
            return count
        remaining = end - request.num_computed_tokens
        assert remaining >= 0
        if count <= remaining:
            return count
        # A decoder may have finished or crossed a column since admission.
        # Recompute from physical occupancy at the first constrained chunk.
        reserved = sum(self.peer_reservation(p, p.max_tokens) for p in peers)
        gap = (
            self.peer_reservation(request, 0)
            + reserved
            + self.manager.watermark_blocks
            - self.pool.get_num_free_blocks()
        )
        if gap <= 0:
            self.window = None
            return count
        full = len(self.groups) - len(self.linear)
        cols = cdiv(request.num_tokens, self.block_size) - cdiv(gap, full)
        remaining = max(0, cols * self.block_size - request.num_computed_tokens)
        self.window = request, request.num_computed_tokens + remaining
        if count <= remaining:
            return count
        size = remaining if self.cold_prefill == "aligned" else 0
        event = "short_chunk_proposed" if size else "wait_peer"
        self.stats[event] += 1
        if (trace := self.manager.allocation_trace) is not None:
            trace.emit(
                event,
                owner=request.request_id,
                peers=[p.request_id for p in peers],
                reserved=reserved,
                gap=gap,
                prefix=request.num_computed_tokens,
                proposed=count,
                granted=size,
            )
        return size

    def extra_states(
        self,
        request: Request,
        prefix: int,
        first_chunk: int,
        hits: "KVCacheBlocks",
        resuming: bool,
    ) -> int:
        """Additional positions not charged by the normal full-length gate.

        The base gate already pays for one destination and every idle local
        hit. Restored inputs are paid by the restore branch. A cold multi-step
        prefill needs two states, as does a multi-step continuation after its
        first (shared, not reclaimable) input has been read.
        """
        last = cdiv(request.num_tokens, self.block_size)
        # A zero-token asynchronous load still buys one following output
        # column. The restored input itself is charged at the restore gate.
        if last <= cdiv(prefix + (first_chunk or 1), self.block_size):
            return 0
        if prefix == 0:
            return len(self.linear)
        if resuming:
            return 0
        if request.num_computed_tokens:
            # Just finished an asynchronous restore. The request already
            # owns its input. A second reference prevents its retirement.
            rows = self.manager.get_blocks(request.request_id).blocks
            return sum(bool(rows[g]) and rows[g][-1].ref_cnt > 1 for g in self.linear)
        return sum(
            bool(hits.blocks[g]) and hits.blocks[g][-1].ref_cnt > 0 for g in self.linear
        )

    def peer_reservation(self, peer: Request, steps: int) -> int:
        """Estimate from physical rows, including allocations earlier this step.

        Forecast a decoder's next column over the arriving prompt's nominal
        chunk count. Do not reserve its entire output budget. For ongoing
        prefills reserve at least the rest of the input (also during I/O).
        """
        end = min(
            self.manager.max_model_len,
            peer.num_prompt_tokens + peer.max_tokens - 1,
            peer.num_tokens + steps,
        )
        cols = cdiv(end, self.block_size)
        needed = 0
        rows = self.manager.get_blocks(peer.request_id).blocks
        for gid, row in enumerate(rows):
            extra = cols - len(row)
            if extra <= 0:
                continue
            if gid not in self.linear:
                needed += extra
                continue
            # Only the penultimate live state can retire before the next
            # allocation. Never claim credit for a shared reference.
            manager = self.manager.coordinator.single_type_managers[gid]
            assert isinstance(manager, MambaManager)
            prev = manager.last_state_block_idx.get(peer.request_id)
            recyclable = (
                prev is not None
                and prev < len(row) - 1
                and not row[prev].is_null
                and row[prev].ref_cnt == 1
            )
            needed += int(not recyclable)
            if extra > 1 and (not row or row[-1].ref_cnt > 1):
                needed += 1
        return needed

    def emit(self, event: str, **data) -> None:
        if self.audit_callback is not None:
            self.audit_callback({"event": event, **data})

    def record_chunk(self, request: Request, count: int) -> None:
        """Record completed, aligned ordinary prefill chunks only."""
        end = request.num_computed_tokens
        if (
            count <= 0
            or count > self.max_chunk_tokens
            or count % self.block_size
            or end < count
            or end > request.num_prompt_tokens
            or end % self.block_size
            or end // self.block_size > len(request.block_hashes)
        ):
            return
        key = request.block_hashes[end // self.block_size - 1]
        if self.resume_prefill and end < request.num_prompt_tokens:
            self.completed[request.request_id] = end, key
        if self.layers.cache.rank_eviction is not None:
            path = tuple(request.block_hashes[: end // self.block_size])
            self.path_columns += len(path) - len(self.paths.pop(key, ()))
            self.paths[key] = path
            while self.path_columns > self.history_limit:
                self.path_columns -= len(self.paths.popitem(last=False)[1])
        start = (end - count) // self.block_size
        # Snapshot the complete sequence. Recomputing a shorter, shared
        # endpoint later must not silently change a descendant's chunking.
        prior = self.history.get(request.block_hashes[start - 1]) if start else ()
        if prior is None:
            self.history.pop(key, None)
            return
        self.history[key] = (*prior, count)
        self.history.move_to_end(key)
        if len(self.history) > self.history_limit:
            self.history.popitem(last=False)

    def _rank_eviction(
        self, eligible: list[OffloadKey], limit: int
    ) -> list[OffloadKey]:
        """Charge one extra replay per dependent endpoint and layer.

        Estimate at the start of the eviction batch. A set of Full columns
        in the same layer sharing the same readers requires one replay.
        The file LRU breaks ties. Never consult future requests.
        """
        cache = self.layers.cache
        readers: dict[bytes, list[BlockHash]] = {}
        for endpoint, path in self.paths.items():
            anchor = OffloadKey(make_block_hash_with_group_id(endpoint, self.anchor))
            if anchor in cache.lost or self.lookup.get_cached_block(
                endpoint, [self.anchor]
            ):
                for h in path:
                    readers.setdefault(h, []).append(endpoint)

        def owners(key: OffloadKey) -> tuple[BlockHash, ...]:
            h = BlockHash(get_offload_block_hash(key))
            if get_offload_group_idx(key) in self.linear:
                return (h,) if h in self.paths else ()
            return tuple(readers.get(h, ()))

        damage: Counter[BlockHash] = Counter()
        for key in cache.lost:
            if cache.lookup_end(key) is not None:
                continue
            gid = get_offload_group_idx(key)
            deps = owners(key)
            if not deps or self.pool.get_cached_block(
                BlockHash(get_offload_block_hash(key)), [gid]
            ):
                continue
            for h in deps:
                damage[h] = max(damage[h], self.depths[gid] + 1)

        batches: dict[tuple[int, tuple[BlockHash, ...]], list[OffloadKey]] = {}
        scores: dict[OffloadKey, float] = {}
        for key in eligible:
            depth = self.depths[get_offload_group_idx(key)] + 1
            deps = owners(key)
            if not deps:
                # A forgotten path does not prove zero future reuse.
                scores[key] = depth * cache.ends[key]
            else:
                batches.setdefault((depth, deps), []).append(key)
        for (depth, deps), keys in batches.items():
            cost = sum(
                len(self.paths[h]) * self.block_size * max(0, depth - damage[h])
                for h in deps
            )
            per_page = cost / min(limit, len(keys))
            scores.update(dict.fromkeys(keys, per_page))
        selected = sorted(eligible, key=scores.__getitem__)[:limit]
        self.stats["cost_eviction_batches"] += 1
        self.stats["shared_full_eligible"] += sum(
            len(keys) for (_, deps), keys in batches.items() if len(deps) > 1
        )
        self.stats["shared_full_removed"] += sum(len(owners(k)) > 1 for k in selected)
        return selected

    def _rank_batch(self, eligible: list[OffloadKey], limit: int) -> list[OffloadKey]:
        """Account for shared Full rows, missing states and earlier choices."""
        started = time.perf_counter_ns()
        costs = self.costs
        assert costs is not None
        cache = self.layers.cache
        total = len(self.groups)
        readers: dict[OffloadKey, list[BlockHash]] = {}
        plans: dict[BlockHash, list[float]] = {}
        damage = dict.fromkeys(self.paths, 0)
        gpu = self.pool.cached_block_hash_to_block
        candidates = set(eligible)

        # Different endpoints may depend on the very same Full column.
        # Inspect it once per batch, but charge it to every dependent path.
        @functools.cache
        def page_cost(block: BlockHash, gid: int) -> tuple[OffloadKey, int, float, int]:
            raw = make_block_hash_with_group_id(block, gid)
            key = OffloadKey(raw)
            if gpu.get_one_block(raw) is not None:
                return key, 2, 0.0, 0
            if cache.in_cpu(key):
                return key, 2, costs.cpu_to_gpu, 0
            if key in cache.files:
                return key, 1, costs.ssd_read + costs.cpu_to_gpu, 0
            if key in cache.writing or key in cache.reading:
                return key, 1, 0.0, 0
            loss = self.depths[gid] + 1 if cache.lost.get(key) else total
            return key, 1, 0.0, loss

        for h, path in self.paths.items():
            checks = [0] * total
            transfers = [0.0] * total
            for gid, depth in enumerate(self.depths):
                for col in (len(path) - 1,) if gid in self.linear else range(len(path)):
                    key, count, transfer, loss = page_cost(path[col], gid)
                    checks[depth] += count
                    transfers[depth] += transfer
                    if key in candidates:
                        readers.setdefault(key, []).append(h)
                    if loss:
                        damage[h] = max(damage[h], loss if h in self.history else total)
            plans[h] = costs.replay_costs(
                len(path) * self.block_size, checks, transfers
            )
        discount_ancestors(self.paths, plans, damage)
        groups: dict[tuple[int, tuple[BlockHash, ...]], list[OffloadKey]] = {}
        for key in eligible:
            deps = tuple(readers.get(key, ()))
            depth = self.depths[get_offload_group_idx(key)] + 1
            if not deps:
                # A forgotten path gives no proof that a replay is possible.
                h = BlockHash(get_offload_block_hash(key))
                if h not in plans:
                    native = cache.ends[key] * costs.token_layer * total
                    plans[h] = [0.0] * total + [native]
                damage.setdefault(h, 0)
                deps = (h,)
                depth = total
            elif (
                not self.metadata_only and key in cache.files and not cache.files[key]
            ) or any(h not in self.history for h in deps):
                depth = total
            groups.setdefault((depth, deps), []).append(key)
        selected = select_last_copies(groups, plans, damage, total, limit)
        self.stats["eviction_ns"] += time.perf_counter_ns() - started
        self.stats["batch_evictions"] += 1
        self.stats["shared_full_eligible"] += sum(
            len(readers.get(key, ())) > 1 for key in eligible
        )
        self.stats["shared_full_removed"] += sum(
            len(readers.get(key, ())) > 1 for key in selected
        )
        return selected

    def note_wait(self, request: Request) -> None:
        cache = self.layers.cache
        if self.time_admission and (cache.reading or cache.writing or self.layers.pins):
            self.pending_io = (
                request.request_id,
                cache.io_version,
                time.perf_counter_ns(),
            )

    def still_waiting(self, request: Request) -> bool:
        """A repeated poll never reuses a hit list or an allocation decision."""
        if self.pending_io is None:
            return False
        rid, version, started = self.pending_io
        if rid != request.request_id:
            return False
        cache = self.layers.cache
        self.layers.manager._maybe_process_finished_jobs()
        if cache.io_version == version and (
            cache.reading or cache.writing or self.layers.pins
        ):
            self.stats["deferred_lookups"] += 1
            return True
        self.stats["wait_io_ns"] += time.perf_counter_ns() - started
        self.pending_io = None
        return False

    def _transfer_cost(
        self,
        external: dict[int, dict[int, KVCacheBlock]],
        rebuild_tokens: int,
        end_layer: int = 0,
    ) -> float:
        assert self.costs is not None
        keys: set[OffloadKey] = set()
        for gid, columns in external.items():
            if self.depths[gid] >= end_layer:
                for block in columns.values():
                    assert block.block_hash is not None
                    keys.add(OffloadKey(block.block_hash))
        full = len(self.groups) - len(self.linear)
        return self.costs.transfer(
            self.layers.cache, keys, max(0, rebuild_tokens) // self.block_size * full
        )

    def price_restore(self, request: Request, restore: LayerRestore) -> RestoreEstimate:
        """Share the dry GPU lookup and the read estimate with repair planning."""
        assert self.costs is not None
        local = self.manager.get_computed_blocks(request, emit_events=False)
        end = local[1]
        transfer = self._transfer_cost(restore.holes, restore.tokens - end)
        compute = (restore.tokens - end) * len(self.groups) * self.costs.token_layer
        if not self.time_admission:
            # A non-stageable restore will eventually fall back to the GPU.
            return RestoreEstimate(
                end, compute if transfer == float("inf") else transfer
            )
        if transfer < compute:
            return RestoreEstimate(end, transfer)
        self.stats["local_prefills"] += 1
        self.emit(
            "local_prefill",
            request=request.request_id,
            local=end,
            joint=restore.tokens,
            transfer_us=None if transfer == float("inf") else transfer,
            compute_us=compute,
        )
        if self.manager.enable_kv_cache_events:
            local = self.manager.get_computed_blocks(request)
        return RestoreEstimate(end, 0.0, local)

    def _candidates(self, request: Request, common: int) -> Iterator[RepairCandidate]:
        """Search aligned endpoints. Absence alone never proves eviction."""
        cache = self.layers.cache
        hashes = request.block_hashes

        # Endpoints share Full columns. Reuse a read only within this dry
        # search. The next admission attempt after an I/O or allocation
        # always starts with an empty view, including for missing entries.
        @functools.cache
        def source(gid: int, col: int) -> KVCacheBlock | bytes | int | None:
            found = self.lookup.get_cached_block(hashes[col], [gid])
            if found:
                page = found[0]
                if page.block_hash_num_tokens != (col + 1) * self.block_size:
                    return None
                return page
            k = OffloadKey(make_block_hash_with_group_id(hashes[col], gid))
            evidence = cache.lost.get(k)
            if (
                evidence is None
                or (self.metadata_only and type(evidence) is not int)
                or (not self.metadata_only and not isinstance(evidence, bytes))
                or k in cache.reading
                or k in cache.writing
                or cache.policy.get(k) is not None
                or self.depths[gid] == len(self.groups) - 1
            ):
                return None
            return evidence

        bound = min((request.num_tokens - 1) // self.block_size, len(hashes))
        for cols in range(bound, common // self.block_size, -1):
            # Most aligned columns never held an exact recurrent checkpoint.
            key = make_block_hash_with_group_id(hashes[cols - 1], self.anchor)
            if OffloadKey(key) not in cache.lost and not self.lookup.get_cached_block(
                hashes[cols - 1], [self.anchor]
            ):
                continue
            missing: set[int] = set()
            expected: dict[tuple[int, int], bytes | int] = {}
            local: list[dict[int, KVCacheBlock]] = [{} for _ in self.groups]
            external: dict[int, dict[int, KVCacheBlock]] = {}
            for gid, depth in enumerate(self.depths):
                indices = (cols - 1,) if gid in self.linear else range(cols)
                for col in indices:
                    page = source(gid, col)
                    if page is None:
                        break
                    if isinstance(page, (bytes, int)):
                        missing.add(depth)
                        expected[gid, col] = page
                    elif page.pool is self.pool:
                        local[gid][col] = page
                    else:
                        external.setdefault(gid, {})[col] = page
                else:
                    continue
                break
            else:
                if missing:
                    chunks = self.history.get(hashes[cols - 1])
                    if not chunks or sum(chunks) != cols * self.block_size:
                        self.stats["missing_history"] += 1
                        continue
                    yield RepairCandidate(
                        cols, sorted(missing), local, external, chunks, expected
                    )

    def _restarts(
        self,
        request: Request,
        chunks: tuple[int, ...],
        end_layer: int,
        headroom: int,
    ) -> Iterator[RepairStart]:
        """Only restart at a completed producer cut with every low input on GPU."""
        low = [gid for gid, d in enumerate(self.depths) if d < end_layer]
        # The initial state must not alias either of the two private destinations.
        if headroom < sum(g in self.linear for g in low):
            yield RepairStart(0, chunks, {})
            return
        hashes = request.block_hashes
        stops = list(accumulate(chunks))
        for step in range(len(chunks) - 1, 0, -1):
            start = stops[step - 1]
            col = start // self.block_size
            if self.history.get(hashes[col - 1]) != chunks[:step]:
                continue
            sources: dict[int, list[KVCacheBlock]] = {}
            for gid in low:
                pages = []
                for i in (col - 1,) if gid in self.linear else range(col):
                    hit = self.pool.get_cached_block(hashes[i], [gid])
                    if (
                        not hit
                        or hit[0].block_hash_num_tokens != (i + 1) * self.block_size
                    ):
                        break
                    pages.append(hit[0])
                else:
                    sources[gid] = pages
                    continue
                break
            else:
                yield RepairStart(start, chunks[step:], sources)
        yield RepairStart(0, chunks, {})

    def _timed_plan(
        self,
        request: Request,
        common: int,
        ordinary: RestoreEstimate | None,
        headroom: int,
    ) -> tuple[RepairCandidate, RepairStart] | None:
        costs = self.costs
        assert costs is not None
        normal_io = ordinary.transfer_us if ordinary else 0.0
        local = ordinary.local_tokens if ordinary else common
        best = None
        best_gain = 0.0
        options = 0
        for candidate in self._candidates(request, common):
            end = candidate.missing[-1] + 1
            tokens = candidate.cols * self.block_size
            # The ordinary suffix after this boundary is common to both.
            saved = (tokens - common) * len(self.groups) * costs.token_layer
            transfer = self._transfer_cost(candidate.external, tokens - local, end)
            for restart in self._restarts(request, candidate.chunks, end, headroom):
                options += 1
                compute = (tokens - restart.start) * end * costs.token_layer
                checks = 0
                first = restart.start // self.block_size
                for gid, depth in enumerate(self.depths):
                    if depth < end and not self.metadata_only:
                        # Each recomputed page plus any GPU original. Disk
                        # originals already have a digest from the spill.
                        checks += 1 if gid in self.linear else candidate.cols - first
                        checks += sum(col >= first for col in candidate.local[gid])
                        for col, original in candidate.external.get(gid, {}).items():
                            assert original.block_hash is not None
                            if col >= first and self.layers.cache.in_cpu(
                                OffloadKey(original.block_hash)
                            ):
                                checks += 1
                estimate = (
                    compute
                    + transfer
                    + checks * costs.gpu_check
                    + len(restart.chunks) * costs.wait
                )
                gain = saved + normal_io - estimate
                if gain > best_gain:
                    best = candidate, restart
                    best_gain = gain
        self.stats["timed_options"] += options
        if options and best is None:
            self.stats["time_skips"] += 1
            self.attempted.add(request.request_id)
            self.emit(
                "time_skip", request=request.request_id, common=common, options=options
            )
        return best

    def prepare(
        self,
        request: Request,
        common: int,
        reserved: int = 0,
        *,
        ordinary: RestoreEstimate | None = None,
    ) -> bool:
        """True holds the waiting queue for a retry or an isolated repair."""
        assert self.active is None
        if (
            not self.layers.cache.lost
            or request.request_id in self.attempted
            or request.num_computed_tokens
            or request.num_preemptions
            or request.mm_features
            or request.prompt_embeds is not None
            or request.prompt_token_ids is None
            or common + self.block_size >= request.num_tokens
            or not self.manager.prefix_cache_lookup_enabled(request)
        ):
            return False
        # Conservative full-sequence bound, including every high transfer,
        # private low row, and both the input and output recurrent states.
        full = len(self.groups) - len(self.linear)
        budget = cdiv(request.num_tokens, self.block_size) * full + 2 * len(self.linear)
        trace = self.manager.allocation_trace
        free = self.pool.get_num_free_blocks()
        if trace is not None:
            trace.begin(request, "repair")
            trace.emit(
                "repair_budget",
                required=budget,
                available=free - reserved,
                reserved=reserved,
                gap=max(0, budget + reserved - free),
            )
        if budget + reserved > free:
            self.stats["budget_skips"] += 1
            return False
        started = time.perf_counter_ns()
        try:
            if self.time_repair:
                plan = self._timed_plan(
                    request, common, ordinary, free - reserved - budget
                )
                candidate = plan[0] if plan else None
            else:
                plan = None
                candidate = next(self._candidates(request, common), None)
            if candidate is None:
                if trace is not None:
                    trace.emit("no_candidate")
                return False
            cols, missing, local, external, chunks, expected = candidate
            end = missing[-1] + 1
            length = cols * self.block_size
            start = 0
            sources: dict[int, list[KVCacheBlock]] = {}
            if plan:
                start, chunks, sources = plan[1]
            elif self.cost_repair:
                if (self.layers.cache.verify_sources or self.metadata_only) and len(
                    chunks
                ) > 1:
                    start, chunks, sources = next(
                        self._restarts(request, chunks, end, free - reserved - budget)
                    )
                # Only charge compute that differs before the common end.
                # This is a work bound, not a time or bandwidth estimate.
                cost = (length - start) * end
                alternative = (length - common) * len(self.groups)
                if cost >= alternative:
                    self.stats["cost_skips"] += 1
                    self.stats["cost_avoided_layer_tokens"] += cost - alternative
                    self.emit(
                        "repair_skip",
                        request=request.request_id,
                        boundary=length,
                        native_common=common,
                        start=start,
                        cost=cost,
                        alternative=alternative,
                    )
                    self.attempted.add(request.request_id)
                    return False
            start_col = start // self.block_size
            steps = len(chunks)
            low = 0
            for gid, depth in enumerate(self.depths):
                if depth < end:
                    local[gid].clear()
                    if start:
                        first = start_col - 1 if gid in self.linear else 0
                        local[gid].update(enumerate(sources[gid], start=first))
                    external.pop(gid, None)
                    low += min(2, steps) if gid in self.linear else cols - start_col
            hits = tuple(list(pages.values()) for pages in local)
            retained = [b for group in hits for b in group]
            restore = LayerRestore(length, external) if external else None
            required = low + sum(map(len, external.values()))
            count = required + sum(p.ref_cnt == 0 for p in retained)
            assert count <= budget + (len(self.linear) if start else 0)
            assert count + reserved <= free
            if trace is not None:
                trace.emit(
                    "candidate",
                    prefix=length,
                    depth=end,
                    private=low,
                    external=required - low,
                    retained=len(retained),
                    slots=count,
                    missing=len(expected),
                )
            before = time.perf_counter_ns()
            ready = self.layers.prepare(request, count, hits, restore)
            if self.time_repair or self.time_admission:
                self.stats["tier_prepare_ns"] += time.perf_counter_ns() - before
            if trace is not None:
                trace.emit(
                    "repair_ready"
                    if ready
                    else "wait_io"
                    if ready is None
                    else "no_tier_space"
                )
            if ready is None:
                self.stats["tier_retries"] += 1
                self.note_wait(request)
                return True
            if not ready:
                self.stats["restore_fallbacks"] += 1
                if self.layers.joint_staging:
                    # A terminal failure must not alternate victim sets with
                    # the ordinary path each time its DMA completes.
                    self.attempted.add(request.request_id)
                return False
            self.pool.touch(retained)
            allocated = []
            try:
                allocated = self.pool.get_new_blocks(required)
                self.layers.committed()
                rows = tuple([self.pool.null_block] * cols for _ in self.groups)
                pages = iter(allocated)
                for gid, depth in enumerate(self.depths):
                    for col, page in local[gid].items():
                        rows[gid][col] = page
                    if depth >= end:
                        continue
                    if gid in self.linear:
                        # The previous chunk is fenced before reuse. Only the
                        # immediately preceding endpoint can be a source.
                        pair = [next(pages) for _ in range(min(2, steps))]
                        for i, endpoint in enumerate(accumulate(chunks)):
                            col = start_col + endpoint // self.block_size - 1
                            rows[gid][col] = pair[i % 2]
                    else:
                        rows[gid][start_col:] = [
                            next(pages) for _ in range(cols - start_col)
                        ]
                for gid, group in external.items():
                    for col in group:
                        rows[gid][col] = next(pages)
                assert next(pages, None) is None
                lease = RepairLease(
                    request,
                    end,
                    length,
                    rows,
                    retained,
                    allocated,
                    low,
                    tuple(request.block_hashes[:cols]),
                    restore is not None,
                    chunks,
                    expected,
                    start=start,
                    computed=start,
                )
            except BaseException:
                self.pool.free_blocks(allocated)
                self.pool.free_blocks(retained)
                raise
            self.active = lease
            self.attempted.add(request.request_id)
            if restore is not None:
                self.layers.load(
                    request, self.manager.create_kv_cache_blocks(rows), restore
                )
            self.stats["repairs_started"] += 1
            if start:
                self.stats["restarts"] += 1
                self.stats["restart_saved_layer_tokens"] += start * end
            self.stats["external_pages"] += required - low
            self.emit(
                "repair_plan",
                request=request.request_id,
                boundary=length,
                native_common=common,
                end_layer=end,
                missing_layers=missing,
                retained=len(retained),
                external=required - low,
                private=low,
                chunks=steps,
                chunk_tokens=list(chunks),
                checked_pages=0 if self.metadata_only else len(expected),
                tracked_holes=len(expected),
                restart=start,
            )
            return True
        finally:
            self.stats["plan_ns"] += time.perf_counter_ns() - started

    def received(self, rid: str, receipts: "KVConnectorOutput") -> bool:
        lease = self.active
        if lease is None or not lease.receiving or lease.request.request_id != rid:
            return False
        if receipts.invalid_block_ids or rid in (receipts.failed_recving or ()):
            raise RuntimeError("Invalid high-layer recovery transfer")
        if self.layers.scheduler._req_status.get(rid) and (
            self.layers.scheduler._req_status[rid].transfer_jobs
        ):
            raise RuntimeError("High-layer DMA is not complete")
        lease.receiving = False
        if lease.cancelled:
            self._release(published=False)
        return True

    def _check_overlap(self, lease: RepairLease, checks: list[tuple[int, int]]) -> None:
        """Verify replay agrees with the surviving part of the same low rows.

        Resolve after the allocation and DMA, not at candidate selection.
        No other allocation can run between this final chunk and publication.
        """
        cache = self.layers.cache
        for gid, depth in enumerate(self.depths):
            if depth >= lease.end_layer:
                continue
            cols = len(lease.hashes)
            first = lease.start // self.block_size
            for col in (cols - 1,) if gid in self.linear else range(first, cols):
                if (gid, col) in lease.expected:
                    continue
                pos = len(checks)
                checks.append((gid, lease.destinations[gid][col].block_id))
                found = self.lookup.get_cached_block(lease.hashes[col], [gid])
                if not found:
                    lease.overlaps[pos] = None
                    continue
                source = found[0]
                if source.pool is self.pool:
                    lease.overlaps[pos] = len(checks)
                    checks.append((gid, source.block_id))
                else:
                    assert source.block_hash is not None
                    key = OffloadKey(source.block_hash)
                    chunk = cache.policy.get(key)
                    lease.overlaps[pos] = (
                        cache.page_digest(key, int(chunk.chunk_id))
                        if chunk is not None and chunk.is_ready
                        else cache.files.get(key)
                    )

    def schedule(self) -> SchedulerOutput:
        lease = self.active
        assert lease is not None and (not lease.cancelled or lease.receiving)
        if lease.receiving:
            return SchedulerOutput.make_empty()
        if lease.in_flight:
            raise RuntimeError("Only one recovery chunk may be in flight")
        count = lease.chunks[lease.chunk_index]
        output = SchedulerOutput.make_empty()
        rid = lease.request.request_id
        output.num_scheduled_tokens = {rid: count}
        output.total_num_scheduled_tokens = count
        output.num_common_prefix_blocks = [0] * len(self.groups)
        output.layerwise_recovery_end_layer = lease.end_layer
        output.layerwise_recovery_last_chunk = (
            lease.computed + count == lease.num_tokens
        )
        if output.layerwise_recovery_last_chunk and not self.metadata_only:
            output.layerwise_recovery_checks = [
                (gid, lease.destinations[gid][col].block_id)
                for gid, col in lease.expected
            ]
            if self.layers.cache.verify_sources:
                self._check_overlap(lease, output.layerwise_recovery_checks)
        ids = tuple(
            [b.block_id for b in group]
            if self.depths[gid] < lease.end_layer
            else [self.pool.null_block.block_id] * len(group)
            for gid, group in enumerate(lease.destinations)
        )
        if lease.chunk_index == 0:
            output.scheduled_new_reqs = [
                NewRequestData.from_request(
                    lease.request,
                    ids,
                    prefill_token_ids=list(lease.request.all_token_ids),
                )
            ]
            # Only the worker's private request starts at the saved cut.
            output.scheduled_new_reqs[0].num_computed_tokens = lease.start
            if self.manager.kv_cache_config.needs_kv_cache_zeroing:
                output.new_block_ids_to_zero = [
                    b.block_id for b in lease.allocated[: lease.low_count]
                ]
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
        count = lease.chunks[lease.chunk_index]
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
        lease.chunk_index += 1
        self.stats["repair_layer_tokens"] += count * lease.end_layer
        self.stats["skipped_upper_layer_tokens"] += count * (
            len(self.groups) - lease.end_layer
        )
        self.stats["repair_subbatches"] += 1
        if lease.computed < lease.num_tokens:
            return
        digests = result.layerwise_recovery_digests or []
        holes = len(lease.expected)
        checks = output.layerwise_recovery_checks or ()
        if self.metadata_only:
            valid = not checks and not digests
        else:
            valid = len(digests) == len(checks) and digests[:holes] == list(
                lease.expected.values()
            )
        if not valid:
            self.stats["digest_fallbacks"] += 1
            self.emit(
                "repair_reject",
                request=lease.request.request_id,
                reason="page_digest",
                checked_pages=len(lease.expected),
            )
            self._release(published=False)
            return
        self.stats["overlap_checked"] += len(lease.overlaps)
        for index, ref in lease.overlaps.items():
            original = digests[ref] if isinstance(ref, int) else ref
            if original is None or original != digests[index]:
                self.stats["overlap_fallbacks"] += 1
                self.emit(
                    "repair_reject",
                    request=lease.request.request_id,
                    reason="overlap",
                    checked_pages=holes + len(lease.overlaps),
                )
                self._release(published=False)
                return
        if self.metadata_only:
            self.stats["metadata_holes"] += len(lease.expected)
        else:
            self.stats["verified_pages"] += len(lease.expected)
        started = time.perf_counter_ns()
        try:
            self._publish(lease)
        except Exception:
            self.stats["publication_fallbacks"] += 1
            self._release(published=False)
            logger.exception("Recovery publication rolled back")
        else:
            self.stats["repairs_published"] += 1
            self.emit(
                "repair_publish",
                request=lease.request.request_id,
                boundary=lease.num_tokens,
                end_layer=lease.end_layer,
            )
            self._release(published=True)
        finally:
            self.stats["publish_ns"] += time.perf_counter_ns() - started

    def _publish(self, lease: RepairLease) -> None:
        cols = len(lease.hashes)
        if lease.receiving or tuple(lease.request.block_hashes[:cols]) != lease.hashes:
            raise RuntimeError("Recovery hashes changed before publication")
        masks = []
        for gid, row in enumerate(lease.destinations):
            mask = [False] * cols
            for col in (cols - 1,) if gid in self.linear else range(cols):
                block = row[col]
                key = make_block_hash_with_group_id(
                    lease.request.block_hashes[col], gid
                )
                if block.is_null or not block.ref_cnt:
                    raise RuntimeError("Recovery page no longer pinned")
                if self.depths[gid] < lease.end_layer:
                    old = self.lookup.get_cached_block(lease.hashes[col], [gid])
                    evidence = lease.expected.get((gid, col))
                    if evidence is None:
                        # The original may live only on CPU or SSD. Never
                        # shadow it with a private intermediate calculation.
                        if (
                            not old
                            or old[0].block_hash_num_tokens
                            != (col + 1) * self.block_size
                        ):
                            raise RuntimeError("Original recovery source disappeared")
                        continue
                    if old or self.layers.cache.lost.get(OffloadKey(key)) != evidence:
                        raise RuntimeError("Recovery target changed before publication")
                if block.block_hash is not None:
                    if (
                        block.block_hash != key
                        or block.block_hash_num_tokens != (col + 1) * self.block_size
                    ):
                        raise RuntimeError("Retained prefix changed before publication")
                else:
                    # Promote a loaded high page or publish a verified hole.
                    mask[col] = (
                        self.pool.cached_block_hash_to_block.get_one_block(key) is None
                    )
            masks.append(mask)
        for gid, mask in enumerate(masks):
            if any(mask):
                self.pool.cache_full_blocks(
                    lease.request,
                    lease.destinations[gid],
                    0,
                    cols,
                    self.block_size,
                    gid,
                    block_mask=mask,
                )
        for gid, mask in enumerate(masks):
            for col, inserted in enumerate(mask):
                if inserted:
                    key = lease.destinations[gid][col].block_hash
                    assert key is not None
                    self.layers.cache.lost.pop(OffloadKey(key), None)

    def _release(self, *, published: bool) -> None:
        lease = self.active
        assert lease is not None and not lease.in_flight and not lease.receiving
        if not published:
            self.pool.evict_blocks({b.block_id for b in lease.allocated})
        # Use the same fresh joint lookup and admission as every other
        # request. A refused admission cannot deadlock on its own pins.
        self.pool.free_blocks(lease.allocated)
        self.pool.free_blocks(lease.retained)
        self.active = None

    def forget(self, request_id: str) -> None:
        if self.pending_io and self.pending_io[0] == request_id:
            self.pending_io = None
        if self.window is not None and self.window[0].request_id == request_id:
            self.window = None
        self.completed.pop(request_id, None)
        if self.paused is not None and self.paused.owner.request_id == request_id:
            self.release_pause("finished")
        self.attempted.discard(request_id)
        lease = self.active
        if lease is not None and lease.request.request_id == request_id:
            lease.cancelled = True
            if not lease.in_flight and not lease.receiving:
                self.stats["cancelled"] += 1
                self._release(published=False)
