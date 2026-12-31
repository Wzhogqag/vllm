# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
TieringOffloadingManager: Multi-tier KV cache offloading orchestrator.

This manager coordinates between a CPU primary tier (with direct GPU access)
and zero or more secondary tiers (Storage, Network, etc.) to provide
hierarchical KV cache offloading.

Key Design Principles:
1. Cascade to all tiers by default. Single-layer caches defer the cascade
   until slot pressure to avoid changing the GPU release order.
2. Primary tier is the gateway — Secondary tiers cannot access GPU memory
   directly; all data flows through the CPU primary tier
3. Staged promotion — Chunks in secondary tiers must be promoted to the
   primary tier before GPU can access them
4. Transparent retry mechanism — Return None from lookup() to signal
   "data is being promoted, try later"
5. ref_cnt as eviction protection — primary.prepare_read() increments ref_cnt,
   protecting chunks from eviction until complete_read() is called
"""

import hashlib
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ParentManager,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.metrics import TieringMetricsTracker

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import AllocationTrace

logger = init_logger(__name__)


@dataclass
class PendingPromotion:
    """Accumulator for chunks awaiting submit_load() for one (tier, request)."""

    req_context: ReqContext
    keys: list[OffloadKey] = field(default_factory=list)
    chunk_ids: list[int] = field(default_factory=list)


@dataclass(slots=True)
class RequestState:
    req_context: ReqContext
    pending_primary_stores: int = 0
    is_finished: bool = False
    request_level_tiers: set[int] | None = None
    pending_cascade_keys: list[OffloadKey] = field(default_factory=list)


class JobMetadata(NamedTuple):
    transfer_job: TransferJob
    tier_idx: int


class CPUPrimaryTierOffloadingManager(CPUOffloadingManager):
    """CPUOffloadingManager with a primary/secondary transfer interface.

    The inherited prepare_store/complete_store/prepare_load/complete_load are the
    GPU-facing OffloadingManager interface. These aliases expose the same operations
    from the secondary tier perspective, where read/write refers to secondary
    accessing primary. This avoids confusion when reading TieringOffloadingManager
    code (e.g. calling prepare_load inside a cascade/store path would be misleading).
    """

    def __init__(
        self,
        num_chunks: int,
        mmap_region: SharedOffloadRegion,
        cache_policy: str = "lru",
        cache_policy_module_path: str | None = None,
        enable_events: bool = False,
    ):
        super().__init__(
            num_chunks=num_chunks,
            cache_policy=cache_policy,
            cache_policy_module_path=cache_policy_module_path,
            enable_events=enable_events,
        )
        self._mmap_region = mmap_region
        # read/write is for CPU<->secondary transfers,
        # load/store is for CPU<->GPU transfers.
        # These aliases avoid calling prepare_load inside a store path.
        self.prepare_read = self.prepare_load
        self.complete_read = self.complete_load
        self.prepare_write = self.prepare_store
        self.complete_write = self.complete_store

        self._kv_memoryview = mmap_region.create_kv_memoryview()

    def get_kv_memoryview(self) -> memoryview:
        """Return the memoryview over the primary tier's KV cache buffer.

        The view has shape (num_chunks, row_stride_bytes) and is backed by the
        SharedOffloadRegion mmap.  Secondary tiers address chunk *c* as
        ``view[c]``.
        """
        return self._kv_memoryview

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self._kv_memoryview.release()
        self._mmap_region.cleanup()


class _SecondaryTierFacingParent(ParentManager):
    """Wrapper that implements ParentManager by delegating to the
    TieringOffloadingManager with exclude_tier_idx set to the origin tier."""

    __slots__ = ("_m", "_origin_idx")

    def __init__(
        self,
        manager: "TieringOffloadingManager",
        tier_idx: int,
    ):
        self._m = manager
        self._origin_idx = tier_idx

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return self._m.on_new_request(req_context, exclude_tier_idx=self._origin_idx)

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return self._m.lookup(key, req_context, exclude_tier_idx=self._origin_idx)

    def create_store_job(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> TransferJob:
        return self._m.create_store_job(keys, req_context, self._origin_idx)

    def on_request_finished(self, req_context: ReqContext) -> None:
        return self._m.on_request_finished(
            req_context, exclude_tier_idx=self._origin_idx
        )


class TieringOffloadingManager(OffloadingManager):
    """
    Orchestrates multi-tier KV cache offloading.

    This manager coordinates between a CPU primary tier (with direct GPU access)
    and zero or more secondary tiers (Storage, Network, etc.) to provide
    hierarchical KV cache offloading.

    Key internal state:
      - Minimal state tracking; relies on secondary tiers to report completion
        via get_finished_jobs()
      - Secondary tiers return JobResult objects containing all necessary
        information
      - job_id_counter: monotonically increasing counter for job IDs
    """

    def __init__(
        self,
        primary_tier: CPUPrimaryTierOffloadingManager,
        secondary_tiers: list[SecondaryTierManager] | None = None,
    ):
        """
        Initialize the TieringOffloadingManager.

        Args:
            primary_tier: The primary tier manager (CPU-based).
            secondary_tiers: List of secondary tier managers (e.g., Storage,
                            Network). Can be None or empty list.
        """
        self.primary_tier: CPUPrimaryTierOffloadingManager = primary_tier
        self.secondary_tiers = secondary_tiers or []
        self.layers: LayerTierCache | None = None

        self._job_id_counter: int = 0
        # Job tracking: maps job_id to metadata for all in-flight transfers.
        # TransferJob.is_promotion distinguishes direction:
        #   True:  secondary → primary (promotion)
        #   False: primary → secondary (cascade)
        self._jobs: dict[JobId, JobMetadata] = {}
        primary_view = self.primary_tier.get_kv_memoryview()
        assert primary_view.strides is not None
        self._metrics = TieringMetricsTracker(
            tier_types=[tier.tier_type for tier in self.secondary_tiers],
            num_primary_chunks=self.primary_tier._num_chunks,
            primary_chunk_size=primary_view.strides[0],
        )

        # Pending promotion requests accumulated during lookup() calls; flushed
        # as one batched submit_load() per (tier, request) in on_schedule_end().
        # Outer key: tier index. Inner key: req_context.req_id — the same ReqContext
        # object is reused for all chunk lookups of a given request per engine step.
        self._pending_load_submissions: dict[int, dict[str, PendingPromotion]] = {}

        # Gate for once-per-step execution of _maybe_process_finished_jobs().
        # Reset at the end of each step in on_schedule_end().
        self._processed_jobs_this_step: bool = False

        # Per-request state for prepared GPU->primary stores and finalization.
        # Secondary tiers are finalized only after pending primary stores reach
        # complete_store(), since complete_store() can still submit cascades.
        self._req_state: dict[str, RequestState] = {}

        # Cached ParentManager wrappers for each secondary tier.
        self._tier_parents: dict[SecondaryTierManager, _SecondaryTierFacingParent] = {
            tier: _SecondaryTierFacingParent(self, tier_idx)
            for tier_idx, tier in enumerate(self.secondary_tiers)
        }

    @property
    def _transfer_jobs(self) -> dict[JobId, JobMetadata]:
        return self._jobs

    def _next_job_id(self) -> JobId:
        """Generate a unique job ID for async transfer tracking."""
        job_id = self._job_id_counter
        self._job_id_counter += 1
        return job_id

    def _register_job(self, transfer_job: TransferJob, tier_idx: int) -> None:
        job_metadata = JobMetadata(transfer_job, tier_idx)
        self._jobs[transfer_job.job_id] = job_metadata
        self._metrics.on_job_registered(job_metadata)

    def _pop_job(self, job_id: JobId) -> JobMetadata | None:
        return self._jobs.pop(job_id, None)

    def _maybe_process_finished_jobs(self):
        """
        Poll secondary tiers for completed jobs (at most once per step).

        Guarded by _processed_jobs_this_step: the first call in an engine step
        does the actual polling; subsequent calls are no-ops. The flag is reset
        in on_schedule_end() at the end of each step.
        """
        if self._processed_jobs_this_step:
            return
        self._processed_jobs_this_step = True
        self._process_finished_jobs()

    def _complete_promotion(
        self, job_metadata: JobMetadata, completed_job: JobResult
    ) -> None:
        transfer_job = job_metadata.transfer_job
        successful_keys = completed_job.successful_keys
        failed_keys: Collection[OffloadKey]
        if completed_job.success:
            successful_keys = transfer_job.keys
            failed_keys = ()
        elif successful_keys:
            failed_keys_set = set(transfer_job.keys)
            assert failed_keys_set.issuperset(successful_keys), (
                f"Finished promotion job_id {completed_job.job_id} "
                "reported unknown successful keys"
            )
            failed_keys_set.difference_update(successful_keys)
            failed_keys = failed_keys_set
        else:
            successful_keys = ()
            failed_keys = transfer_job.keys

        if successful_keys:
            self.primary_tier.complete_write(
                successful_keys,
                transfer_job.req_context,
                True,
            )
        if failed_keys:
            self.primary_tier.complete_write(
                failed_keys,
                transfer_job.req_context,
                False,
            )

    def _process_finished_jobs(self):
        """
        Unconditionally poll all secondary tiers for completed jobs.

        This method:
        1. Calls get_finished_jobs() on each secondary tier
        2. For completed stores (primary→secondary): calls primary.complete_read()
           to decrement ref_cnt
        3. For completed loads (secondary→primary): calls primary.complete_write()
           to make chunks available
        """
        for i, tier in enumerate(self.secondary_tiers):
            for completed_job in tier.get_finished_jobs():
                job_id = completed_job.job_id
                job_metadata = self._pop_job(job_id)
                assert job_metadata is not None, (
                    f"Finished job_id {job_id} from tier #{i}"
                    f" ({tier.tier_type}) not in _jobs"
                )
                assert job_metadata.tier_idx == i, (
                    f"Finished job_id {job_id} reported by tier #{i}"
                    f" but belongs to tier #{job_metadata.tier_idx}"
                )
                transfer_job = job_metadata.transfer_job
                self._metrics.on_job_finished(job_metadata, completed_job)

                if transfer_job.is_promotion:
                    # secondary→primary transfer (promotion) completed.
                    # Make chunks available in primary tier.
                    self._complete_promotion(job_metadata, completed_job)
                else:
                    # primary→secondary transfer completed.
                    # Decrement ref_cnt on primary chunks.
                    self.primary_tier.complete_read(
                        transfer_job.keys, transfer_job.req_context
                    )
                if self.layers is not None:
                    self.layers.complete_io(transfer_job, completed_job)

    @override
    def lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> LookupResult:
        """
        Check whether a single chunk is offloaded and ready.

        Algorithm:
            1. Process any completed async jobs first.
            2. Query primary tier — short-circuit on hit or in-flight.
            3. On primary miss, query secondary tiers — stop on first
               hit and initiate promotion.

        Args:
            key: Chunk hash to look up.
            req_context: Per-request context.

        Returns:
            HIT       — chunk is ready in the primary tier.
            HIT_PENDING — chunk found but not yet readable (write
                        in-flight on the primary tier).
            RETRY     — promotion started or a secondary tier is busy.
            MISS      — chunk not found in any tier, or primary is full
                        and cannot accept a promotion.
        """
        # Poll first so a promotion that finished since the last call is
        # already reflected as HIT (not stale HIT_PENDING/MISS) below, and
        # so chunks freed by cascade or promotion completions are evictable
        # in time for a promotion this lookup may initiate.
        self._maybe_process_finished_jobs()

        start_time = time.monotonic()
        primary_hit = self.primary_tier.lookup(key, req_context)
        lookup_duration = time.monotonic() - start_time
        self._metrics.on_lookup(
            req_context,
            key,
            self._metrics.primary_tier_label,
            primary_hit,
            lookup_duration,
        )
        if primary_hit is LookupResult.HIT:
            return LookupResult.HIT
        if primary_hit is LookupResult.HIT_PENDING:
            return LookupResult.HIT_PENDING

        any_retry = False
        for i, tier in enumerate(self.secondary_tiers):
            if i == exclude_tier_idx:
                continue
            if not req_context.load_tier_filter.allows(tier.medium, tier.locality):
                continue
            labelvalues = self._metrics.tier_label(i)
            start_time = time.monotonic()
            result = tier.lookup(key, req_context)
            lookup_duration = time.monotonic() - start_time
            if result is LookupResult.HIT:
                self._metrics.on_lookup(
                    req_context,
                    key,
                    labelvalues,
                    result,
                    lookup_duration,
                )
                promoted = self._initiate_promotion(i, key, req_context)
                return LookupResult.MISS if not promoted else LookupResult.HIT_PENDING
            if result is LookupResult.RETRY:
                any_retry = True
            self._metrics.on_lookup(
                req_context,
                key,
                labelvalues,
                result,
                lookup_duration,
            )

        if any_retry:
            return LookupResult.RETRY
        return LookupResult.MISS

    def _initiate_promotion(
        self,
        tier_idx: int,
        key: OffloadKey,
        req_context: ReqContext,
    ) -> bool:
        """
        Queue a chunk for promotion from a secondary tier to the primary tier.

        Allocates space in the primary tier immediately (sets ref_cnt=-1 so
        subsequent lookups within the same step see the slot as in-flight),
        then defers the actual submit_load() call to _flush_pending_promotions()
        so all chunks queued during one engine step are submitted as a single
        batched job.

        Args:
            tier_idx: The secondary tier index to promote from
            key: Chunk to promote
            req_context: Per-request context forwarded to primary.prepare_write().

        Returns:
            True if promotion was initiated, False if primary tier is full.
        """
        # Allocate space in primary tier for promoted chunk.
        # Must happen immediately so primary.lookup() returns None (in-flight)
        # for this key on any subsequent lookup() call within the same step,
        # preventing duplicate promotion attempts.
        primary_write_result = self.primary_tier.prepare_write([key], req_context)

        if primary_write_result is None:
            # Primary tier is full; caller should treat the chunk as unavailable
            # rather than retrying indefinitely.
            self._metrics.on_promotion_allocation_failure()
            return False

        store_spec = primary_write_result.store_spec
        assert isinstance(store_spec, CPULoadStoreSpec)
        # Defer submit_load to on_schedule_end(). Group by (tier, request) so
        # each request's chunks are submitted as one batched job per tier.
        tier_pending = self._pending_load_submissions.setdefault(tier_idx, {})
        ctx_id = req_context.req_id
        if ctx_id not in tier_pending:
            tier_pending[ctx_id] = PendingPromotion(
                keys=[], chunk_ids=[], req_context=req_context
            )
        entry = tier_pending[ctx_id]
        entry.keys.extend(primary_write_result.keys_to_store)
        entry.chunk_ids.extend(store_spec.chunk_ids)
        return True

    def _flush_pending_promotions(self) -> None:
        """Submit one batched submit_load() per (tier, request).

        Called from on_schedule_end() at the end of each scheduler step,
        flushing all promotion requests deferred during lookup().
        """
        if not self._pending_load_submissions:
            return

        for tier_idx, pending_by_ctx in self._pending_load_submissions.items():
            tier = self.secondary_tiers[tier_idx]
            for entry in pending_by_ctx.values():
                job_id = self._next_job_id()
                job_metadata = TransferJob(
                    job_id=job_id,
                    keys=entry.keys,
                    chunk_ids=np.array(entry.chunk_ids, dtype=np.int32),
                    is_promotion=True,
                    req_context=entry.req_context,
                )
                self._register_job(job_metadata, tier_idx)
                tier.submit_load(job_metadata)
                if (
                    self.layers is not None
                    and (trace := self.layers.allocation_trace) is not None
                ):
                    for key in entry.keys:
                        trace.emit(
                            "ssd_read",
                            job=job_id,
                            key=key.hex(),
                            owner=entry.req_context.req_id,
                        )

        self._pending_load_submissions.clear()

    @override
    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """
        Prepare chunks to be loaded from primary tier to GPU.

        Callers only pass keys already confirmed HIT by lookup() earlier this
        step.

        This increments ref_cnt on the chunks in the primary tier, protecting
        them from eviction during the transfer.

        Args:
            keys: Chunks to prepare for loading.
            req_context: Per-request context.

        Returns:
            LoadStoreSpec for reading from primary tier.
        """
        return self.primary_tier.prepare_load(keys, req_context)

    @override
    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """
        Mark chunks as recently used in all tiers.

        Args:
            keys: Chunks to mark as recently used.
            req_context: Per-request context.
        """
        self.primary_tier.touch(keys, req_context)
        for tier in self.secondary_tiers:
            tier.touch(keys, req_context)

    @override
    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """
        Mark chunks as done loading from primary tier to GPU.

        This decrements ref_cnt on the chunks in the primary tier, allowing
        them to be evicted again.

        Args:
            keys: Chunks that finished loading.
            req_context: Per-request context.
        """
        self.primary_tier.complete_load(keys, req_context)

    @override
    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        """
        Prepare chunks to be stored from GPU to primary tier.

        CRITICAL: This method calls _maybe_process_finished_jobs() FIRST to ensure
        that any completed async transfers have their ref_cnt decremented
        before the primary tier makes eviction decisions.

        For request-level tiers, chunks already present in the primary tier
        are immediately cascaded via submit_store().

        Args:
            keys: Chunks to prepare for storing.
            req_context: Per-request context.

        Returns:
            PrepareStoreOutput describing where to store chunks and what was
            evicted, or None if store cannot proceed.
        """
        # Step 1: Poll for completed async jobs FIRST
        # _process_finished_jobs() handles two kinds of completions here:
        #  - Cascade completions (store to a secondary tier, either a local
        #    cascade or a store job created for a remote requester via
        #    create_store_job()): decrements ref_cnt on the primary chunks
        #    that were read, making them evictable again once ref_cnt hits 0.
        #  - Promotion completions (secondary->primary loads): sets a
        #    not-yet-ready chunk's ref_cnt from -1 to 0 via complete_write(),
        #    making it evictable for the first time.
        # Both must be accounted for before the eviction decision below.
        self._maybe_process_finished_jobs()

        # Step 2: Store to primary tier (new chunks only).
        # Cascading of these newly-stored chunks to ALL secondary tiers
        # happens later in complete_store(), after the GPU→Primary transfer
        # completes.
        primary_result = self.primary_tier.prepare_store(keys, req_context)

        if primary_result is None:
            return None

        if primary_result.keys_to_store:
            state = self._req_state[req_context.req_id]
            state.pending_primary_stores += 1

        # Step 3: For request-level tiers, cascade chunks already in primary
        request_level_tiers = self._req_state[req_context.req_id].request_level_tiers
        if request_level_tiers:
            keys_to_store_set = set(primary_result.keys_to_store)
            keys_already_in_primary = tuple(
                k for k in keys if k not in keys_to_store_set
            )
            if keys_already_in_primary:
                self._cascade_existing_chunks_to_request_level_tiers(
                    keys_already_in_primary, req_context, request_level_tiers
                )

        return primary_result

    def _cascade_existing_chunks_to_request_level_tiers(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        request_level_tiers: set[int],
    ) -> None:
        """
        For tiers that requested request-level policy, submit_store() for
        chunks that are already present in the primary tier.

        A key whose primary write is still in flight (HIT_PENDING) cannot be
        dropped: prepare_store already excluded it as present, and the
        scheduler advances past its chunk, so no path offers it again. Park it
        instead. MISS keys are dropped, since nothing is there to read.

        The primary tier resolves every key it holds, so RETRY cannot reach
        here. Parking on it would have no guarantee of ever draining, which is
        what makes parking HIT_PENDING safe, so it is rejected rather than
        guessed at.
        """
        state = self._req_state[req_context.req_id]
        ready_keys = []
        for key in keys:
            result = self.primary_tier.lookup(key, req_context)
            if result is LookupResult.HIT:
                ready_keys.append(key)
            elif result is LookupResult.HIT_PENDING:
                state.pending_cascade_keys.append(key)
            else:
                assert result is LookupResult.MISS, (
                    f"primary tier returned {result} for a cascade key"
                )
        if not ready_keys:
            return

        for tier_idx in request_level_tiers:
            job_metadata = self.create_store_job(ready_keys, req_context, tier_idx)
            tier = self.secondary_tiers[tier_idx]
            tier.submit_store(job_metadata)

    def _flush_pending_cascades(self) -> None:
        """Retry request-level cascades parked on an in-flight primary write.

        A parked key always resolves, to HIT or to MISS, so the set drains and
        a request cannot be held from finalization forever.
        """
        for req_id, state in list(self._req_state.items()):
            if not state.pending_cascade_keys:
                continue
            assert state.request_level_tiers
            keys, state.pending_cascade_keys = state.pending_cascade_keys, []
            self._cascade_existing_chunks_to_request_level_tiers(
                keys, state.req_context, state.request_level_tiers
            )
            self._maybe_finalize_request(req_id)

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        """
        Mark chunks as done storing from GPU to primary tier.

        This is where secondary tier cascading happens — after chunks are
        confirmed to be in the primary tier, they are cascaded to ALL
        secondary tiers.

        For each secondary tier:
        1. Call primary.prepare_read() to get LoadStoreSpec AND increment
           ref_cnt (protecting chunks during async transfer)
        2. Call tier.submit_store() to start async transfer: primary→secondary
        3. Track the job in _store_jobs dictionary

        Args:
            keys: Chunks that finished storing.
            success: Whether the GPU→primary transfer succeeded.
            req_context: Per-request context forwarded to primary.prepare_read().
        """
        # Step 1: Complete store in primary tier (makes chunks loadable)
        self.primary_tier.complete_store(keys, req_context, success)

        if self.layers is not None:
            self.layers.complete_backup(keys, success)
        elif success:
            # Step 2: Cascade to ALL secondary tiers
            # For each secondary tier, call primary.prepare_read() to get the
            # LoadStoreSpec AND to increment ref_cnt (protecting chunks from
            # eviction during the async transfer). One prepare_read() call per
            # secondary tier.
            for tier_idx, tier in enumerate(self.secondary_tiers):
                job_metadata = self.create_store_job(keys, req_context, tier_idx)
                tier.submit_store(job_metadata)

        # Note: The async transfers are now in flight. Their completion is
        # tracked via get_finished_jobs() / _maybe_process_finished_jobs().
        req_id = req_context.req_id
        state = self._req_state[req_id]
        assert state.pending_primary_stores > 0
        state.pending_primary_stores -= 1
        self._maybe_finalize_request(req_id)

    def create_store_job(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        tier_idx: int = 0,
    ) -> TransferJob:
        """Pin chunks in the primary tier and create a tracked store job.

        Calls prepare_read() to increment ref_cnt (protecting chunks
        from eviction during the async transfer), allocates a job ID,
        and registers the job in _jobs.

        The caller is responsible for the actual data transfer and
        reporting completion via get_finished_jobs().
        """
        primary_chunks_spec = self.primary_tier.prepare_read(keys, req_context)
        assert isinstance(primary_chunks_spec, CPULoadStoreSpec)
        job_id = self._next_job_id()
        job_metadata = TransferJob(
            job_id=job_id,
            keys=keys,
            chunk_ids=primary_chunks_spec.chunk_ids,
            is_promotion=False,
            req_context=req_context,
        )
        self._register_job(job_metadata, tier_idx)
        return job_metadata

    @override
    def on_new_request(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> RequestOffloadingContext:
        """
        Query each secondary tier for its offload policy preference.

        Returns REQUEST_LEVEL if ANY secondary tier wants request-level.
        Only stores REQUEST_LEVEL tier decisions for use in prepare_store.
        """
        state = RequestState(req_context=req_context)
        self._metrics.on_new_request(req_context)
        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier_ctx = tier.on_new_request(req_context)
            if tier_ctx.policy == OffloadPolicy.REQUEST_LEVEL:
                if state.request_level_tiers is None:
                    state.request_level_tiers = set()
                state.request_level_tiers.add(tier_idx)
        self._req_state[req_context.req_id] = state

        policy = (
            OffloadPolicy.REQUEST_LEVEL
            if state.request_level_tiers
            else OffloadPolicy.CHUNK_LEVEL
        )
        return RequestOffloadingContext(policy=policy)

    @override
    def on_request_finished(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> None:
        self.primary_tier.on_request_finished(req_context)
        state = self._req_state[req_context.req_id]
        state.is_finished = True
        self._maybe_finalize_request(req_context.req_id, exclude_tier_idx)

    def _maybe_finalize_request(
        self,
        req_id: str,
        exclude_tier_idx: int | None = None,
    ) -> None:
        """Finalize secondary tiers once no more store cascades can be submitted.

        Finalization means forwarding on_request_finished() to secondary tiers.
        It is delayed until pending GPU->primary stores finish, since their
        complete_store() callbacks may still submit primary->secondary stores.
        """
        state = self._req_state[req_id]
        if not state.is_finished:
            return
        if state.pending_primary_stores != 0:
            return
        if state.pending_cascade_keys:
            return

        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier.on_request_finished(state.req_context)
        self._metrics.on_request_finished(state.req_context)
        del self._req_state[req_id]

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        """End-of-schedule hook: process finished jobs, flush deferred
        promotions, and reset the per-step gate.

        Called once per scheduler step from
        OffloadingConnectorScheduler.build_connector_meta().
        """
        # Catch-all poll: guarantees jobs are processed even on steps where
        # lookup()/prepare_store() were never called (e.g. no requests
        # scheduled but a tier still has_pending_work()).
        self._maybe_process_finished_jobs()

        for tier in self.secondary_tiers:
            tier.serve_external_requests(self._tier_parents[tier])

        # Reset the per-step gate AFTER serve_external_requests so that
        # lookup() calls within it skip redundant _process_finished_jobs().
        self._processed_jobs_this_step = False

        self._flush_pending_promotions()
        self._flush_pending_cascades()
        for tier in self.secondary_tiers:
            tier.on_schedule_end(context)

        for req_id in context.new_req_ids:
            state = self._req_state.get(req_id)
            if state is None:
                continue
            self._metrics.on_request_allocated(state.req_context)

    @override
    def has_pending_work(self) -> bool:
        # In-flight primary<->secondary transfers (pending promotions are
        # translated to transfer jobs in on_schedule_end), plus any work the
        # secondary tiers themselves still have outstanding.
        return (
            bool(self._jobs)
            or any(state.pending_cascade_keys for state in self._req_state.values())
            or any(tier.has_pending_work() for tier in self.secondary_tiers)
        )

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        """Yield events owned by the primary and secondary tiers.

        Yields:
            New OffloadingEvents collected by each tier since the last call.
        """
        yield from self.primary_tier.take_events()
        for tier in self.secondary_tiers:
            yield from tier.take_events()

    @override
    def reset_cache(self) -> None:
        """Reset transfer bookkeeping and primary-tier cache.

        Called during sleep, weight update, or resume. Each secondary tier
        drains its in-flight transfers via drain_jobs() so no tier I/O is
        touching primary memory before the primary tier is reset. A stuck
        tier will block here visibly — preferable to silent corruption
        from reusing primary slots while a transfer is mid-copy.

        Secondary tiers are intentionally not reset: persistent stores
        (FS, network) keep their data across resets. Active request state is
        retained so those requests can continue after the reset; finished
        requests are finalized and removed.
        """
        for tier in self.secondary_tiers:
            tier.drain_jobs()
        # All tier I/O has stopped; consume their completion notifications
        # so manager bookkeeping is consistent before the primary reset.
        self._process_finished_jobs()
        assert not self._jobs

        # Deferred promotion submissions reserve primary slots that the
        # reset below invalidates; their submit_load() has not yet been
        # called so no tier I/O is touching that memory.
        self._pending_load_submissions.clear()
        self._metrics.assert_idle()

        finished_req_ids = []
        for req_id, state in self._req_state.items():
            state.pending_primary_stores = 0
            state.pending_cascade_keys.clear()
            if not state.is_finished:
                continue
            for tier in self.secondary_tiers:
                tier.on_request_finished(state.req_context)
            self._metrics.on_request_finished(state.req_context)
            finished_req_ids.append(req_id)

        self.primary_tier.reset_cache()
        if self.layers is not None:
            self.layers.reset()

        for req_id in finished_req_ids:
            del self._req_state[req_id]
        self._processed_jobs_this_step = False

    @override
    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = self.primary_tier.get_stats()

        if stats is not None and stats.is_empty():
            stats = None

        metrics_stats = self._metrics.take_stats()
        if metrics_stats is not None:
            if stats is None:
                stats = metrics_stats
            else:
                stats.aggregate(metrics_stats)

        for tier in self.secondary_tiers:
            tier_stats = tier.get_stats()
            if tier_stats is None or tier_stats.is_empty():
                continue
            if stats is None:
                stats = tier_stats
            else:
                stats.aggregate(tier_stats)

        return stats

    @override
    def shutdown(self) -> None:
        """Shut down secondary tiers before releasing primary resources.

        Every secondary tier is given a shutdown attempt. If any shutdown
        fails, preserve the primary mmap because a failed tier may still use it.
        """
        shutdown_error: Exception | None = None
        if self.layers is not None:
            for tier in self.secondary_tiers:
                tier.drain_jobs()
            self._process_finished_jobs()
        for tier_idx, tier in enumerate(self.secondary_tiers):
            try:
                tier.shutdown()
            except Exception as exc:
                shutdown_error = exc
                logger.exception(
                    "Failed to shut down secondary tier #%d "
                    "(tier_type=%s, impl_class=%s)",
                    tier_idx,
                    tier.tier_type,
                    type(tier).__name__,
                )

        if shutdown_error is not None:
            raise shutdown_error

        self.primary_tier.shutdown()


class LayerTierCache:
    """Bounded, single-writer index over the native CPU and filesystem tiers.

    The scheduler is the sole owner of this index. Only acknowledged files
    participate in lookup. Reads reserve a real CPU slot before submission.
    Writers reserve their whole file (including the temporary rename path)
    until completion. A file never overwrites another resident copy.
    """

    def __init__(self, owner: TieringOffloadingManager, max_bytes: int):
        from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager

        self.owner = owner
        self.cpu = owner.primary_tier
        policy = self.cpu._policy
        (fs,) = owner.secondary_tiers
        if not isinstance(policy, LRUCachePolicy) or not isinstance(
            fs, FileSystemTierManager
        ):
            raise ValueError("Layer tiering needs an LRU primary and one fs tier")
        self.policy = policy
        self.fs = fs
        self.capacity = max_bytes // fs._block_size
        if self.capacity < 1 or self.cpu._num_chunks < 1:
            raise ValueError("Each tier must hold at least one full page")
        mapper = fs.file_mapper
        # A new namespace prevents adopting stale files or deleting another
        # engine's cache. The caller owns the per-run root and its cleanup.
        Path(f"{mapper.base_path}_r{mapper.rank}").mkdir(mode=0o700)
        self.ends: dict[OffloadKey, int] = {}
        self.files: OrderedDict[OffloadKey, bytes | None] = OrderedDict()
        self.writing: set[OffloadKey] = set()
        self.reading: set[OffloadKey] = set()
        self.failed_writes: Counter[OffloadKey] = Counter()
        self.counts: Counter[str] = Counter()
        # Only the singleton recovery mode orders last copies by model depth.
        self.depths: tuple[int, ...] | None = None
        self.page_bytes: tuple[int, ...] | None = None
        self.verify_sources = False
        # Optional local performance mode. A unique loss generation permits
        # checking that the same hole still exists without hashing the payload.
        self.metadata_only = False
        self._loss_generation = 0
        self.rank_primary = False
        self.rank_eviction: (
            Callable[[list[OffloadKey], int], list[OffloadKey]] | None
        ) = None
        self.lost: OrderedDict[OffloadKey, bytes | int | None] = OrderedDict()
        self.io_version = 0
        self.allocation_trace: AllocationTrace | None = None
        self.eviction_callback: Callable[[list[OffloadKey], int, int], None] | None = (
            None
        )
        owner.layers = self

    @property
    def available(self) -> int:
        return self.capacity - len(self.files) - len(self.writing)

    def in_cpu(self, key: OffloadKey) -> bool:
        chunk = self.policy.get(key)
        return chunk is not None and chunk.is_ready

    def lookup_end(self, key: OffloadKey) -> int | None:
        if key in self.files or self.in_cpu(key):
            return self.ends.get(key)
        return None

    def discard_file(self, key: OffloadKey) -> None:
        if key in self.reading or key not in self.files:
            raise ValueError("Cannot discard an absent or in-flight file")
        Path(self.fs.file_mapper.get_file_name(key)).unlink(missing_ok=True)
        del self.files[key]
        if self.policy.get(key) is None:
            self.ends.pop(key, None)

    def discard_cpu(self, key: OffloadKey, *, reason: str = "explicit") -> None:
        if (trace := self.allocation_trace) is not None:
            trace.emit(
                "cpu_release",
                key=key.hex(),
                reason=reason,
                cpu_slot=int(self.policy.get(key).chunk_id),
            )
        self.cpu.release_idle(key)
        self.failed_writes.pop(key, None)
        if key not in self.files:
            self.ends.pop(key, None)

    def reset(self) -> None:
        assert not self.writing
        # Includes promotions reserved but never submitted before reset.
        self.reading.clear()
        for key in list(self.files):
            self.discard_file(key)
        self.ends.clear()
        self.lost.clear()
        self.io_version += 1
        self.failed_writes.clear()
        self.counts.clear()

    def complete_backup(self, keys: Collection[OffloadKey], success: bool) -> None:
        self.io_version += 1
        self.counts["d2h" if success else "d2h_failed"] += len(keys)
        if not success:
            for key in keys:
                self.ends.pop(key, None)

    def write(self, keys: list[OffloadKey], context: ReqContext) -> None:
        if (
            not keys
            or len(keys) > self.available
            or len(set(keys)) != len(keys)
            or not self.writing.isdisjoint(keys)
            or not self.files.keys().isdisjoint(keys)
        ):
            raise ValueError("Invalid or over-budget file reservation")
        if any(self.failed_writes[k] >= 2 for k in keys):
            raise OSError("Repeated SSD write failure, CPU retained")
        self.writing.update(keys)
        job = self.owner.create_store_job(keys, context)
        self.fs.submit_store(job)
        if (trace := self.allocation_trace) is not None:
            for k in keys:
                trace.emit("ssd_write", key=k.hex(), job=job.job_id)

    def complete_io(self, job: TransferJob, result: JobResult) -> None:
        self.io_version += 1
        if (trace := self.allocation_trace) is not None:
            for k in job.keys:
                trace.emit(
                    "ssd_receipt",
                    key=k.hex(),
                    job=job.job_id,
                    promotion=job.is_promotion,
                    success=result.success,
                    partial=k in (result.successful_keys or ()),
                )
        if job.is_promotion:
            self.reading.difference_update(job.keys)
            loaded = job.keys if result.success else result.successful_keys or ()
            for key in loaded:
                if self.verify_sources:
                    # complete_write has made this row idle, but no consumer
                    # has been allowed to look it up yet.
                    expected = self.files[key]
                    slot = int(self.policy.get(key).chunk_id)
                    if expected is None or self.page_digest(key, slot) != expected:
                        self.lost.pop(key, None)
                        self.discard_cpu(key, reason="version_mismatch")
                        self.discard_file(key)
                        self.counts["promotion_mismatch"] += 1
                        continue
                self.files.move_to_end(key)
            self.counts["ssd_read"] += len(loaded)
            if not result.success:
                # Native fs stops at the first bad row. Untouched suffix rows
                # are still valid files, with no allocated primary slot.
                bad = list(job.keys)[len(loaded)]
                self.lost.pop(bad, None)
                self.discard_file(bad)
                self.counts["read_failed"] += 1
            return
        self.writing.difference_update(job.keys)
        if result.success:
            # This synchronous completion still owns the original CPU rows.
            # Record the effective TP1 singleton bytes, excluding alignment
            # padding, before a subsequent allocation can recycle the slots.
            for key, slot in zip(job.keys, job.chunk_ids, strict=True):
                self.files[key] = (
                    None if self.metadata_only else self.page_digest(key, int(slot))
                )
                self.failed_writes.pop(key, None)
            self.counts["ssd_write"] += len(job.keys)
        else:
            # A failed batch may have published a prefix before the error.
            for key in job.keys:
                Path(self.fs.file_mapper.get_file_name(key)).unlink(missing_ok=True)
            self.failed_writes.update(job.keys)
            self.counts["write_failed"] += len(job.keys)

    def page_digest(self, key: OffloadKey, slot: int) -> bytes | None:
        if self.page_bytes is None:
            return None
        size = self.page_bytes[get_offload_group_idx(key)]
        rows = self.cpu.get_kv_memoryview()
        stride = rows.strides[0]
        if not (0 <= slot < len(rows) and 0 < size <= stride):
            return None
        offset = slot * stride
        return hashlib.sha256(rows.cast("B")[offset : offset + size]).digest()

    def record_loss(
        self,
        key: OffloadKey,
        *,
        gpu: bool = False,
        cpu: bool = False,
        digest: bytes | None = None,
    ) -> None:
        """Only an actual capacity loss can justify partial recomputation."""
        self.counts["last_copy"] += 1
        tier = "gpu" if gpu else "cpu" if cpu else "ssd"
        self.counts[f"{tier}_last_copy"] += 1
        if self.depths is not None:
            if self.metadata_only:
                # Keep the generation increasing across resets. A second
                # loss of the same logical key must invalidate an old lease.
                self._loss_generation += 1
                self.lost[key] = self._loss_generation
            else:
                self.lost[key] = digest
            self.lost.move_to_end(key)
            # A stale or forgotten hint can only cause a normal cache miss.
            if len(self.lost) > 4 * (self.capacity + self.cpu._num_chunks):
                self.lost.popitem(last=False)

    def make_room(
        self,
        count: int,
        context: ReqContext,
        protected: set[OffloadKey],
        survives: Callable[[OffloadKey], bool],
        *,
        max_evictions: int,
        retiring: Collection[OffloadKey] = (),
    ) -> int:
        """Reclaim duplicates first, then stage idle primary LRU victims.

        Only a pending GPU allocation that will reuse cached physical pages
        may remove a final copy. Promotions and speculative backups cannot.
        The caller retries from a fresh snapshot after any asynchronous I/O.
        """
        needed = count - self.cpu._get_num_free_chunks()
        if needed <= 0:
            return count
        idle = self.policy.evictable_chunks
        for key in list(idle):
            if key in protected:
                continue
            on_gpu = survives(key)
            if key in self.files or on_gpu:
                if key in self.files and not on_gpu and key not in retiring:
                    self.counts["cpu_to_ssd"] += 1
                else:
                    self.counts["cpu_duplicate"] += 1
                self.discard_cpu(key, reason="gpu_copy" if on_gpu else "ssd_copy")
                self.counts["cpu_released"] += 1
                needed -= 1
                if not needed:
                    return count
        free = self.cpu._get_num_free_chunks()
        if free or self.writing or self.reading or self.cpu._num_write_pending_chunks:
            return free
        candidates = [k for k in idle if k not in protected][:needed]
        if not candidates:
            return 0

        # Remove only redundant files while there are any such copies.
        for key in list(self.files):
            if self.available >= len(candidates):
                break
            if survives(key) or key in idle:
                self.discard_file(key)
                self.counts["ssd_duplicate"] += 1
        if (
            not self.available
            and max_evictions > 0
            and self.cpu._num_evictable_cache_chunks == self.cpu._num_chunks
        ):
            # Do not erase a disk-only target of this restore, or any file
            # which is still needed to back a GPU victim of this allocation.
            eligible = [
                k for k in self.files if k not in protected and k not in retiring
            ]
            if self.rank_primary:
                # Every remaining primary row is idle and lacks a duplicate.
                # Do not write a low-value row just to erase a useful file.
                assert self.rank_eviction is not None
                assert self.verify_sources or self.metadata_only
                eligible.extend(
                    k for k in idle if k not in protected and k not in retiring
                )
            limit = min(max_evictions, len(candidates))
            selected = eligible[:limit]
            changed = 0
            if self.rank_eviction is not None and len(eligible) > limit:
                chosen = self.rank_eviction(eligible, limit)
                if (
                    len(chosen) != limit
                    or len(set(chosen)) != limit
                    or not set(chosen).issubset(eligible)
                ):
                    raise ValueError("Invalid last-copy selection")
                changed = len(set(chosen).difference(selected))
                selected = chosen
            elif self.depths is not None and len(eligible) > limit:
                depths = self.depths
                # Stable sorting preserves the fs completion LRU within a layer.
                ordered = sorted(
                    eligible, key=lambda k: depths[get_offload_group_idx(k)]
                )
                chosen = ordered[:limit]
                changed = len(set(chosen).difference(selected))
                selected = chosen
            if selected and self.failed_writes:
                raise OSError("Previous SSD write failed, CPU retained")
            # Validate every primary source before removing any originals.
            primary: dict[OffloadKey, bytes | None] = {}
            for key in selected:
                if key not in self.files:
                    chunk = self.policy.chunks[key]
                    assert chunk.is_ready and chunk.ref_cnt == 0
                    if self.metadata_only:
                        if self.ends.get(key, 0) <= 0:
                            raise ValueError("Missing primary endpoint")
                        primary[key] = None
                        continue
                    digest = self.page_digest(key, int(chunk.chunk_id))
                    if digest is None:
                        raise ValueError("Missing digest for primary eviction")
                    primary[key] = digest
            for key in selected:
                digest = primary[key] if key in primary else self.files[key]
                if (trace := self.allocation_trace) is not None:
                    trace.emit(
                        "last_copy",
                        key=key.hex(),
                        digest=digest.hex() if digest is not None else None,
                    )
                if key in primary:
                    self.discard_cpu(key, reason="last_copy")
                    self.counts["cpu_released"] += 1
                else:
                    self.discard_file(key)
                self.record_loss(key, cpu=key in primary, digest=digest)
            if selected and self.eviction_callback is not None:
                self.eviction_callback(selected, len(eligible), changed)
            if primary:
                return len(primary)

        spill = candidates[: self.available]
        if spill:
            self.write(spill, context)
        return 0
