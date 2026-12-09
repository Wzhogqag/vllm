# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session checkpoint LRU before partial eviction of each last checkpoint.

This index is a policy hint, never the authority for prefix-cache validity.
Registration uses native all-group hits. Pool invalidations remove reverse edges;
shared or referenced bytes are never reclaimed when retiring another owner.
"""

import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.core.layerwise_recovery import DepthEvictionPolicy

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.layerwise_recovery import LayerwiseCacheRecovery


@dataclass
class Checkpoint:
    session: str
    boundary: int
    members: set[int]
    last_used_ns: int
    complete: bool = True


class CheckpointEvictionPolicy(DepthEvictionPolicy):
    """Track checkpoint ownership and select victims in the configured order."""

    def __init__(self, recovery: "LayerwiseCacheRecovery", *, depth_first: bool):
        super().__init__(recovery.pool, recovery.depths)
        self.recovery = recovery
        self.depth_first = depth_first
        self.records: OrderedDict[tuple[str, bytes], Checkpoint] = OrderedDict()
        self.sessions: dict[str, set[tuple[str, bytes]]] = defaultdict(set)
        self.by_block: dict[int, set[tuple[str, bytes]]] = defaultdict(set)
        self.counters: Counter[str] = Counter()
        self.fallback_by_depth: Counter[int] = Counter()
        self.selection_cpu_ns = 0

    def register(self, key, boundary: int, members: set[int]) -> None:
        now = time.monotonic_ns()
        old = self.records.get(key)
        if old is not None and old.complete:
            old.last_used_ns = now
            self.records.move_to_end(key)
            self.counters["checkpoint_touches"] += 1
            return
        if old is not None:
            self._drop(key)
        self.records[key] = Checkpoint(key[0], boundary, members, now)
        self.sessions[key[0]].add(key)
        for bid in members:
            self.by_block[bid].add(key)
        self.counters["checkpoints_registered"] += 1
        self.recovery.emit(
            "checkpoint_register",
            session=key[0],
            checkpoint=key[1].hex()[:16],
            boundary=boundary,
            pages=len(members),
            session_checkpoints=len(self.sessions[key[0]]),
        )

    def _drop(self, key):
        record = self.records.pop(key)
        self.sessions[record.session].discard(key)
        if not self.sessions[record.session]:
            del self.sessions[record.session]
        for bid in record.members:
            owners = self.by_block.get(bid)
            if owners is not None:
                owners.discard(key)
                if not owners:
                    del self.by_block[bid]
        return record

    def invalidated(self, bid: int) -> None:
        for key in tuple(self.by_block.pop(bid, ())):
            record = self.records[key]
            record.members.discard(bid)
            record.complete = False
            self.counters["checkpoint_page_invalidations"] += 1
            if not record.members:
                self._drop(key)
                self.counters["checkpoints_exhausted"] += 1

    def relocated(self, source: int, destination: int) -> None:
        """Native CoW moves hash ownership without invalidating a checkpoint."""
        keys = self.by_block.pop(source, set())
        for key in keys:
            record = self.records[key]
            record.members.remove(source)
            record.members.add(destination)
            self.by_block[destination].add(key)
        self.counters["checkpoint_members_relocated"] += len(keys)

    def reset(self) -> None:
        self.records.clear()
        self.sessions.clear()
        self.by_block.clear()
        self.counters["index_resets"] += 1

    def _retire(self, key) -> int:
        record = self.records[key]
        exclusive = [
            self.pool.blocks[bid]
            for bid in record.members
            if self.by_block[bid] == {key}
        ]
        reclaimable = [
            b
            for b in exclusive
            if b.ref_cnt == 0 and b.block_id not in self.pool._reuse_watchers
        ]
        shared = len(record.members) - len(exclusive)
        age_ms = (time.monotonic_ns() - record.last_used_ns) / 1e6
        self._drop(key)
        self.counters["older_checkpoints_retired"] += 1
        self.counters["retirement_shared_pages_kept"] += shared
        self.counters["retirement_referenced_pages_kept"] += len(exclusive) - len(
            reclaimable
        )
        # Active/shared bytes remain intact. Their eventual release can make
        # them ordinary orphan candidates; logical retirement is not freed RAM.
        for block in reclaimable:
            if block.block_hash is not None:
                from vllm.v1.core.kv_cache_utils import get_group_id

                self.evicted_by_group[get_group_id(block.block_hash)] += 1
            self.pool._maybe_evict_cached_block(block)
            self.pool.free_block_queue.remove(block)
        self.pool.free_block_queue.prepend_n(reclaimable)
        self.counters["older_checkpoint_pages_reclaimed"] += len(reclaimable)
        self.recovery.emit(
            "checkpoint_retire",
            session=record.session,
            checkpoint=key[1].hex()[:16],
            boundary=record.boundary,
            age_ms=age_ms,
            reclaimed=len(reclaimable),
            shared_kept=shared,
            referenced_kept=len(exclusive) - len(reclaimable),
            session_checkpoints=len(self.sessions.get(record.session, ())),
        )
        return len(reclaimable)

    def take(self, count: int) -> list["KVCacheBlock"]:
        if self.depth_first:
            started_cpu = time.thread_time_ns()
            selected = super().take(count)
            self.selection_cpu_ns += time.thread_time_ns() - started_cpu
            return selected

        from vllm.v1.core.kv_cache_utils import get_group_id

        started = time.perf_counter_ns()
        started_cpu = time.thread_time_ns()
        queue = self.pool.free_block_queue
        selected = []
        # Preserve the native O(k) unused-page fast path.
        while len(selected) < count:
            block = queue.fake_free_list_head.next_free_block
            if (
                block is None
                or block is queue.fake_free_list_tail
                or block.block_hash is not None
                or block.block_id in self.pool._reuse_watchers
            ):
                break
            selected.append(queue.popleft())
        if len(selected) < count:
            # Consume unused pages anywhere before discarding useful state.
            for block in queue.get_all_free_blocks():
                if (
                    block.block_hash is None
                    and block.block_id not in self.pool._reuse_watchers
                ):
                    queue.remove(block)
                    selected.append(block)
                    if len(selected) == count:
                        break
        if len(selected) < count:
            for key in list(self.records):
                record = self.records.get(key)
                if record is None or len(self.sessions[record.session]) <= 1:
                    continue
                freed = self._retire(key)
                need = min(freed, count - len(selected))
                if need:
                    selected.extend(queue.popleft_n(need))
                if len(selected) == count:
                    break
        if len(selected) < count:
            # At this point every indexed session has only its last checkpoint.
            # Unknown/unowned cache pages go before partial last-checkpoint loss.
            assert all(len(keys) == 1 for keys in self.sessions.values())

            def priority(block):
                if block.block_id in self.pool._reuse_watchers:
                    return (3, 0)
                if block.block_hash is None:
                    return (0, 0)
                if block.block_id not in self.by_block:
                    return (1, self.depths[get_group_id(block.block_hash)])
                return (2, self.depths[get_group_id(block.block_hash)])

            remaining = sorted(queue.get_all_free_blocks(), key=priority)
            for block in remaining[: count - len(selected)]:
                assert block.ref_cnt == 0 and not block.is_null
                if block.block_hash is not None:
                    gid = get_group_id(block.block_hash)
                    self.evicted_by_group[gid] += 1
                    if block.block_id in self.by_block:
                        self.fallback_by_depth[self.depths[gid]] += 1
                        self.counters["last_checkpoint_layer_pages"] += 1
                    else:
                        self.counters["orphan_cache_pages"] += 1
                queue.remove(block)
                selected.append(block)
        assert len(selected) == count
        self.selection_ns += time.perf_counter_ns() - started
        self.selection_cpu_ns += time.thread_time_ns() - started_cpu
        return selected

    def snapshot(self) -> dict:
        return {
            "name": (
                "layer_depth"
                if self.depth_first
                else "session_checkpoint_lru_then_layer"
            ),
            "selection_cpu_ns": self.selection_cpu_ns,
            "counters": dict(self.counters),
            "sessions": len(self.sessions),
            "checkpoints": len(self.records),
            "complete_checkpoints": sum(r.complete for r in self.records.values()),
            "session_checkpoint_counts": {
                s: len(keys) for s, keys in self.sessions.items()
            },
            "last_checkpoint_evicted_by_layer": dict(self.fallback_by_depth),
        }
