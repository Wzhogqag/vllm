# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure cost comparisons for serialized, singleton prefix recovery."""

import heapq
import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_offload.base import OffloadKey

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.manager import LayerTierCache


@dataclass(frozen=True)
class LayerwiseCosts:
    """Microseconds per token-layer, page, or synchronous wait."""

    token_layer: float
    gpu_check: float
    ssd_read: float
    cpu_to_gpu: float
    ssd_write: float
    wait: float

    @classmethod
    def parse(
        cls, costs: dict[str, float] | None, *, metadata_only: bool = False
    ) -> "LayerwiseCosts":
        names = {f.name for f in fields(cls)}
        if not isinstance(costs, dict) or costs.keys() != names:
            raise ValueError(f"hybrid_costs_us requires {sorted(names)}")
        for key, value in costs.items():
            if metadata_only and key == "gpu_check":
                if type(value) not in (int, float) or value != 0:
                    raise ValueError("Metadata-only recovery requires zero gpu_check")
                continue
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Expected finite positive {key} in hybrid_costs_us")
        return cls(**costs)

    def transfer(
        self,
        cache: "LayerTierCache",
        keys: set[OffloadKey],
        replacement_slots: int = 0,
    ) -> float:
        """Price marginal traffic relative to rebuilding Full attention rows.

        Both alternatives have to displace rows for the new Full columns.
        Do not count those backup writes again as staging overhead. Do
        charge promotions beyond the common footprint. The allocator still
        checks all physical slots, independently of this time estimate.
        """
        if not keys:
            return 0.0
        if len(keys) > cache.cpu._num_chunks:
            return math.inf
        disk = sum(not cache.in_cpu(k) for k in keys)
        cost = len(keys) * self.cpu_to_gpu + self.wait
        if disk:
            cost += disk * self.ssd_read + self.wait
            free = cache.cpu._get_num_free_chunks() + replacement_slots
            if disk > free:
                # File-backed idle copies outside the load can be recycled
                # immediately. Other primary rows may need a write first.
                free += sum(
                    k in cache.files and k not in keys
                    for k in cache.policy.evictable_chunks
                )
                if disk > free:
                    cost += (disk - free) * self.ssd_write + self.wait
        return cost

    def replay_costs(
        self, tokens: int, checks: list[int], transfers: list[float]
    ) -> list[float]:
        """Estimate time lost at each replay depth for one future visit.

        Credit the high rows that would no longer need transfer. Cap the
        cost at normal prefill and never assign a reward to losing data.
        """
        native = self.token_layer * tokens * len(checks)
        replay = 0.0
        load = sum(transfers)
        cost = [min(native, load)]
        for pages, transfer in zip(checks, transfers, strict=True):
            load -= transfer
            replay += tokens * self.token_layer + pages * self.gpu_check
            cost.append(max(cost[-1], min(native, replay + load + self.wait)))
        cost[-1] = native
        return cost


def discount_ancestors(
    paths: dict[BlockHash, tuple[BlockHash, ...]],
    costs: dict[BlockHash, list[float]],
    damage: dict[BlockHash, int],
) -> None:
    """Keep the best known continuation on a branch from counting twice.

    A recurrent state at a shorter endpoint is an alternative to its
    descendant's state. Full rows are still charged to every dependent
    descendant. Never discount a junction of observed branches, or rely on
    a longer path whose projected saving is smaller than the fallback.
    """
    children: dict[BlockHash, set[BlockHash]] = {}
    best: dict[BlockHash, float] = {}
    for h, path in paths.items():
        saving = costs[h][-1] - costs[h][damage[h]]
        for ancestor, child in zip(path, path[1:]):
            if ancestor in paths:
                children.setdefault(ancestor, set()).add(child)
                best[ancestor] = max(saving, best.get(ancestor, 0.0))
    for h, successors in children.items():
        base = costs[h][damage[h]]
        if len(successors) == 1 and best[h] > 0 and best[h] >= costs[h][-1] - base:
            # Losing the last layer or an unverified source still destroys
            # the fallback completely, even if a longer path is cheaper.
            costs[h][:-1] = [base] * (len(costs[h]) - 1)


def select_last_copies(
    groups: dict[tuple[int, tuple[BlockHash, ...]], list[OffloadKey]],
    costs: dict[BlockHash, list[float]],
    damage: dict[BlockHash, int],
    total_layers: int,
    limit: int,
) -> list[OffloadKey]:
    """Greedily charge a replay once per affected prefix and layer.

    Each group consists of pages with identical readers and replay depth.
    Losing an unverified page or the final layer costs the entire prefix.
    If two sets lose the same time, prefer keeping a repair path alive.
    Input order breaks ties.
    """
    if limit <= 0:
        return []
    selected: list[OffloadKey] = []
    order = list(groups)
    dependents: dict[BlockHash, list[int]] = {}
    for i, (depth, readers) in enumerate(order):
        for h in readers:
            if depth > damage[h]:
                dependents.setdefault(h, []).append(i)

    def score(i: int) -> tuple[float, float, int]:
        item = order[i]
        depth, readers = item
        pages = min(limit - len(selected), len(groups[item]))
        loss = 0
        work = 0.0
        for h in readers:
            if depth > damage[h]:
                loss += depth == total_layers
                work += costs[h][depth] - costs[h][damage[h]]
        return work / pages, loss / pages, i

    # The original order breaks ties. Losing a dependency can make other
    # pages cheaper, so refresh all affected priorities before the next pop.
    # A shrinking remaining budget can only *raise* a per-page cost. We can
    # safely defer this second kind of update until it reaches the top.
    current = [score(i) for i in range(len(order))]
    queue = current.copy()
    heapq.heapify(queue)
    while len(selected) < limit:
        remaining = limit - len(selected)
        entry = heapq.heappop(queue)
        i = entry[2]
        item = order[i]
        if entry != current[i] or item not in groups:
            continue
        if len(groups[item]) > remaining and (updated := score(i)) != entry:
            current[i] = updated
            heapq.heappush(queue, updated)
            continue
        depth, readers = item
        selected.extend(groups.pop(item)[:remaining])
        affected: set[int] = set()
        for h in readers:
            previous = damage[h]
            if depth > previous:
                damage[h] = depth
                if depth == total_layers or costs[h][depth] != costs[h][previous]:
                    affected.update(dependents.get(h, ()))
        if len(selected) == limit:
            break
        for j in affected:
            if order[j] in groups and (updated := score(j)) != current[j]:
                current[j] = updated
                heapq.heappush(queue, updated)
        if len(queue) > 2 * len(order):
            queue = [entry for entry in current if order[entry[2]] in groups]
            heapq.heapify(queue)
    return selected
