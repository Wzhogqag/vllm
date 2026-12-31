# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure cost comparisons for serialized, singleton prefix recovery."""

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
    selected: list[OffloadKey] = []

    def score(item: tuple[int, tuple[BlockHash, ...]]) -> tuple[float, float]:
        depth, readers = item
        pages = min(limit - len(selected), len(groups[item]))
        loss = 0
        work = 0.0
        for h in readers:
            if depth > damage[h]:
                loss += depth == total_layers
                work += costs[h][depth] - costs[h][damage[h]]
        return work / pages, loss / pages

    while len(selected) < limit:
        remaining = limit - len(selected)
        depth, readers = min(groups, key=score)
        selected.extend(groups.pop((depth, readers))[:remaining])
        for h in readers:
            damage[h] = max(damage[h], depth)
    return selected
