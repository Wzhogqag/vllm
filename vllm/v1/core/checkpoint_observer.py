# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only session view of aligned hybrid APC. No page references are held."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.request import Request, RequestStatus


@dataclass(frozen=True)
class Checkpoint:
    session: str
    tokens: int
    prefix: BlockHash
    linear: tuple[int, ...]
    state_complete: bool
    full_covered: bool

    @property
    def recoverable(self) -> bool:
        return self.state_complete and self.full_covered


@dataclass(frozen=True)
class Action:
    kind: str
    pages: tuple[int, ...]
    session: str
    layer: int | None = None


@dataclass(frozen=True)
class Preview:
    required: int
    blank: int
    actions: tuple[Action, ...]
    blocked: str | None = None

    @property
    def planned(self) -> int:
        return self.blank + sum(len(a.pages) for a in self.actions)

    @property
    def shortfall(self) -> int:
        return max(0, self.required - self.planned)

    @property
    def surplus(self) -> int:
        return max(0, self.planned - self.required)


def _layer_order(config: KVCacheConfig) -> list[int] | None:
    from vllm.model_executor.models.utils import extract_layer_index

    groups = config.kv_cache_groups
    if any(len(g.layer_names) != 1 for g in groups):
        return None
    try:
        by_layer = {
            extract_layer_index(g.layer_names[0]): i for i, g in enumerate(groups)
        }
    except (AssertionError, ValueError, IndexError):
        return None
    if set(by_layer) != set(range(len(groups))):
        return None
    return [by_layer[i] for i in range(len(groups))]


class CheckpointObserver:
    def __init__(self, config: KVCacheConfig, pool: BlockPool, hash_size: int):
        self.pool = pool
        specs = [g.kv_cache_spec for g in config.kv_cache_groups]
        self.full = [i for i, s in enumerate(specs) if isinstance(s, FullAttentionSpec)]
        self.linear = [i for i, s in enumerate(specs) if isinstance(s, MambaSpec)]
        self.size = specs[0].block_size
        self.stride = self.size // hash_size
        self.supported = (
            bool(self.full and self.linear)
            and all(
                s.block_size == self.size
                and (
                    isinstance(s, FullAttentionSpec)
                    or (isinstance(s, MambaSpec) and s.mamba_cache_mode == "align")
                )
                for s in specs
            )
            and self.size % hash_size == 0
        )
        self.order = _layer_order(config) if self.supported else None
        self.reset()

    def reset(self) -> None:
        self._until_prune = 128
        self.sessions: dict[
            str, dict[BlockHash, tuple[tuple[BlockHash, ...], int]]
        ] = {}

    def observe(self, request: Request) -> None:
        session = request.session_id
        if (
            not self.supported
            or not session
            or request.status
            not in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
                RequestStatus.FINISHED_REPETITION,
            )
        ):
            return
        end = min(request.num_computed_tokens, request.num_tokens) // self.size
        hashes = tuple(
            request.block_hashes[self.stride - 1 : end * self.stride : self.stride]
        )
        for i, key in enumerate(hashes, 1):
            if self.pool.get_cached_block(key, self.linear) is not None:
                self.sessions.setdefault(session, {})[key] = (hashes, i)
        self._until_prune -= 1
        if not self._until_prune:
            self._until_prune = 128
            for owner, entries in list(self.sessions.items()):
                for key in list(entries):
                    if not self._pages(key, self.linear):
                        del entries[key]
                if not entries:
                    del self.sessions[owner]

    def _pages(self, key: BlockHash, groups: list[int]) -> dict[int, int]:
        cache = self.pool.cached_block_hash_to_block
        pages = {}
        for group in groups:
            block = cache.get_one_block(make_block_hash_with_group_id(key, group))
            if block is not None:
                pages[group] = block.block_id
        return pages

    def snapshot(self) -> list[Checkpoint]:
        """Resolve current native mappings, including CoW and duplicate hashes."""
        result = []
        covered: dict[BlockHash, bool] = {}
        for session, entries in self.sessions.items():
            for key, (hashes, length) in entries.items():
                states = self._pages(key, self.linear)
                if not states:
                    continue
                # Chained prefix hashes let siblings reuse the coverage check.
                start = length
                while start and hashes[start - 1] not in covered:
                    start -= 1
                valid = not start or covered[hashes[start - 1]]
                for h in hashes[start:length]:
                    valid = (
                        valid and self.pool.get_cached_block(h, self.full) is not None
                    )
                    covered[h] = valid
                result.append(
                    Checkpoint(
                        session,
                        length * self.size,
                        key,
                        tuple(states.values()),
                        len(states) == len(self.linear),
                        valid,
                    )
                )
        return result

    def _index_paths(self) -> dict[BlockHash, dict[str, int]]:
        """Map each Full prefix hash to its session(s) and depth, not page IDs."""
        paths: dict[BlockHash, dict[str, int]] = defaultdict(dict)
        for session, entries in self.sessions.items():
            for hashes, length in entries.values():
                # A chained hash also identifies all preceding blocks.
                for depth in range(length - 1, -1, -1):
                    key = hashes[depth]
                    if session in paths[key]:
                        break
                    paths[key][session] = depth
        return paths

    def preview(self, required: int) -> Preview:
        """Simulate allocation in native queue order. Never authorize a release."""
        if required < 0:
            raise ValueError("Negative allocation size")
        if not required:
            return Preview(0, 0, ())
        if self.order is None:
            return Preview(required, 0, (), "unsupported layer order")
        queue = self.pool.free_block_queue.get_all_free_blocks()
        if len(queue) >= required and all(
            b.block_hash is None for b in queue[:required]
        ):
            return Preview(required, required, ())
        idle = {b.block_id for b in queue if not b.ref_cnt}
        counts = Counter(
            b.block_hash for b in self.pool.blocks if b.block_hash is not None
        )
        paths = self._index_paths()
        states: dict[int, Checkpoint] = {}
        shared: set[int] = set()
        live: dict[str, set[Checkpoint]] = defaultdict(set)
        for point in self.snapshot():
            for page in point.linear:
                if page in states:
                    shared.add(page)
                states[page] = point
            if point.recoverable:
                live[point.session].add(point)

        def uses(point: Checkpoint, key: BlockHash) -> bool:
            hashes, length = self.sessions[point.session][point.prefix]
            depth = paths[key][point.session]
            return depth < length and hashes[depth] == key

        actions: list[Action] = []
        removed: set[int] = set()
        blank = 0

        def finish(reason: str | None = None) -> Preview:
            return Preview(required, blank, tuple(actions), reason)

        def check(pages: tuple[int, ...]) -> str | None:
            for page in pages:
                if page not in idle or page in removed:
                    return "active or unavailable page"
                key = self.pool.blocks[page].block_hash
                if (
                    key is None
                    or counts[key] != 1
                    or page in self.pool.cached_block_hashes_by_block
                ):
                    return "ambiguous hash"
                if page in shared or (
                    page not in states
                    and (
                        get_group_id(key) not in self.full
                        or len(paths[get_block_hash(key)]) != 1
                    )
                ):
                    return "shared or unknown owner"
            return None

        for block in queue:
            page = block.block_id
            if page in removed:
                continue
            if block.block_hash is None:
                blank += 1
                if blank + len(removed) >= required:
                    return finish()
                continue
            if reason := check((page,)):
                return finish(reason)
            key = get_block_hash(block.block_hash)
            point = states.get(page)
            session = point.session if point else next(iter(paths[key]))
            valid = live[session]
            last = next(iter(valid)) if len(valid) == 1 else None
            if last and (point == last or (not point and uses(last, key))):
                hashes, length = self.sessions[session][last.prefix]
                for layer, group in enumerate(self.order):
                    keys = (last.prefix,) if group in self.linear else hashes[:length]
                    pages = tuple(self._pages(h, [group])[group] for h in keys)
                    if reason := check(pages):
                        return finish(reason)
                    actions.append(Action("layer", pages, session, layer))
                    removed.update(pages)
                    if blank + len(removed) >= required:
                        return finish()
                valid.clear()
            elif point:
                if not point.state_complete:
                    return finish("partial linear state")
                if reason := check(point.linear):
                    return finish(reason)
                actions.append(Action("checkpoint", point.linear, session))
                removed.update(point.linear)
                valid.discard(point)
            else:
                actions.append(Action("full", (page,), session))
                removed.add(page)
                valid.difference_update({p for p in valid if uses(p, key)})
            if blank + len(removed) >= required:
                return finish()
        return finish("queue exhausted")
