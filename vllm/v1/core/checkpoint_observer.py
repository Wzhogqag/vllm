# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only session view of aligned hybrid APC. No page references are held."""

from dataclasses import dataclass

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.request import Request, RequestStatus


@dataclass(frozen=True)
class Checkpoint:
    session: str
    tokens: int
    prefix: BlockHash
    full: tuple[tuple[int, ...], ...]  # token blocks, then Full groups
    linear: tuple[int, ...]  # endpoint, in Linear group order
    last_access: int

    @property
    def pages(self) -> frozenset[int]:
        return frozenset(self.linear).union(*self.full)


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
        self.clock = 0
        self.sessions: dict[
            str, dict[BlockHash, tuple[tuple[BlockHash, ...], int, int]]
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
        self.clock += 1
        for i, key in enumerate(hashes, 1):
            if self.pool.get_cached_block(key, self.full) is None:
                break
            if self.pool.get_cached_block(key, self.linear) is not None:
                self.sessions.setdefault(session, {})[key] = (hashes, i, self.clock)
        if self.clock % 128 == 0:
            self.snapshot()

    def snapshot(self) -> list[Checkpoint]:
        """Resolve current native mappings, including CoW and duplicate hashes."""
        result = []
        for session, entries in list(self.sessions.items()):
            for key, (hashes, length, access) in list(entries.items()):
                states = self.pool.get_cached_block(key, self.linear)
                rows = []
                if states is not None:
                    for h in hashes[:length]:
                        blocks = self.pool.get_cached_block(h, self.full)
                        if blocks is None:
                            break
                        rows.append(tuple(b.block_id for b in blocks))
                if states is None or len(rows) != length:
                    del entries[key]
                    continue
                result.append(
                    Checkpoint(
                        session,
                        length * self.size,
                        key,
                        tuple(rows),
                        tuple(b.block_id for b in states),
                        access,
                    )
                )
            if not entries:
                del self.sessions[session]
        return result

    def preview(self) -> tuple[Checkpoint, frozenset[int]] | None:
        """Oldest observed boundary and its idle, unshared pages. Never evict."""
        points = self.snapshot()
        for point in sorted(points, key=lambda p: (p.last_access, p.tokens)):
            shared = set().union(*(p.pages for p in points if p is not point))
            idle = frozenset(
                i for i in point.pages - shared if not self.pool.blocks[i].ref_cnt
            )
            if idle:
                return point, idle
        return None
