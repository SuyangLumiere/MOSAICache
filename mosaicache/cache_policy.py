"""Streaming Memory update and budgeted history selection."""

from dataclasses import dataclass, replace
import hashlib
from typing import Any, Dict, List, Optional, Tuple

from .config import MOSAICacheConfig
from .haar_descriptor import compute_second_order_innovation


@dataclass
class CacheEntry:
    slot_id: int
    chunk_idx: int
    source_frame: int
    fidelity: str
    token_cost: int
    innovation: float
    k: Any = None
    v: Any = None


@dataclass
class RecentChunk:
    chunk_idx: int
    start_frame: int
    end_frame: int
    token_cost: int
    k: Any = None
    v: Any = None


def deterministic_frame_draw(video_seed: int, chunk_idx: int, chunk_frames: int) -> int:
    digest = hashlib.blake2b(f"{video_seed}:{chunk_idx}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % chunk_frames


class MOSAICachePolicy:
    """Select slot anchors online and admit complete Memory entries at readout."""

    def __init__(self, config: MOSAICacheConfig, video_seed: int = 17) -> None:
        self.cfg = config
        self.video_seed = video_seed
        self.recent: List[RecentChunk] = []
        self.memory_slots: Dict[int, CacheEntry] = {}
        self.chunk_innovations: Dict[int, float] = {}
        self._z_prev2: Any = None
        self._z_prev1: Any = None

    def is_native_slot(self, slot_id: int) -> bool:
        return slot_id % self.cfg.native_stride == 0

    def slot_for_chunk(self, chunk_idx: int) -> Optional[int]:
        p, radius = self.cfg.slot_period, self.cfg.slot_radius
        slot = (chunk_idx + p // 2) // p
        if slot >= 0 and abs(chunk_idx - slot * p) <= radius:
            return slot
        return None

    @property
    def memory_tokens(self) -> int:
        return sum(entry.token_cost for entry in self.memory_slots.values())

    @property
    def recent_tokens(self) -> int:
        return sum(chunk.token_cost for chunk in self.recent)

    def composition_counts(self) -> Tuple[int, int]:
        native = sum(entry.fidelity == "Native" for entry in self.memory_slots.values())
        return native, len(self.memory_slots) - native

    def retained_chunk_indices(self) -> List[int]:
        return sorted(entry.chunk_idx for entry in self.memory_slots.values())

    def _innovation(self, descriptor_z: Any, innovation_a: Optional[float]) -> float:
        if innovation_a is not None:
            return float(innovation_a)
        return compute_second_order_innovation(descriptor_z, self._z_prev1, self._z_prev2)

    def record_innovation(self, chunk_idx: int, descriptor_z: Any, innovation_a: Optional[float] = None) -> float:
        score = self._innovation(descriptor_z, innovation_a)
        self._z_prev2, self._z_prev1 = self._z_prev1, descriptor_z
        self.chunk_innovations[chunk_idx] = score
        return score

    def update(
        self,
        chunk_idx: int,
        k_chunk: Any,
        v_chunk: Any,
        descriptor_z: Any,
        pool_fn=None,
        innovation_a: Optional[float] = None,
    ) -> None:
        """Commit one finalized chunk in chronological order. Use None KV for a schedule run."""
        cfg = self.cfg
        frames = cfg.chunk_frames
        start = chunk_idx * frames
        chunk = RecentChunk(
            chunk_idx, start, start + frames - 1, frames * cfg.tokens_per_frame, k_chunk, v_chunk
        )
        score = self._innovation(descriptor_z, innovation_a)
        recent = self.recent + [chunk]
        evicted = max(0, len(recent) - cfg.recent_fe // frames)

        for outgoing in recent[:evicted]:
            outgoing_score = score if outgoing is chunk else self.chunk_innovations[outgoing.chunk_idx]
            entry = self._memory_entry(outgoing, outgoing_score, pool_fn)
            if entry is not None:
                self.memory_slots[entry.slot_id] = entry
                self._enforce_memory_budget()

        self.recent = recent[evicted:]
        self.record_innovation(chunk_idx, descriptor_z, score)

    def _memory_entry(self, chunk: RecentChunk, score: float, pool_fn) -> Optional[CacheEntry]:
        cfg = self.cfg
        slot = self.slot_for_chunk(chunk.chunk_idx)
        if slot is None:
            return None
        incumbent = self.memory_slots.get(slot)
        if incumbent is not None and (incumbent.chunk_idx == 0 or score <= incumbent.innovation):
            return None

        native = self.is_native_slot(slot)
        cost = cfg.tokens_per_frame if native else cfg.pooled_tokens_per_frame
        if cost > cfg.memory_token_budget:
            return None
        offset = cfg.chunk_frames - 1 if native else deterministic_frame_draw(
            self.video_seed, chunk.chunk_idx, cfg.chunk_frames
        )

        k, v = None, None
        if chunk.k is not None:
            k, v = chunk.k[offset], chunk.v[offset]
            if native:
                # A tensor slice would keep the entire dense chunk's storage alive.
                if hasattr(k, "clone"):
                    k, v = k.clone(), v.clone()
            else:
                if pool_fn is None:
                    raise ValueError("Pooled tensor entries require a phase-aligned pool_fn.")
                k, v = pool_fn(k, v)

        return CacheEntry(
            slot, chunk.chunk_idx, chunk.start_frame + offset,
            "Native" if native else "Pooled", cost, score, k, v,
        )

    def _enforce_memory_budget(self) -> None:
        while self.memory_tokens > self.cfg.memory_token_budget:
            slots = sorted(self.memory_slots)
            if len(slots) == 2:
                victim = slots[-1]
            else:
                victim = min(
                    slots[1:-1],
                    key=lambda slot: (self.memory_slots[slot].innovation, slot),
                )
            del self.memory_slots[victim]

    def assemble_readout(
        self,
        current_frames: int,
        current_start_frame: int,
    ) -> Tuple[List[CacheEntry], List[RecentChunk], int]:
        """Return Memory entries, Recent frames, and the total attention token count."""
        cfg = self.cfg
        if not 0 <= current_frames <= cfg.attention_cap_fe:
            raise ValueError("Current frames must fit within the attention cap.")
        tokens_per_frame = cfg.tokens_per_frame
        history_budget = (cfg.attention_cap_fe - current_frames) * tokens_per_frame

        recent = []
        rec_tokens = 0
        rec_cap = min(history_budget, cfg.recent_token_budget)
        for chunk in reversed(self.recent):
            stop = min(chunk.end_frame + 1, current_start_frame)
            available = max(0, stop - chunk.start_frame)
            frames = min(available, (rec_cap - rec_tokens) // tokens_per_frame)
            if not frames:
                continue
            cost = frames * tokens_per_frame
            if cost == chunk.token_cost:
                recent.append(chunk)
            else:
                end = stop - chunk.start_frame
                window = slice(end - frames, end)
                recent.append(replace(
                    chunk, start_frame=stop - frames, end_frame=stop - 1, token_cost=cost,
                    k=None if chunk.k is None else chunk.k[window],
                    v=None if chunk.v is None else chunk.v[window],
                ))
            rec_tokens += cost
        recent.reverse()

        remaining = history_budget - rec_tokens
        eligible = sorted(
            (entry for entry in self.memory_slots.values() if entry.source_frame < current_start_frame),
            key=lambda entry: entry.chunk_idx,
        )
        if sum(entry.token_cost for entry in eligible) <= remaining:
            memory = eligible
        else:
            endpoints = [eligible[0], eligible[-1]] if len(eligible) >= 2 else eligible
            interior = sorted(eligible[1:-1], key=lambda entry: (-entry.innovation, entry.chunk_idx))
            memory = []
            for entry in endpoints + interior:
                if entry.token_cost <= remaining:
                    memory.append(entry)
                    remaining -= entry.token_cost
            memory.sort(key=lambda entry: entry.chunk_idx)

        total = sum(entry.token_cost for entry in memory) + rec_tokens + current_frames * tokens_per_frame
        return memory, recent, total
