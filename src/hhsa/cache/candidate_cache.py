"""Per-request, per-group candidate pool cache for CSA2-style hierarchical search."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CandidatePoolEntry:
    """Shared candidate pool produced by a group leader layer for a query chunk.

    All candidate positions are stored as logical absolute block start positions (`>= 0`,
    `-1` for padded empty slots) along with optional packed-document segment IDs.
    """

    request_id: str
    group_id: int
    leader_layer: int
    chunk_start: int
    chunk_end: int
    block_size: int
    candidate_budget: int
    is_full_pool: bool
    block_positions: torch.LongTensor
    block_doc_ids: torch.LongTensor | None
    query_positions: torch.LongTensor
    query_doc_ids: torch.LongTensor | None
    prev_sel_block_positions: torch.LongTensor | None = None
    prev_sel_block_doc_ids: torch.LongTensor | None = None
    prev_q_repr: torch.Tensor | None = None
    leader_q_repr: torch.Tensor | None = None
    # Compact physical completed-block slots (`[B, Tq_c, M]`, `-1` padded) produced by the
    # opt-in Wave 1 fast runtime. They let followers reuse/rerank block sets without mapping
    # logical block positions back to slots (no `[B, Tq_c, Tk]` tensors, no `.item()` syncs).
    block_slots: torch.LongTensor | None = None
    prev_sel_block_slots: torch.LongTensor | None = None
    # Expanded physical token slots (`[B, Tq_c, Ksel]`, `-1` padded) for a single-token
    # Decode. Written by the Wave 1 Step 1d leader so fixed-reuse followers can reuse the
    # leader's final Top-K tokens directly, without block masks, Top-K, or slot expansion.
    prev_token_slots: torch.IntTensor | None = None

    def memory_bytes(self) -> int:
        total = int(self.block_positions.numel() * self.block_positions.element_size())
        total += int(self.query_positions.numel() * self.query_positions.element_size())
        if self.block_slots is not None:
            total += int(self.block_slots.numel() * self.block_slots.element_size())
        if self.prev_sel_block_slots is not None:
            total += int(
                self.prev_sel_block_slots.numel()
                * self.prev_sel_block_slots.element_size()
            )
        if self.prev_token_slots is not None:
            total += int(
                self.prev_token_slots.numel() * self.prev_token_slots.element_size()
            )
        if self.block_doc_ids is not None:
            total += int(self.block_doc_ids.numel() * self.block_doc_ids.element_size())
        if self.query_doc_ids is not None:
            total += int(self.query_doc_ids.numel() * self.query_doc_ids.element_size())
        if self.prev_sel_block_positions is not None:
            total += int(
                self.prev_sel_block_positions.numel()
                * self.prev_sel_block_positions.element_size()
            )
        if self.prev_sel_block_doc_ids is not None:
            total += int(
                self.prev_sel_block_doc_ids.numel()
                * self.prev_sel_block_doc_ids.element_size()
            )
        if self.prev_q_repr is not None:
            total += int(self.prev_q_repr.numel() * self.prev_q_repr.element_size())
        if self.leader_q_repr is not None:
            total += int(self.leader_q_repr.numel() * self.leader_q_repr.element_size())
        return total


def _pad_or_slice_last_dim(
    tensors: list[torch.Tensor], *, pad_value: int = -1
) -> torch.Tensor:
    max_m = max(int(t.shape[-1]) for t in tensors)
    if max_m == 0:
        b = tensors[0].shape[0]
        total_t = sum(int(t.shape[1]) for t in tensors)
        return tensors[0].new_empty((b, total_t, 0))
    padded: list[torch.Tensor] = []
    for t in tensors:
        m = int(t.shape[-1])
        if m < max_m:
            pad_shape = (*t.shape[:-1], max_m - m)
            pad = torch.full(pad_shape, pad_value, dtype=t.dtype, device=t.device)
            padded.append(torch.cat([t, pad], dim=-1))
        else:
            padded.append(t)
    return torch.cat(padded, dim=1)


class CandidateCache:
    """Lifetime- and isolation-checked candidate cache keyed by request, group, and chunk.

    Enforces strict isolation across `request_id`, logical `query_positions`, and optional
    `query_doc_ids`, and releases group chunks once consumed by the final group follower.

    `strict_validation=False` is an opt-in Wave 1 A2 fast-runtime mode: it keeps every
    shape/range/presence check (request id, chunk span, query position shape, document-id
    shape and presence) but skips the GPU->CPU `torch.equal` value comparisons, so a
    per-step decode call issues no host synchronization. Defaults to strict validation so
    all existing isolation guarantees and tests are unchanged.
    """

    def __init__(self, *, strict_validation: bool = True) -> None:
        self.strict_validation = bool(strict_validation)
        self._entries: dict[tuple[str, int, int, int], CandidatePoolEntry] = {}
        self._current_bytes: int = 0
        self._peak_bytes: int = 0
        self._write_count: int = 0
        self._hit_count: int = 0
        self._evict_count: int = 0

    def _entry_bytes(self, entry: CandidatePoolEntry) -> int:
        return entry.memory_bytes()

    def put_chunk(self, entry: CandidatePoolEntry) -> None:
        if not entry.request_id:
            raise ValueError("CandidatePoolEntry.request_id must be non-empty")
        if entry.chunk_end <= entry.chunk_start:
            raise ValueError(
                f"Invalid chunk range [{entry.chunk_start}, {entry.chunk_end})"
            )
        if entry.block_positions.ndim != 3:
            raise ValueError(
                f"Expected 3D block_positions [B, Tq_c, M], got {tuple(entry.block_positions.shape)}"
            )
        b, tq_c, _m = entry.block_positions.shape
        if tq_c != (entry.chunk_end - entry.chunk_start):
            raise ValueError(
                f"Chunk span [{entry.chunk_start}, {entry.chunk_end}) != block_positions Tq_c={tq_c}"
            )
        if entry.query_positions.shape != (b, tq_c):
            raise ValueError(
                f"query_positions shape {tuple(entry.query_positions.shape)} != {(b, tq_c)}"
            )
        if entry.block_doc_ids is not None and entry.block_doc_ids.shape != entry.block_positions.shape:
            raise ValueError(
                f"block_doc_ids shape {tuple(entry.block_doc_ids.shape)} != {tuple(entry.block_positions.shape)}"
            )
        if entry.query_doc_ids is not None and entry.query_doc_ids.shape != (b, tq_c):
            raise ValueError(
                f"query_doc_ids shape {tuple(entry.query_doc_ids.shape)} != {(b, tq_c)}"
            )
        for name, slots in (
            ("block_slots", entry.block_slots),
            ("prev_sel_block_slots", entry.prev_sel_block_slots),
            ("prev_token_slots", entry.prev_token_slots),
        ):
            if slots is None:
                continue
            if slots.ndim != 3 or slots.shape[:2] != (b, tq_c):
                raise ValueError(
                    f"{name} shape {tuple(slots.shape)} must be [B={b}, Tq_c={tq_c}, M]"
                )

        detached = CandidatePoolEntry(
            request_id=str(entry.request_id),
            group_id=int(entry.group_id),
            leader_layer=int(entry.leader_layer),
            chunk_start=int(entry.chunk_start),
            chunk_end=int(entry.chunk_end),
            block_size=int(entry.block_size),
            candidate_budget=int(entry.candidate_budget),
            is_full_pool=bool(entry.is_full_pool),
            block_positions=entry.block_positions.detach(),
            block_doc_ids=(
                entry.block_doc_ids.detach() if entry.block_doc_ids is not None else None
            ),
            query_positions=entry.query_positions.detach(),
            query_doc_ids=(
                entry.query_doc_ids.detach() if entry.query_doc_ids is not None else None
            ),
            prev_sel_block_positions=(
                entry.prev_sel_block_positions.detach()
                if entry.prev_sel_block_positions is not None
                else None
            ),
            prev_sel_block_doc_ids=(
                entry.prev_sel_block_doc_ids.detach()
                if entry.prev_sel_block_doc_ids is not None
                else None
            ),
            prev_q_repr=entry.prev_q_repr.detach() if entry.prev_q_repr is not None else None,
            leader_q_repr=entry.leader_q_repr.detach() if entry.leader_q_repr is not None else None,
            block_slots=entry.block_slots.detach() if entry.block_slots is not None else None,
            prev_sel_block_slots=(
                entry.prev_sel_block_slots.detach()
                if entry.prev_sel_block_slots is not None
                else None
            ),
            prev_token_slots=(
                entry.prev_token_slots.detach()
                if entry.prev_token_slots is not None
                else None
            ),
        )

        key = (detached.request_id, detached.group_id, detached.chunk_start, detached.chunk_end)
        if key in self._entries:
            self._current_bytes -= self._entry_bytes(self._entries[key])
        self._entries[key] = detached
        self._current_bytes += self._entry_bytes(detached)
        self._peak_bytes = max(self._peak_bytes, self._current_bytes)
        self._write_count += 1

    def _validate_entry(
        self,
        entry: CandidatePoolEntry,
        *,
        request_id: str,
        query_positions: torch.LongTensor,
        query_doc_ids: torch.LongTensor | None,
    ) -> None:
        if entry.request_id != request_id:
            raise ValueError(
                f"Request isolation violation: entry={entry.request_id!r} != caller={request_id!r}"
            )
        qpos_ref = entry.query_positions.to(device=query_positions.device)
        if qpos_ref.shape != query_positions.shape:
            raise ValueError(
                "Query position isolation violation: cached query_positions shape mismatch"
            )
        if (entry.query_doc_ids is None) != (query_doc_ids is None):
            raise ValueError(
                "Document ID isolation violation: query_doc_ids presence mismatch"
            )
        if entry.query_doc_ids is not None and query_doc_ids is not None:
            qdoc_ref = entry.query_doc_ids.to(device=query_doc_ids.device)
            if qdoc_ref.shape != query_doc_ids.shape:
                raise ValueError(
                    "Document ID isolation violation: cached query_doc_ids shape mismatch"
                )
            if self.strict_validation and not bool(torch.equal(qdoc_ref, query_doc_ids)):
                raise ValueError(
                    "Document ID isolation violation: cached query_doc_ids do not match caller"
                )
        if self.strict_validation and not bool(torch.equal(qpos_ref, query_positions)):
            raise ValueError(
                "Query position isolation violation: cached query_positions do not match caller"
            )

    def get_chunk(
        self,
        *,
        request_id: str,
        group_id: int,
        chunk_start: int,
        chunk_end: int,
        query_positions: torch.LongTensor,
        query_doc_ids: torch.LongTensor | None = None,
        release: bool = False,
    ) -> CandidatePoolEntry:
        req = str(request_id)
        gid = int(group_id)
        exact_key = (req, gid, int(chunk_start), int(chunk_end))

        if exact_key in self._entries:
            entry = self._entries[exact_key]
            self._validate_entry(
                entry,
                request_id=req,
                query_positions=query_positions,
                query_doc_ids=query_doc_ids,
            )
            self._hit_count += 1
            if release:
                self._entries.pop(exact_key)
                self._current_bytes -= self._entry_bytes(entry)
                self._evict_count += 1
            return entry

        # Fallback path: assemble requested [chunk_start, chunk_end) from contiguous chunks
        group_keys = sorted(
            (k for k in self._entries if k[0] == req and k[1] == gid),
            key=lambda k: (k[2], k[3]),
        )
        if not group_keys:
            raise KeyError(
                f"CandidateCache missing entry for request={req!r}, group={gid}, "
                f"range=[{chunk_start}, {chunk_end})"
            )

        cur = int(chunk_start)
        end = int(chunk_end)
        blk_slices: list[torch.Tensor] = []
        bdoc_slices: list[torch.Tensor] = []
        qpos_slices: list[torch.Tensor] = []
        qdoc_slices: list[torch.Tensor] = []
        psel_slices: list[torch.Tensor] = []
        psel_doc_slices: list[torch.Tensor] = []
        pq_slices: list[torch.Tensor] = []
        lq_slices: list[torch.Tensor] = []
        slot_slices: list[torch.Tensor] = []
        psel_slot_slices: list[torch.Tensor] = []
        ptok_slices: list[torch.Tensor] = []
        used_keys: list[tuple[str, int, int, int]] = []
        has_bdoc: bool | None = None
        has_qdoc: bool | None = None
        all_full = True
        leader_layer = self._entries[group_keys[0]].leader_layer
        block_size = self._entries[group_keys[0]].block_size
        cand_budget = self._entries[group_keys[0]].candidate_budget

        for gk in group_keys:
            sub = self._entries[gk]
            if sub.chunk_end <= cur:
                continue
            if sub.chunk_start > cur:
                break
            ov_s = cur
            ov_e = min(end, sub.chunk_end)
            lo = ov_s - sub.chunk_start
            hi = ov_e - sub.chunk_start
            blk_slices.append(sub.block_positions[:, lo:hi, :])
            qpos_slices.append(sub.query_positions[:, lo:hi])

            cur_has_bdoc = sub.block_doc_ids is not None
            if has_bdoc is None:
                has_bdoc = cur_has_bdoc
            elif has_bdoc != cur_has_bdoc:
                raise ValueError("Inconsistent block_doc_ids presence across cached slices")
            if sub.block_doc_ids is not None:
                bdoc_slices.append(sub.block_doc_ids[:, lo:hi, :])

            cur_has_qdoc = sub.query_doc_ids is not None
            if has_qdoc is None:
                has_qdoc = cur_has_qdoc
            elif has_qdoc != cur_has_qdoc:
                raise ValueError("Inconsistent query_doc_ids presence across cached slices")
            if sub.query_doc_ids is not None:
                qdoc_slices.append(sub.query_doc_ids[:, lo:hi])

            if sub.prev_sel_block_positions is not None:
                psel_slices.append(sub.prev_sel_block_positions[:, lo:hi, :])
            if sub.prev_sel_block_doc_ids is not None:
                psel_doc_slices.append(sub.prev_sel_block_doc_ids[:, lo:hi, :])
            if sub.prev_q_repr is not None:
                pq_slices.append(sub.prev_q_repr[:, lo:hi, :])
            if sub.leader_q_repr is not None:
                lq_slices.append(sub.leader_q_repr[:, lo:hi, :])
            if sub.block_slots is not None:
                slot_slices.append(sub.block_slots[:, lo:hi, :])
            if sub.prev_sel_block_slots is not None:
                psel_slot_slices.append(sub.prev_sel_block_slots[:, lo:hi, :])
            if sub.prev_token_slots is not None:
                ptok_slices.append(sub.prev_token_slots[:, lo:hi, :])

            all_full = all_full and sub.is_full_pool
            used_keys.append(gk)
            cur = ov_e
            if cur == end:
                break

        if cur != end or not blk_slices:
            raise KeyError(
                f"CandidateCache missing contiguous coverage for request={req!r}, group={gid}, "
                f"range=[{chunk_start}, {chunk_end})"
            )

        stitched = CandidatePoolEntry(
            request_id=req,
            group_id=gid,
            leader_layer=leader_layer,
            chunk_start=int(chunk_start),
            chunk_end=int(chunk_end),
            block_size=block_size,
            candidate_budget=cand_budget,
            is_full_pool=all_full,
            block_positions=_pad_or_slice_last_dim(blk_slices, pad_value=-1),
            block_doc_ids=(
                _pad_or_slice_last_dim(bdoc_slices, pad_value=-1) if bdoc_slices else None
            ),
            query_positions=torch.cat(qpos_slices, dim=1),
            query_doc_ids=(torch.cat(qdoc_slices, dim=1) if qdoc_slices else None),
            prev_sel_block_positions=(
                _pad_or_slice_last_dim(psel_slices, pad_value=-1)
                if len(psel_slices) == len(used_keys)
                else None
            ),
            prev_sel_block_doc_ids=(
                _pad_or_slice_last_dim(psel_doc_slices, pad_value=-1)
                if len(psel_doc_slices) == len(used_keys)
                else None
            ),
            prev_q_repr=(
                torch.cat(pq_slices, dim=1) if len(pq_slices) == len(used_keys) else None
            ),
            leader_q_repr=(
                torch.cat(lq_slices, dim=1) if len(lq_slices) == len(used_keys) else None
            ),
            block_slots=(
                _pad_or_slice_last_dim(slot_slices, pad_value=-1)
                if len(slot_slices) == len(used_keys)
                else None
            ),
            prev_sel_block_slots=(
                _pad_or_slice_last_dim(psel_slot_slices, pad_value=-1)
                if len(psel_slot_slices) == len(used_keys)
                else None
            ),
            prev_token_slots=(
                _pad_or_slice_last_dim(ptok_slices, pad_value=-1)
                if len(ptok_slices) == len(used_keys)
                else None
            ),
        )
        self._validate_entry(
            stitched,
            request_id=req,
            query_positions=query_positions,
            query_doc_ids=query_doc_ids,
        )
        self._hit_count += 1
        if release:
            for gk in used_keys:
                sub = self._entries[gk]
                if sub.chunk_end <= end:
                    self._entries.pop(gk)
                    self._current_bytes -= self._entry_bytes(sub)
                    self._evict_count += 1
        return stitched

    def release_group(self, request_id: str, group_id: int) -> int:
        req = str(request_id)
        gid = int(group_id)
        keys = [k for k in self._entries if k[0] == req and k[1] == gid]
        for k in keys:
            removed = self._entries.pop(k)
            self._current_bytes -= self._entry_bytes(removed)
            self._evict_count += 1
        return len(keys)

    def clear_request(self, request_id: str) -> int:
        req = str(request_id)
        keys = [k for k in self._entries if k[0] == req]
        for k in keys:
            removed = self._entries.pop(k)
            self._current_bytes -= self._entry_bytes(removed)
            self._evict_count += 1
        return len(keys)

    def clear(self) -> None:
        self._evict_count += len(self._entries)
        self._entries.clear()
        self._current_bytes = 0

    def memory_bytes(self) -> int:
        return max(0, int(self._current_bytes))

    def peak_memory_bytes(self) -> int:
        return int(self._peak_bytes)

    def stats(self) -> dict[str, int]:
        return {
            "active_entries": len(self._entries),
            "current_bytes": self.memory_bytes(),
            "peak_bytes": self.peak_memory_bytes(),
            "write_count": self._write_count,
            "hit_count": self._hit_count,
            "evict_count": self._evict_count,
        }
