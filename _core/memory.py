"""Two-tier Formal-Danus memory: project-shared GlobalMemory (+ BM25) and per-worker LocalMemory."""

from __future__ import annotations

import asyncio
import datetime
import json
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from _core.bm25 import BM25Index, count_terms, tokenize
from _core.fs import AsyncFS

if TYPE_CHECKING:
    from collections.abc import Sequence

# The 11 Danus GlobalMemory kinds -> default `verifiable` flag.
GLOBAL_KINDS: dict[str, bool] = {
    "conclusion": True,
    "example": True,
    "counterexample": True,
    "proof_attempt": True,
    "plan": False,
    "dead_end": False,
    "direction": False,
    "obstacle": False,
    "master_guidance": False,
    "verification": False,
    "elaboration": False,
}

STATUSES: tuple[str, ...] = (
    "unverified",
    "verifying",
    "verified",
    "refuted",
    "open",
    "supported",
    "challenged",
)


def _utc_now() -> str:
    return (
        datetime.datetime.now(datetime.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _parse_entry_lines(text: str) -> list[GlobalMemoryEntry]:
    entries: list[GlobalMemoryEntry] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            entries.append(GlobalMemoryEntry.from_dict(payload))
    return entries


@dataclass(frozen=True)
class GlobalMemoryEntry:
    """One append-only entry in the shared GlobalMemory log."""

    entry_id: str
    timestamp_utc: str
    author: str
    kind: str
    title: str
    body: str
    status: str
    verifiable: bool
    tags: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "entry_id": self.entry_id,
            "timestamp_utc": self.timestamp_utc,
            "author": self.author,
            "kind": self.kind,
            "title": self.title,
            "body": self.body,
            "status": self.status,
            "verifiable": self.verifiable,
            "tags": list(self.tags),
            "refs": list(self.refs),
        }
        if self.extra:
            out["extra"] = self.extra
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GlobalMemoryEntry:
        return cls(
            entry_id=str(data.get("entry_id", "")),
            timestamp_utc=str(data.get("timestamp_utc", "")),
            author=str(data.get("author", "")),
            kind=str(data.get("kind", "direction")),
            title=str(data.get("title", "")),
            body=str(data.get("body", "")),
            status=str(data.get("status", "open")),
            verifiable=bool(data.get("verifiable", False)),
            tags=tuple(str(t) for t in (data.get("tags") or [])),
            refs=tuple(str(r) for r in (data.get("refs") or [])),
            extra=dict(data.get("extra") or {}),
        )


class GlobalMemory:
    """Project-shared append-only memory log with cached BM25 search over the 11 Danus kinds."""

    ENTRIES_PATH = "global_memory/entries.jsonl"

    def __init__(self, fs: AsyncFS) -> None:
        self._fs = fs
        self._lock = asyncio.Lock()
        self._cached_raw: str = ""
        self._cached_entries: list[GlobalMemoryEntry] = []
        self._doc_tokens_cache: dict[
            tuple[str, str, str, str], tuple[int, dict[str, int]]
        ] = {}
        self._cached_bm25_key: tuple[int, str, str | None, str | None] | None = None
        self._cached_bm25: tuple[list[GlobalMemoryEntry], BM25Index] | None = None

    async def _load_entries_locked(self) -> list[GlobalMemoryEntry]:
        raw = await self._fs.read_text(self.ENTRIES_PATH) or ""
        if not raw:
            if self._cached_raw:
                self._cached_raw = ""
                self._cached_entries = []
                self._cached_bm25_key = None
                self._cached_bm25 = None
            return self._cached_entries
        if raw is self._cached_raw or raw == self._cached_raw:
            return self._cached_entries
        if (
            self._cached_raw
            and self._cached_raw.endswith("\n")
            and raw.startswith(self._cached_raw)
        ):
            delta = raw[len(self._cached_raw) :]
            self._cached_entries.extend(_parse_entry_lines(delta))
            self._cached_raw = raw
            return self._cached_entries
        self._cached_entries = _parse_entry_lines(raw)
        self._cached_raw = raw
        self._cached_bm25_key = None
        self._cached_bm25 = None
        return self._cached_entries

    def _entry_counted_tokens(
        self, entry: GlobalMemoryEntry
    ) -> tuple[int, dict[str, int]]:
        key = (entry.entry_id, entry.kind, entry.title, entry.body)
        cached = self._doc_tokens_cache.get(key)
        if cached is not None:
            return cached
        tokens = tokenize(
            f"{entry.kind} {entry.title} {entry.body} "
            f"{' '.join(entry.tags)} {' '.join(entry.refs)}"
        )
        counted = count_terms(tokens)
        self._doc_tokens_cache[key] = counted
        return counted

    async def all_entries(self) -> list[GlobalMemoryEntry]:
        async with self._lock:
            entries = await self._load_entries_locked()
            return list(entries)

    async def add(
        self,
        *,
        author: str,
        kind: str,
        title: str,
        body: str,
        status: str | None = None,
        tags: list[str] | tuple[str, ...] = (),
        refs: list[str] | tuple[str, ...] = (),
        extra: dict[str, Any] | None = None,
    ) -> GlobalMemoryEntry:
        """Append a validated entry to ``global_memory/entries.jsonl``."""
        if kind not in GLOBAL_KINDS:
            valid = ", ".join(sorted(GLOBAL_KINDS))
            raise ValueError(
                f"invalid global memory kind {kind!r}; expected one of: {valid}"
            )
        verifiable = GLOBAL_KINDS[kind]
        resolved_status = status or ("unverified" if verifiable else "open")
        if resolved_status not in STATUSES:
            raise ValueError(
                f"invalid status {resolved_status!r}; expected one of: {', '.join(STATUSES)}"
            )
        entry = GlobalMemoryEntry(
            entry_id=uuid.uuid4().hex[:12],
            timestamp_utc=_utc_now(),
            author=author,
            kind=kind,
            title=title.strip(),
            body=body.strip(),
            status=resolved_status,
            verifiable=verifiable,
            tags=tuple(str(t).strip() for t in tags if str(t).strip()),
            refs=tuple(str(r).strip() for r in refs if str(r).strip()),
            extra=dict(extra or {}),
        )
        line = json.dumps(entry.to_dict(), ensure_ascii=False)
        async with self._lock:
            existing = await self._fs.read_text(self.ENTRIES_PATH) or ""
            was_synced = existing is self._cached_raw or existing == self._cached_raw
            new_content = (
                f"{existing}{line}\n"
                if existing.endswith("\n") or not existing
                else f"{existing}\n{line}\n"
            )
            await self._fs.write_text(self.ENTRIES_PATH, new_content)
            if was_synced:
                self._cached_entries.append(entry)
                self._cached_raw = new_content
                if (
                    self._cached_bm25 is not None
                    and self._cached_bm25_key is not None
                    and (self._cached_bm25_key[2] in (None, entry.kind))
                    and (self._cached_bm25_key[3] in (None, entry.author))
                ):
                    subset, bm25_idx = self._cached_bm25
                    dl, tf = self._entry_counted_tokens(entry)
                    subset.append(entry)
                    bm25_idx.add_counted(dl, tf)
                    self._cached_bm25_key = (
                        len(self._cached_entries),
                        entry.entry_id,
                        self._cached_bm25_key[2],
                        self._cached_bm25_key[3],
                    )
                else:
                    self._cached_bm25_key = None
                    self._cached_bm25 = None
        return entry

    async def latest(
        self,
        *,
        kind: str | None = None,
        exclude_kinds: Sequence[str] = (),
        limit: int = 10,
    ) -> list[GlobalMemoryEntry]:
        """Return the most recent entries, optionally filtered by ``kind`` or ``exclude_kinds``."""
        excluded = frozenset(exclude_kinds) if exclude_kinds else frozenset()
        want = max(1, limit)
        async with self._lock:
            entries = await self._load_entries_locked()
            out: list[GlobalMemoryEntry] = []
            for entry in reversed(entries):
                if kind is not None and entry.kind != kind:
                    continue
                if excluded and entry.kind in excluded:
                    continue
                out.append(entry)
                if len(out) >= want:
                    break
            return out

    async def search(
        self,
        query: str,
        *,
        kind: str | None = None,
        author: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """BM25 search over GlobalMemory entries with optional kind/author filtering."""
        async with self._lock:
            entries = await self._load_entries_locked()
            if not entries:
                return []
            tail_id = entries[-1].entry_id
            cache_key = (len(entries), tail_id, kind, author)
            if self._cached_bm25_key == cache_key and self._cached_bm25 is not None:
                filtered, bm25_idx = self._cached_bm25
            else:
                filtered = [
                    e
                    for e in entries
                    if (kind is None or e.kind == kind)
                    and (author is None or e.author == author)
                ]
                bm25_idx = BM25Index()
                for e in filtered:
                    dl, tf = self._entry_counted_tokens(e)
                    bm25_idx.add_counted(dl, tf)
                self._cached_bm25_key = cache_key
                self._cached_bm25 = (filtered, bm25_idx)

        if not filtered:
            return []
        hits = bm25_idx.top_k(query, limit=limit)
        return [
            {
                "entry_id": (entry := filtered[idx]).entry_id,
                "score": round(score, 4),
                "kind": entry.kind,
                "status": entry.status,
                "author": entry.author,
                "title": entry.title,
                "body": entry.body,
                "tags": list(entry.tags),
                "refs": list(entry.refs),
                "timestamp_utc": entry.timestamp_utc,
            }
            for idx, score in hits
        ]


class LocalMemory:
    """Private per-worker append-only scratchpad log (not visible to other workers)."""

    def __init__(self, fs: AsyncFS, worker_id: str) -> None:
        self._fs = fs
        self._lock = asyncio.Lock()
        safe_id = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in worker_id
        )
        self.worker_id = worker_id
        self.path = f"local_memory/{safe_id}.jsonl"

    async def append(
        self, *, round_index: int, note: str, extra: dict[str, Any] | None = None
    ) -> None:
        record: dict[str, Any] = {
            "timestamp_utc": _utc_now(),
            "worker_id": self.worker_id,
            "round": round_index,
            "note": note.strip(),
        }
        if extra:
            record["extra"] = extra
        line = json.dumps(record, ensure_ascii=False)
        async with self._lock:
            existing = await self._fs.read_text(self.path) or ""
            new_content = (
                f"{existing}{line}\n"
                if existing.endswith("\n") or not existing
                else f"{existing}\n{line}\n"
            )
            await self._fs.write_text(self.path, new_content)

    async def tail(self, limit: int = 8) -> list[dict[str, Any]]:
        raw = await self._fs.read_text(self.path)
        if not raw:
            return []
        rows: list[dict[str, Any]] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
        return rows[-max(1, limit) :]
