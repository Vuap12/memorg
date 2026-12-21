"""Erasure and retention for memorg's stores.

memorg writes a record to several places:

* its own row in one of the SQLite collections (``sessions``,
  ``conversations``, ``topics``, ``exchanges``, ``custom_memory``) and the
  matching FTS5 full-text index;
* embedded copies inside parent rows (a session row holds its
  conversations, a conversation row its topics, a topic row its exchanges);
* generic memory items that point at it through ``parent_id``;
* for exchanges, a row in the vector store's ``vector_metadata`` table
  (vector and text) and an entry in the USearch index file.

:class:`RetentionManager` removes a record and everything under it from all
of these. It is used by :meth:`memorg.MemorgSystem.forget_session`,
:meth:`~memorg.MemorgSystem.forget_conversation`,
:meth:`~memorg.MemorgSystem.forget_user` and
:meth:`~memorg.MemorgSystem.apply_retention`.

The operations are not transactional: run them while nothing else writes to
the same database.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Set

logger = logging.getLogger(__name__)

COLLECTIONS = ["sessions", "conversations", "topics", "exchanges", "custom_memory"]
# Keys under which a row embeds copies of its children.
_NESTED_KEYS = ("conversations", "topics", "exchanges")


@dataclass
class RetentionPolicy:
    """How long memory is kept.

    ``max_age`` is measured from the last activity of a record tree: the most
    recent ``created_at``/``updated_at`` of the top-level record (usually a
    session) and everything under it. A tree whose last activity is older than
    ``max_age`` is erased as a whole. Records with no timestamp are kept.

    The policy is applied when :meth:`memorg.MemorgSystem.apply_retention` is
    called; memorg does not run it in the background, so schedule that call
    (for example daily) in your application.
    """

    max_age: timedelta

    def __post_init__(self):
        if self.max_age <= timedelta(0):
            raise ValueError("max_age must be positive")


@dataclass
class ErasureReport:
    """What an erasure call removed, by collection."""

    deleted: Dict[str, List[str]] = field(default_factory=lambda: {c: [] for c in COLLECTIONS})
    vectors_removed: int = 0
    parents_updated: int = 0

    @property
    def total(self) -> int:
        return sum(len(ids) for ids in self.deleted.values())

    def merge(self, other: "ErasureReport") -> None:
        for collection, ids in other.deleted.items():
            self.deleted.setdefault(collection, []).extend(ids)
        self.vectors_removed += other.vectors_removed
        self.parents_updated += other.parents_updated


def _parse_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:  # memorg writes naive timestamps as UTC
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


class _Snapshot:
    """All rows of every collection, with the parent/child links between them."""

    def __init__(self, rows: Dict[str, Dict[str, Dict[str, Any]]]):
        self.rows = rows
        self.location: Dict[str, Set[str]] = {}
        for collection, by_id in rows.items():
            for row_id in by_id:
                self.location.setdefault(row_id, set()).add(collection)

        self.children: Dict[str, Set[str]] = {}
        for by_id in rows.values():
            for row_id, row in by_id.items():
                self._add_nested(row_id, row)
                parent = row.get("parent_id")
                if parent:
                    self.children.setdefault(parent, set()).add(row_id)

    def _add_nested(self, parent_id: str, node: Dict[str, Any]) -> None:
        for key in _NESTED_KEYS:
            for child in node.get(key) or []:
                if isinstance(child, dict) and child.get("id"):
                    self.children.setdefault(parent_id, set()).add(child["id"])
                    self._add_nested(child["id"], child)

    def subtree(self, roots: Iterable[str]) -> Set[str]:
        seen: Set[str] = set()
        stack = list(roots)
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(self.children.get(node, ()))
        return seen

    def roots(self) -> Set[str]:
        all_children = set().union(*self.children.values()) if self.children else set()
        return set(self.location) - all_children

    def last_activity(self, ids: Iterable[str]) -> Optional[datetime]:
        latest: Optional[datetime] = None
        for row_id in ids:
            for collection in self.location.get(row_id, ()):
                row = self.rows[collection][row_id]
                for key in ("created_at", "updated_at"):
                    ts = _parse_time(row.get(key))
                    if ts is not None and (latest is None or ts > latest):
                        latest = ts
        return latest


def _scrub(node: Dict[str, Any], doomed: Set[str]) -> bool:
    """Remove embedded children whose id is in ``doomed``; return True if changed."""
    changed = False
    for key in _NESTED_KEYS:
        children = node.get(key)
        if not isinstance(children, list):
            continue
        kept = []
        for child in children:
            if isinstance(child, dict) and child.get("id") in doomed:
                changed = True
                continue
            if isinstance(child, dict) and _scrub(child, doomed):
                changed = True
            kept.append(child)
        node[key] = kept
    return changed


class RetentionManager:
    """Deletes record trees from the storage adapter and the vector store."""

    def __init__(self, storage: Any, vector_store: Any):
        self.storage = storage
        self.vector_store = vector_store

    async def _snapshot(self) -> _Snapshot:
        rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for collection in COLLECTIONS:
            rows[collection] = {}
            for row in await self.storage.query(collection, {}):
                if isinstance(row, dict) and row.get("id"):
                    rows[collection][row["id"]] = row
        return _Snapshot(rows)

    async def forget(self, root_ids: Iterable[str], *, vacuum: bool = True) -> ErasureReport:
        """Erase the given records and everything under them."""
        snapshot = await self._snapshot()
        return await self._erase(snapshot, snapshot.subtree(root_ids), vacuum=vacuum)

    async def forget_user(self, user_id: str, *, vacuum: bool = True) -> ErasureReport:
        """Erase every session whose ``user_id`` matches, with all its contents."""
        snapshot = await self._snapshot()
        roots = [
            sid for sid, row in snapshot.rows["sessions"].items() if row.get("user_id") == user_id
        ]
        return await self._erase(snapshot, snapshot.subtree(roots), vacuum=vacuum)

    async def apply_policy(
        self,
        policy: RetentionPolicy,
        *,
        now: Optional[datetime] = None,
        vacuum: bool = True,
    ) -> ErasureReport:
        """Erase every top-level record tree with no activity within ``policy.max_age``."""
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        cutoff = now - policy.max_age
        snapshot = await self._snapshot()
        doomed: Set[str] = set()
        for root in snapshot.roots():
            tree = snapshot.subtree([root])
            last = snapshot.last_activity(tree)
            if last is not None and last < cutoff:
                doomed |= tree
        return await self._erase(snapshot, doomed, vacuum=vacuum)

    async def _erase(self, snapshot: _Snapshot, doomed: Set[str], *, vacuum: bool) -> ErasureReport:
        report = ErasureReport()
        if not doomed:
            return report

        for row_id in sorted(doomed):
            for collection in sorted(snapshot.location.get(row_id, ())):
                await self.storage.delete(collection, row_id)
                report.deleted[collection].append(row_id)

        # Remove embedded copies from the rows that survive.
        for collection, by_id in snapshot.rows.items():
            for row_id, row in by_id.items():
                if row_id in doomed:
                    continue
                if _scrub(row, doomed):
                    await self.storage.write(collection, row_id, row)
                    report.parents_updated += 1

        report.vectors_removed = await self._purge_vectors(doomed)

        if vacuum:
            await self._vacuum()

        logger.info(
            "Erased %d records and %d vectors", report.total, report.vectors_removed
        )
        return report

    async def _purge_vectors(self, ids: Set[str]) -> int:
        purge = getattr(self.vector_store, "purge_vectors", None)
        if purge is not None:
            return await purge(ids)
        # Fallback for vector stores that only implement the soft-delete
        # protocol: hide the entries, but the store may still hold the data.
        logger.warning(
            "%s has no purge_vectors(); vectors were soft-deleted only and may "
            "remain on disk",
            type(self.vector_store).__name__,
        )
        for vid in ids:
            await self.vector_store.delete_vector(vid)
        return 0

    async def _vacuum(self) -> None:
        paths = set()
        for store in (self.storage, self.vector_store):
            vacuum = getattr(store, "vacuum", None)
            path = getattr(store, "db_path", None)
            if vacuum is None or (path is not None and path in paths):
                continue
            await vacuum()
            if path is not None:
                paths.add(path)


__all__ = ["RetentionPolicy", "ErasureReport", "RetentionManager"]
