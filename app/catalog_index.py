"""Process-wide, generation-pinned catalog snapshots.

A :class:`CatalogSnapshot` is built once per published generation and shared by
all query threads.  It keeps the compact work catalog (hundreds of contracts) and
the raw clause JSON bodies grouped by ``(contract id, revision)``; clause records
are parsed only for the single work a query resolves to.  This keeps a 100k-clause
catalog within the memory budget and makes the hot query path independent of the
full snapshot parse that the legacy per-request path performed.

Snapshots are immutable and keyed by ``(generation, checksum)``; the cache only
swaps in a new snapshot after a new ``live`` generation is committed, so a query
always reads one coherent publication and a failed publication leaves the old
snapshot in place.
"""

from __future__ import annotations

import threading
from typing import Any

from app.domain.clauses import Clause
from app.domain.fuzzy import WorkCatalog
from app.jsoncodec import load


class CatalogSnapshot:
    def __init__(self, db: Any, release: dict[str, Any]):
        self.generation = release["generation"]
        self.checksum = release["checksum"]
        self.revision = release["revision"]
        self.key = (self.generation, self.checksum)
        self.contract_records: list[dict[str, Any]] = []
        self.contracts_by_id: dict[Any, dict[str, Any]] = {}
        # (contract_id, contract_revision) -> raw canonical clause JSON strings
        self.clause_bodies: dict[tuple[Any, Any], list[str]] = {}
        # (contract_id, contract_revision, policy_revision) -> (parsed clauses, malformed)
        self._parse_cache: dict[tuple[Any, Any, Any], tuple[list[Clause], int]] = {}
        self._parse_locks: dict[tuple[Any, Any, Any], threading.Lock] = {}
        self._locks_guard = threading.Lock()
        clause_counts: dict[tuple[Any, Any], int] = {}
        clause_languages: dict[tuple[Any, Any], set[str]] = {}
        rows = db.execute(
            "SELECT document_id, body FROM release_documents WHERE generation=? ORDER BY document_id",
            (self.generation,),
        )
        for row in rows:
            raw = row["body"]
            try:
                record = load(raw)
            except Exception:
                # Every stored body is written by the application codec; a
                # corrupt row cannot participate in a coherent snapshot.
                continue
            if not isinstance(record, dict):
                continue
            kind = record.get("kind")
            if kind == "contract":
                self.contract_records.append(record)
            elif kind == "clause":
                key = (record.get("contract"), record.get("version"))
                self.clause_bodies.setdefault(key, []).append(raw)
                clause_counts[key] = clause_counts.get(key, 0) + 1
                language = record.get("language")
                if isinstance(language, str):
                    clause_languages.setdefault(key, set()).add(language)
        meta = {key: (clause_counts.get(key, 0), clause_languages.get(key, set()))
                for key in clause_counts}
        self.contracts_by_id = {record.get("id"): record for record in self.contract_records}
        self.work_catalog = WorkCatalog.from_contracts(self.contract_records, meta)

    def warm_clauses(self, policy: dict[str, Any]) -> None:
        """Eagerly parse every clause group of this pinned generation.

        Runs at seed/publication warm-up so the measured query path never pays
        first-parse cost for a contract.  Parsed Clause instances are immutable
        and shared by all query threads.
        """
        for (cid, rev), raws in self.clause_bodies.items():
            key = (cid, rev, self.revision)
            if key in self._parse_cache:
                continue
            document = self.contracts_by_id.get(cid) or {"id": cid}
            # Align the contract revision with the clause group so historical
            # revision groups validate against their own document view.
            view = {**document, "id": cid, "revision": rev}
            clauses: list[Clause] = []
            malformed = 0
            for raw in raws:
                try:
                    record = load(raw)
                    if not isinstance(record, dict):
                        raise ValueError("clause body is not an object")
                    clauses.append(Clause.parse(record, view, policy))
                except Exception:
                    # Malformed clauses are reported per resolved contract by the
                    # domain engine; warm-up must not abort snapshot creation.
                    malformed += 1
            self._parse_cache[key] = (clauses, malformed)

    def clause_rows(self, document: dict[str, Any]) -> list[dict[str, Any]]:
        """Parse the active-revision clause rows of one resolved contract."""
        raws = self.clause_bodies.get((document.get("id"), document.get("revision")), ())
        rows: list[dict[str, Any]] = []
        for raw in raws:
            try:
                record = load(raw)
            except Exception:
                continue
            if isinstance(record, dict):
                rows.append(record)
        return rows

    def parsed_clauses(self, document: dict[str, Any], policy: dict[str, Any]
                       ) -> tuple[list[Clause], int]:
        """Parse (once per immutable generation/policy) a contract's clauses.

        Returned Clause instances are frozen and safe to share across query
        threads; the malformed count is stable for the pinned publication.
        A per-contract lock coalesces concurrent first reads of the same work
        without serializing parsing of different contracts.
        """
        key = (document.get("id"), document.get("revision"), self.revision)
        cached = self._parse_cache.get(key)
        if cached is not None:
            return cached
        with self._locks_guard:
            lock = self._parse_locks.setdefault(key, threading.Lock())
        with lock:
            cached = self._parse_cache.get(key)
            if cached is not None:
                return cached
            clauses: list[Clause] = []
            malformed = 0
            for row in self.clause_rows(document):
                try:
                    clauses.append(Clause.parse(row, document, policy))
                except ValueError:
                    malformed += 1
            result = (clauses, malformed)
            self._parse_cache[key] = result
            return result


class CatalogCache:
    """Single-slot thread-safe cache of the latest published snapshot."""

    def __init__(self):
        self._lock = threading.Lock()
        self._snapshot: CatalogSnapshot | None = None

    def get(self, db: Any, release: dict[str, Any]) -> CatalogSnapshot:
        key = (release["generation"], release["checksum"])
        snapshot = self._snapshot
        if snapshot is not None and snapshot.key == key:
            return snapshot
        with self._lock:
            snapshot = self._snapshot
            if snapshot is not None and snapshot.key == key:
                return snapshot
            snapshot = CatalogSnapshot(db, release)
            self._snapshot = snapshot
            return snapshot

    def current(self) -> CatalogSnapshot | None:
        return self._snapshot
