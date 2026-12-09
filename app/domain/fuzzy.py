"""Title-centric candidate search with abbreviation and misspelling tolerance.

The search unit is a *signed work* (a ``kind == "contract"`` record that carries
title/alias surfaces).  Clause records are never fuzzy-scanned here, so the cost
of candidate retrieval scales with the number of works (the 300-book scenario),
not with the number of clauses (100,000).

Ranking is field-aware: exact title/alias matches and tolerant title matches are
always ahead of contracts whose body merely mentions the title.  Works that share
a title but declare (or carry clauses in) different languages stay separate
candidates and can be disambiguated by the query language.

Surface normalization and tokenization are precomputed once when a generation
catalog is built, and rank results are memoized per query text, so the 32-query
hot path does not repeat the fuzzy scan.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import re
import threading
import unicodedata
from typing import Any, Iterable, Sequence

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
LATIN_WORD = re.compile(r"^[a-z0-9]+$")
CJK_RANGES = (
    (0x3400, 0x4DBF),   # Extension A
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0xF900, 0xFAFF),   # Compatibility Ideographs
    (0x20000, 0x2A6DF), # Extension B
)

# Lower rank value wins.
TIER_EXACT = 0        # normalized whole title equals the query
TIER_ALIAS = 1        # normalized whole alias / contract id equals the query
TIER_ABBREV = 2       # short form: leading words, prefixes, initialism, CJK substring
TIER_FUZZY = 3        # misspelling tolerated by edit distance
TIER_BODY = 4         # only a body field mentions the title

TIER_NAME = {
    TIER_EXACT: "exact",
    TIER_ALIAS: "alias_exact",
    TIER_ABBREV: "abbreviation",
    TIER_FUZZY: "fuzzy",
    TIER_BODY: "body",
}
TIER_RANK = {name: tier for tier, name in TIER_NAME.items()}

DEFAULT_LIMIT = 6
MAX_LIMIT = 20
RANK_CACHE_SIZE = 256


def is_cjk(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in CJK_RANGES)


def normalize(value: Any) -> str:
    """NFKC + casefold + punctuation removal, words joined by single spaces."""
    if not isinstance(value, str):
        return ""
    folded = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(WORD_RE.findall(folded))


def units(value: Any) -> list[str]:
    """Match units: Latin/digit words stay whole; CJK runs become characters."""
    if not isinstance(value, str):
        return []
    folded = unicodedata.normalize("NFKC", value).casefold()
    result: list[str] = []
    for word in WORD_RE.findall(folded):
        if any(is_cjk(ch) for ch in word):
            result.extend(ch for ch in word if is_cjk(ch) or ch.isalnum())
        else:
            result.append(word[:60])
    return result


def edit_distance(a: str, b: str, cap: int = 2) -> int:
    """Damerau-Levenshtein (adjacent transpositions cost one), capped at cap+1."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap + 1
    if la == 0:
        return min(lb, cap + 1)
    if lb == 0:
        return min(la, cap + 1)
    prev2: list[int] | None = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        row_best = cur[0]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            best = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                if prev2 is not None:
                    best = min(best, prev2[j - 2] + 1)
            cur[j] = best
            if best < row_best:
                row_best = best
        if row_best > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[lb]


def _pair_score(query_unit: str, title_unit: str) -> tuple[float, bool, str]:
    """Return (similarity, accepted, kind-hint) for one aligned unit pair."""
    if query_unit == title_unit:
        return 1.0, True, "exact"
    if LATIN_WORD.fullmatch(query_unit) and LATIN_WORD.fullmatch(title_unit):
        if len(query_unit) >= 2 and title_unit.startswith(query_unit):
            return 0.82 + 0.18 * len(query_unit) / max(len(title_unit), 1), True, "prefix"
        if abs(len(query_unit) - len(title_unit)) <= 2:
            tolerance = 1 if len(query_unit) <= 4 else 2
            distance = edit_distance(query_unit, title_unit, cap=max(2, tolerance))
            if distance <= tolerance and distance <= 2:
                similarity = 1.0 - distance / max(len(query_unit), len(title_unit))
                if similarity >= 0.7:
                    return round(similarity, 4), True, "fuzzy"
        return 0.0, False, ""
    # CJK units are individual characters after tokenization; only equality is a
    # valid pair (distinct characters must not count as a one-edit match).
    return 0.0, False, ""


def _align(query_units: Sequence[str], title_units: Sequence[str]
           ) -> tuple[list[tuple[int, int, float, str]], float] | None:
    """Order-preserving alignment of every query unit to distinct title units.

    Title units may be skipped (subtitles, edition words).  Returns the paired
    matches and the mean pair similarity, or None when no valid alignment exists.
    """
    qn, tn = len(query_units), len(title_units)
    if qn == 0 or tn == 0 or qn > tn:
        return None
    neg = -1.0
    dp = [[neg] * (tn + 1) for _ in range(qn + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (tn + 1) for _ in range(qn + 1)]
    dp[0] = [0.0] * (tn + 1)
    for i in range(1, qn + 1):
        for j in range(1, tn + 1):
            best_score = dp[i][j - 1]  # skip title unit j-1
            best_back = (i, j - 1)
            score, accepted, _hint = _pair_score(query_units[i - 1], title_units[j - 1])
            if accepted and dp[i - 1][j - 1] != neg:
                candidate = dp[i - 1][j - 1] + score
                if candidate > best_score:
                    best_score = candidate
                    best_back = (i - 1, j - 1)
            dp[i][j] = best_score
            back[i][j] = best_back
    if dp[qn][tn] <= neg:
        return None
    pairs: list[tuple[int, int, float, str]] = []
    i, j = qn, tn
    while i > 0 and j > 0:
        prev_i, prev_j = back[i][j]
        if prev_i == i - 1 and prev_j == j - 1:
            score, accepted, hint = _pair_score(query_units[i - 1], title_units[j - 1])
            if accepted:
                pairs.append((i - 1, j - 1, score, hint))
        i, j = prev_i, prev_j
    pairs.reverse()
    if len(pairs) != qn:
        return None
    mean = sum(p[2] for p in pairs) / qn
    return pairs, round(mean, 4)


@dataclass(frozen=True)
class SurfaceSpec:
    role: str
    text: str
    compact: str
    token_units: tuple[str, ...]
    initials: str


@dataclass(frozen=True)
class SurfaceHit:
    tier: int
    kind: str
    score: float
    role: str
    surface: str


def hit_bucket(hit: SurfaceHit) -> int:
    """Canonical ordering for selecting/ranking the best hit of an entry.

    Exact work/id titles first, then exact aliases, then tolerant matches on the
    canonical work title before tolerant matches on aliases; body mentions last.
    This keeps a misspelling of the book's own title ahead of a stronger prefix
    match on a foreign-language alias of a same-titled sibling work.
    """
    canonical = hit.role in {"work", "id"}
    if hit.tier == TIER_EXACT:
        return 0
    if hit.tier == TIER_ALIAS:
        return 1
    if hit.tier == TIER_ABBREV:
        return 2 if canonical else 4
    if hit.tier == TIER_FUZZY:
        return 3 if canonical else 5
    return 6  # TIER_BODY


def build_surface(role: str, text: Any) -> SurfaceSpec | None:
    if not isinstance(text, str) or not text.strip():
        return None
    compact = normalize(text)
    if not compact:
        return None
    token_units = tuple(units(text))
    initials = "".join(u[0] for u in token_units if LATIN_WORD.fullmatch(u))
    return SurfaceSpec(role, text, compact, token_units, initials)


def match_spec(text: Any, spec: SurfaceSpec) -> SurfaceHit | None:
    """Match a raw query against a precomputed surface specification."""
    q_compact = normalize(text)
    if not q_compact:
        return None
    if q_compact == spec.compact:
        if spec.role in {"work", "id"}:
            return SurfaceHit(TIER_EXACT, "exact", 1.0, spec.role, spec.text)
        return SurfaceHit(TIER_ALIAS, "alias_exact", 1.0, spec.role, spec.text)
    q_units = tuple(units(text))
    if not q_units:
        return None
    # Initialism / abbreviation by leading letters: "ML" -> "Maple Letter".
    if (len(q_units) == 1 and LATIN_WORD.fullmatch(q_units[0])
            and 2 <= len(spec.token_units) <= 8 and len(spec.initials) >= 2
            and q_units[0] == spec.initials):
        return SurfaceHit(TIER_ABBREV, "initialism", 0.93, spec.role, spec.text)
    aligned = _align(q_units, spec.token_units)
    if aligned is None:
        return None
    pairs, mean_similarity = aligned
    hints = {p[3] for p in pairs}
    if hints <= {"exact", "prefix"}:
        score = round(0.88 + 0.12 * mean_similarity, 4)
        return SurfaceHit(TIER_ABBREV, "abbreviation", min(score, 0.99), spec.role, spec.text)
    score = round(0.72 + 0.26 * mean_similarity, 4)
    return SurfaceHit(TIER_FUZZY, "fuzzy", min(score, 0.99), spec.role, spec.text)


def match_surface(text: Any, surface: Any, role: str = "work") -> SurfaceHit | None:
    """Match one query text against one title/alias/id surface (uncached)."""
    spec = build_surface(role, surface)
    return match_spec(text, spec) if spec is not None else None


def body_mention(text: Any, body: Any) -> SurfaceHit | None:
    """Low-rank hit for a body field that merely mentions the title."""
    q_compact = normalize(text)
    if not q_compact or not isinstance(body, str) or not body.strip():
        return None
    body_compact = normalize(body)
    if q_compact and q_compact in body_compact:
        # Exact title string occurring inside a long body.
        return SurfaceHit(TIER_BODY, "body", 0.45, "body", body[:80])
    q_units = set(units(text))
    if not q_units:
        return None
    body_units = set(units(body))
    overlap = len(q_units & body_units) / len(q_units)
    if overlap >= 1.0:
        return SurfaceHit(TIER_BODY, "body", round(0.3 + 0.15 * overlap, 4), "body", body[:80])
    return None


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, str)]
    return []


@dataclass(frozen=True)
class WorkEntry:
    record: dict[str, Any]
    cid: str
    work: str
    specs: tuple[SurfaceSpec, ...]
    declared_language: str | None
    languages: frozenset[str]
    revision: int | None
    signed: bool

    def candidate(self, hit: SurfaceHit) -> dict[str, Any]:
        return {
            "contract": self.cid,
            "work": self.work,
            "language": self.declared_language or (
                next(iter(sorted(self.languages))) if len(self.languages) == 1 else None),
            "languages": sorted(self.languages),
            "revision": self.revision,
            "signed": self.signed,
            "match": hit.kind,
            "match_role": hit.role,
            "score": hit.score,
            "aliases": [spec.text for spec in self.specs if spec.role == "alias"],
        }


class WorkCatalog:
    """Indexed view over contract records plus clause linkage metadata."""

    def __init__(self, entries: Sequence[WorkEntry]):
        self.entries = tuple(entries)
        self.by_id = {entry.cid: entry for entry in self.entries}
        self._rank_cache: "OrderedDict[tuple[str, str], tuple[dict[str, Any], ...]]" = OrderedDict()
        self._cache_lock = threading.Lock()

    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]],
                     languages: Iterable[str] | None = None) -> "WorkCatalog":
        language_choices = set(languages) if languages else None
        clause_counts: dict[tuple[Any, Any], int] = {}
        clause_languages: dict[tuple[Any, Any], set[str]] = {}
        for row in records:
            if not isinstance(row, dict):
                continue
            if row.get("kind") == "clause":
                key = (row.get("contract"), row.get("version"))
                clause_counts[key] = clause_counts.get(key, 0) + 1
                lang = row.get("language")
                if isinstance(lang, str) and (language_choices is None or lang in language_choices):
                    clause_languages.setdefault(key, set()).add(lang)
        entries: list[WorkEntry] = []
        for row in records:
            if isinstance(row, dict) and row.get("kind") == "contract":
                entries.append(cls._entry(row, clause_counts, clause_languages))
        return cls(entries)

    @classmethod
    def from_contracts(cls, contract_rows: Iterable[dict[str, Any]],
                       clause_meta: dict[tuple[Any, Any], tuple[int, set[str]]] | None = None
                       ) -> "WorkCatalog":
        """Build from contract rows plus ``(contract, version) -> (count, langs)``."""
        clause_meta = clause_meta or {}
        counts = {key: value[0] for key, value in clause_meta.items()}
        langs = {key: set(value[1]) for key, value in clause_meta.items()}
        entries = [cls._entry(row, counts, langs) for row in contract_rows
                   if isinstance(row, dict) and row.get("kind") == "contract"]
        return cls(entries)

    @staticmethod
    def _entry(row: dict[str, Any],
               clause_counts: dict[tuple[Any, Any], int],
               clause_languages: dict[tuple[Any, Any], set[str]]) -> WorkEntry:
        cid = str(row.get("id") or row.get("work") or "")
        work = str(row.get("work") or row.get("title") or row.get("name") or cid)
        specs: list[SurfaceSpec] = []
        seen: set[str] = set()

        def add(role: str, text: Any) -> None:
            spec = build_surface(role, text)
            if spec is not None and spec.text not in seen:
                seen.add(spec.text)
                specs.append(spec)

        add("work", row.get("work"))
        add("work", row.get("title"))
        add("work", row.get("name"))
        for alias in _string_list(row.get("aliases")):
            add("alias", alias)
        add("id", row.get("id"))

        revision = row.get("revision")
        revision = revision if type(revision) is int else None
        declared = row.get("language")
        declared = declared if isinstance(declared, str) else None
        languages: set[str] = set()
        if declared:
            languages.add(declared)
        for lang in _string_list(row.get("languages")):
            languages.add(lang)
        if revision is not None:
            languages |= clause_languages.get((cid, revision), set())
        languages |= {lang for (contract, _rev), found in clause_languages.items()
                      if contract == cid for lang in found}
        active_count = clause_counts.get((cid, revision), 0) if revision is not None else 0
        signed = active_count > 0 or any(contract == cid for contract, _rev in clause_counts)
        return WorkEntry(row, cid, work, tuple(specs), declared, frozenset(languages),
                         revision, bool(signed))

    def _ranked_hits(self, text: Any, *, language: str | None = None,
                     include_body: bool = True) -> list[tuple[WorkEntry, SurfaceHit]]:
        hits: list[tuple[WorkEntry, SurfaceHit]] = []
        for entry in self.entries:
            best: SurfaceHit | None = None
            for spec in entry.specs:
                hit = match_spec(text, spec)
                if hit is not None and (
                        best is None or (hit_bucket(hit), -hit.score)
                        < (hit_bucket(best), -best.score)):
                    best = hit
            if include_body and (best is None or best.tier > TIER_FUZZY):
                body_hit = self._body_hit(entry, text)
                if body_hit is not None and (best is None or (
                        hit_bucket(body_hit), -body_hit.score)
                        < (hit_bucket(best), -best.score)):
                    best = body_hit
            if best is not None:
                hits.append((entry, best))
        hits.sort(key=lambda item: self._rank_key(item, language))
        return hits

    def _ranked_candidates(self, text: Any, language: str | None) -> tuple[dict[str, Any], ...]:
        key = (text if isinstance(text, str) else str(text), language or "")
        cached = self._rank_cache.get(key)
        if cached is not None:
            return cached
        with self._cache_lock:
            cached = self._rank_cache.get(key)
            if cached is not None:
                return cached
            hits = self._ranked_hits(text, language=language, include_body=True)
            ranked = tuple(entry.candidate(hit) for entry, hit in hits)
            self._rank_cache[key] = ranked
            self._rank_cache.move_to_end(key)
            while len(self._rank_cache) > RANK_CACHE_SIZE:
                self._rank_cache.popitem(last=False)
            return ranked

    def search(self, text: Any, *, language: str | None = None, limit: int = DEFAULT_LIMIT,
               include_body: bool = True) -> list[dict[str, Any]]:
        """Return ranked candidate works (at most ``limit``)."""
        limit = max(1, min(int(limit or DEFAULT_LIMIT), MAX_LIMIT))
        if include_body:
            ranked = self._ranked_candidates(text, language)
        else:
            hits = self._ranked_hits(text, language=language, include_body=False)
            ranked = tuple(entry.candidate(hit) for entry, hit in hits)
        return list(ranked[:limit])

    @staticmethod
    def _body_hit(entry: WorkEntry, text: Any) -> SurfaceHit | None:
        record = entry.record
        fields = ("text", "body", "content", "summary", "public_reason", "description", "note")
        best: SurfaceHit | None = None
        for key in fields:
            for value in _string_list(record.get(key)):
                hit = body_mention(text, value)
                if hit is not None and (best is None or hit.score > best.score):
                    best = hit
        return best

    @staticmethod
    def _rank_key(item: tuple[WorkEntry, SurfaceHit], language: str | None):
        entry, hit = item
        bucket = hit_bucket(hit)
        signed_boost = 0 if entry.signed else 1
        if language:
            # A query in a known language ranks that edition's works ahead of
            # language-unknown duplicates and foreign-language twins, even when a
            # foreign alias has a slightly stronger surface typo match.
            if language in entry.languages:
                language_group = 0
            elif entry.languages:
                language_group = 2  # positive signal for another language
            else:
                language_group = 1  # no language signal: keep eligible
            return (language_group, bucket, signed_boost, -hit.score,
                    entry.work.casefold(), entry.cid)
        return (bucket, signed_boost, -hit.score, entry.work.casefold(), entry.cid)

    def _work_surface_hits(self, text: Any) -> list[tuple[WorkEntry, SurfaceHit]]:
        """Best work/id-title match per entry, independent of aliases/body."""
        hits: list[tuple[WorkEntry, SurfaceHit]] = []
        for entry in self.entries:
            best: SurfaceHit | None = None
            for spec in entry.specs:
                if spec.role not in {"work", "id"}:
                    continue
                hit = match_spec(text, spec)
                if hit is not None and (best is None or (hit.tier, -hit.score) < (best.tier, -best.score)):
                    best = hit
            if best is not None:
                hits.append((entry, best))
        return hits

    def resolve(self, text: Any, language: str | None = None
                ) -> tuple[WorkEntry | None, list[dict[str, Any]], str]:
        """Resolve a query to one work.

        Returns ``(entry, candidates, status)`` where status is ``"resolved"``,
        ``"ambiguous_work"`` or ``"ask_for_title"``.

        With a query language, canonical work-title matches are split by language
        signal: one query-language contract against positive other-language twins
        is selected (same title, different languages -> separate answers).  A
        query-language match beside a language-undocumented same-title duplicate
        stays ambiguous, preserving duplicate-work review.
        """
        candidates = list(self._ranked_candidates(text, None))
        structured = [c for c in candidates if c["match"] != "body"]
        if not structured:
            return None, candidates[:DEFAULT_LIMIT], "ask_for_title"

        if language:
            work_hits = self._work_surface_hits(text)
            if work_hits:
                best_tier = min(hit.tier for _, hit in work_hits)
                frontier = [(entry, hit) for entry, hit in work_hits if hit.tier == best_tier]
                positive = [(e, h) for e, h in frontier if language in e.languages]
                other_language = [(e, h) for e, h in frontier
                                  if e.languages and language not in e.languages]
                unknown = [(e, h) for e, h in frontier if not e.languages]
                public = [e.candidate(h) for e, h in frontier][:DEFAULT_LIMIT]
                if positive:
                    if len(positive) == 1 and (other_language or not unknown):
                        return positive[0][0], public, "resolved"
                    return None, public, "ambiguous_work"

        # No usable language split: fall back to the strongest structured surface.
        best_tier = min(TIER_RANK[c["match"]] for c in structured)
        top = [c for c in structured if TIER_RANK[c["match"]] == best_tier]
        if len(top) == 1:
            entry = self.by_id.get(top[0]["contract"])
            if entry is not None:
                return entry, top[:DEFAULT_LIMIT], "resolved"
        return None, top[:DEFAULT_LIMIT], "ambiguous_work"


def candidate_works(records: Iterable[dict[str, Any]], text: Any, *,
                    language: str | None = None, limit: int = DEFAULT_LIMIT
                    ) -> list[dict[str, Any]]:
    """Convenience entry point: rank candidate works from raw record rows."""
    catalog = WorkCatalog.from_records(records)
    return catalog.search(text, language=language, limit=limit)


def resolve_work(records: Iterable[dict[str, Any]], text: Any,
                 language: str | None = None) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
    """Convenience entry point returning the resolved contract record."""
    catalog = WorkCatalog.from_records(records)
    entry, candidates, status = catalog.resolve(text, language)
    return (entry.record if entry is not None else None), candidates, status
