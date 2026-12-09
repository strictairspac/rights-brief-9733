from .clauses import Clause, EFFECT_ORDER, compact, criterion, day, revision
from .fuzzy import WorkCatalog


def candidate_results(query, records, policy, context=None):
    """Domain-level title candidate listing for abbreviation/misspelling search."""
    if not isinstance(query, dict):
        raise ValueError("candidate request must be an object")
    text = query.get("text", "")
    if not isinstance(text, str) or not text.strip() or len(text) > 200:
        raise ValueError("candidate text must be a short title of 1–200 characters")
    language = query.get("language")
    if language is not None:
        if not isinstance(language, str) or not language:
            raise ValueError("language must be a known distribution language")
        language = criterion(language, policy["languages"], "distribution language")
    limit = query.get("limit", 6)
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("limit must be an integer from 1 through 20")
    catalog = WorkCatalog.from_records(records, policy.get("languages"))
    candidates = catalog.search(text, language=language, limit=limit)
    return {"query": {"text": text, **({"language": language} if language else {})},
            "candidates": candidates, "count": len(candidates)}


def work_documents(records, key):
    """Legacy exact title/id/alias resolution (kept for direct callers)."""
    exact, abbreviations = [], []
    for row in records:
        if row.get("kind") != "contract":
            continue
        try:
            if key == compact(row.get("work")) or key == compact(row["id"]):
                exact.append(row)
            elif key in {compact(alias) for alias in row.get("aliases", [])}:
                abbreviations.append(row)
        except (ValueError, TypeError):
            continue
    return exact or abbreviations


def parse_clause_rows(rows, document, policy, scope):
    relevant, malformed = [], 0
    for row in rows:
        if row.get("kind") != "clause" or row.get("contract") != document["id"] or row.get("version") != document["revision"]:
            continue
        try:
            clause = Clause.parse(row, document, policy)
        except ValueError:
            malformed += 1
            continue
        specificity = clause.scope.specificity(*scope)
        if specificity is not None:
            relevant.append((specificity, clause))
    return relevant, malformed


def select_clauses(records, document, policy, scope):
    rows = [row for row in records if isinstance(row, dict) and row.get("kind") == "clause"]
    return parse_clause_rows(rows, document, policy, scope)


def evaluate(query, records, policy, context):
    key = compact(query.get("text", ""))
    if not key or not {"territory", "language", "format"} <= query.keys():
        return {"items": [], "status": "clarify", "required": ["text", "territory", "language", "format"]}
    territory = criterion(query["territory"], policy["countries"], "distribution territory")
    language = criterion(query["language"], policy["languages"], "distribution language")
    medium = policy["formats"][criterion(query["format"], policy["formats"], "distribution medium")]
    as_of = day(query.get("day", policy["date"]))
    scope = (territory, language, medium, as_of)
    citation = query.get("citation")
    if citation is not None and (not isinstance(citation, str) or len(citation) > 100):
        raise ValueError("invalid citation request")
    catalog = context.get("work_catalog") if isinstance(context, dict) else None
    if catalog is None:
        catalog = WorkCatalog.from_records(records, policy.get("languages"))
    document_entry, candidates, resolution = catalog.resolve(query.get("text", ""), language)
    if document_entry is None:
        if resolution == "ambiguous_work":
            return {"items": [], "status": "ambiguous_work", "candidates": candidates}
        return {"items": [], "status": "ask_for_title"}
    document = document_entry.record
    revision(document.get("revision"))
    if as_of < day(document.get("version_day")):
        return {"items": [], "status": "current_contract_not_yet_effective"}
    parsed_loader = context.get("parsed_clause_loader") if isinstance(context, dict) else None
    if parsed_loader is not None:
        cached_clauses, malformed = parsed_loader(document, policy)
        relevant = []
        for clause in cached_clauses:
            specificity = clause.scope.specificity(*scope)
            if specificity is not None:
                relevant.append((specificity, clause))
    else:
        clause_loader = context.get("clause_loader") if isinstance(context, dict) else None
        if clause_loader is not None:
            clause_rows = clause_loader(document) or []
            relevant, malformed = parse_clause_rows(clause_rows, document, policy, scope)
        else:
            relevant, malformed = select_clauses(records, document, policy, scope)
    if malformed:
        return {"items": [], "status": "require_contract_review"}
    if not relevant:
        return {"items": [], "status": "insufficient_disclosable_evidence"}
    winning_scope = max(scope_key for scope_key, _ in relevant)
    decisive = [row for scope_key, row in relevant if scope_key == winning_scope]
    precedence = max(EFFECT_ORDER[row.effect] for row in decisive)
    winners = [row for row in decisive if EFFECT_ORDER[row.effect] == precedence]
    role = context["role"]
    visible = [row for row in winners if role in row.summary_roles]
    if not visible:
        return {"items": [], "status": "insufficient_disclosable_evidence"}
    if citation is not None:
        visible = [row for row in visible if row.key == citation]
        if not visible:
            return {"items": [], "status": "citation_unavailable"}
    visible.sort(key=lambda row: (row.locator, row.key))
    citations = [row.evidence(role, document) for row in visible]
    effect = visible[0].effect
    summaries = list(dict.fromkeys(row.reason for row in visible))
    return {"items": citations, "status": {"allow": "allowed", "reserve": "reserved", "deny": "denied"}[effect],
            "scope": {"territory": territory, "language": language, "format": medium, "day": as_of},
            "work": document["work"], "answer": " ".join(summaries), "contract_revision": document["revision"]}
