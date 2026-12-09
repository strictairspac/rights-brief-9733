from app.domain.contracts import DEMOS
from app.domain.engine import evaluate
from app.domain.fuzzy import candidate_works
from app.errors import BusinessError, Missing
from app.jsoncodec import dump, object_value
from app.policies import get
from app.postings import lookup
from app.releases import active, checked_snapshot


def context_for(actor, current, query):
    context = {"actor": actor.name, "role": actor.role,
               "revision": current["revision"], "generation": current["generation"]}
    if "minute" in query:
        context["minute"] = query["minute"]
    return context


def execute(query, rows, policy, context):
    query = object_value(query, "query")
    if sum(len(str(key)) for key in query) > 1500 or len(dump(query).encode("utf-8")) > 16000:
        raise BusinessError("Query exceeds its size limit")
    try:
        result = object_value(evaluate(query, rows, policy, context), "result")
        items = result.get("items")
        if not isinstance(items, list) or any(not isinstance(item, dict) or
             not isinstance(item.get("id"), str) or not item["id"] for item in items):
            raise BusinessError("Invalid item list returned by search")
        dump(result)
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        raise BusinessError(str(error)[:300]) from error
    return result


def live_search(db, query, actor, cache=None):
    query = object_value(query, "query")
    current = active(db)
    if current is None:
        raise Missing("Publish a catalog before searching")
    policy = get(db, current["revision"])
    context = context_for(actor, current, query)
    label = query.get("text", "") or ""
    if cache is not None:
        # One immutable generation snapshot for the whole answer; the cache only
        # swaps after a committed publication, so concurrent readers never see a
        # half-published index and a failed publish keeps the previous snapshot.
        snapshot = cache.get(db, current)
        context["work_catalog"] = snapshot.work_catalog
        context["parsed_clause_loader"] = snapshot.parsed_clauses
        rows = snapshot.contract_records
    else:
        rows = [body for _, _, body in checked_snapshot(db, current)]
        if isinstance(label, str):
            context["lexical_ids"] = lookup(db, current["generation"], label)
    result = execute(query, rows, policy, context)
    return {**result, "generation": current["generation"], "revision": current["revision"],
            "snapshot": current["checksum"]}


def candidate_query(payload):
    """Accept both a bare query object and the ``{"query": {...}}`` envelope."""
    payload = object_value(payload, "candidate request")
    inner = payload.get("query")
    if isinstance(inner, dict):
        return inner
    return payload


def candidate_search(db, payload, actor, cache=None):
    query = candidate_query(payload)
    text = query.get("text", "")
    if not isinstance(text, str) or not text.strip() or len(text) > 200:
        raise BusinessError("candidate text must be a short title of 1–200 characters")
    language = query.get("language")
    if language is not None and (not isinstance(language, str) or not language):
        raise BusinessError("language must be a known distribution language")
    limit = query.get("limit", 6)
    if type(limit) is not int or not 1 <= limit <= 20:
        raise BusinessError("limit must be an integer from 1 through 20")
    current = active(db)
    if current is None:
        raise Missing("Publish a catalog before searching")
    policy = get(db, current["revision"])
    if language is not None and language not in policy["languages"]:
        raise BusinessError(f"unknown distribution language: {language}")
    if cache is not None:
        snapshot = cache.get(db, current)
        candidates = snapshot.work_catalog.search(text, language=language, limit=limit)
    else:
        rows = [body for _, _, body in checked_snapshot(db, current)]
        candidates = candidate_works(rows, text, language=language, limit=limit)
    return {"query": {"text": text, **({"language": language} if language else {})},
            "candidates": candidates, "count": len(candidates),
            "generation": current["generation"], "revision": current["revision"],
            "snapshot": current["checksum"]}


def validate_examples(rows, policy, actor, examples=None, current=None):
    current = current or {"revision": 0, "generation": 0}
    cases = examples if examples is not None else DEMOS
    if not isinstance(cases, (list, tuple)) or not 1 <= len(cases) <= 100:
        raise BusinessError("Supply 1–100 query examples")
    output = []
    for case in cases:
        if not isinstance(case, (list, tuple)) or len(case) != 2:
            raise BusinessError("Each example is [query, expected_top_id]")
        query, expected = case
        query = object_value(query, "example query")
        if expected is not None and not isinstance(expected, str):
            raise BusinessError("Expected item ID must be a string or null")
        result = execute(query, rows, policy, context_for(actor, current, query))
        actual = result["items"][0]["id"] if result["items"] else None
        output.append({"expected": expected, "actual": actual, "pass": actual == expected})
    return {"matched": sum(row["pass"] for row in output), "total": len(output), "cases": output}
