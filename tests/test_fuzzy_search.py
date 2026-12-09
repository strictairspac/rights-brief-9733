"""Acceptance tests for abbreviation/misspelling title search at scale.

Covers the task brief:
- abbreviations and misspellings reach works that have signed clause records;
- a long body-mentioning contract never outranks the titled signed work;
- identical titles in different languages are answered separately;
- candidate lists cap at six and survive expansion to hundreds of works;
- query threads see one coherent generation while a publication is in flight,
  and a failed publication leaves the previous answer in place.
"""

import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Thread

from app.access import Actor
from app.domain.contracts import ALL, POLICY
from app.domain.engine import evaluate
from app.domain.fuzzy import WorkCatalog, candidate_works, resolve_work
from app.errors import Conflict
from tests.support import CatalogCase, PUBLISHER, VIEWER


VIEWER_CTX = {"actor": "distribution-ai", "role": "viewer", "generation": 1}
PRIMARY = {"text": "Maple Letter", "territory": "CA", "language": "en",
           "format": "audiobook", "day": 90}

VIEW_TOKEN = "fuzzy-viewer-token-is-local-only-0001"
EDIT_TOKEN = "fuzzy-editor-token-is-local-only-0002"
PUBLISH_TOKEN = "fuzzy-publisher-token-is-local-only-0003"


def contract(cid, work, *, language=None, aliases=(), revision=1, version_day=12, **extra):
    row = {"id": cid, "kind": "contract", "work": work, "revision": revision,
           "version_day": version_day}
    if language is not None:
        row["language"] = language
    if aliases:
        row["aliases"] = list(aliases)
    row.update(extra)
    return row


def clause(cid, key, *, territory="CA", language="en", fmt="audio", effect="allow",
           locator="B.2", start=12, end=365, summary_roles=ALL, quote_roles=ALL,
           reason="The signed schedule grants the stated right.",
           excerpt="Signed licence clause covering the named scope."):
    return {"id": key, "kind": "clause", "contract": cid, "version": 1,
            "language": language, "format": fmt, "territory": territory,
            "from_day": start, "until_day": end, "effect": effect, "locator": locator,
            "summary_roles": summary_roles, "quote_roles": quote_roles,
            "public_reason": reason, "excerpt": excerpt}


def build_corpus(extra_distractors=297):
    """Three special works plus enough ordinary works to reach 300 contracts."""
    records = [
        contract("DOC-MAP", "Maple Letter", language="en",
                 aliases=["Maple Letters", "枫信"]),
        clause("DOC-MAP", "DOC-MAP:v1:canada", territory="CA", language="en",
               fmt="audio", effect="allow", locator="B.2", quote_roles=["publisher"],
               reason="The Canadian audio schedule applies within the listed term.",
               excerpt="Annex B includes Canada for the English audio edition."),
        clause("DOC-MAP", "DOC-MAP:v1:world", territory="WORLD", language="en",
               fmt="audio", effect="allow", locator="3.1",
               reason="The English audio edition applies worldwide subject to annexes.",
               excerpt="A licence for the English audio edition applies worldwide."),
        contract("DOC-MAP-FR", "Maple Letter", language="fr",
                 aliases=["Maple Lettres", "枫信法语版"]),
        clause("DOC-MAP-FR", "DOC-MAP-FR:v1:fr", territory="FR", language="fr",
               fmt="audio", effect="reserve", locator="B.3",
               reason="La reservation francaise s'applique a cette demande.",
               excerpt="Le marche francais est reserve au partenaire."),
        contract("DOC-LONG", "Omnibus Master Agreement", language="en",
                 text=("The Omnibus Master Agreement recites many works, including "
                       "Maple Letter, Maple Letters and the typo Maple Leter, at length. ") * 60),
        clause("DOC-LONG", "DOC-LONG:v1:main", territory="WORLD", language="en",
               fmt="audio", effect="allow", locator="1.1"),
    ]
    for i in range(extra_distractors):
        cid = f"DOC-W{i:03d}"
        records.append(contract(cid, f"Benchmark Work {i:03d}",
                                language=["en", "fr", "zh"][i % 3],
                                aliases=[f"BW {i:03d}"], version_day=10))
        records.append(clause(cid, f"{cid}:v1:c1", territory=["CA", "FR", "US"][i % 3],
                             language=["en", "fr", "zh"][i % 3],
                             fmt=["audio", "print", "ebook"][i % 3],
                             locator=f"{(i % 9) + 1}.1"))
    return records


class FuzzyTitleTests(unittest.TestCase):
    def setUp(self):
        self.records = build_corpus()

    def test_abbreviation_and_misspellings_find_signed_target(self):
        for text in ("Maple", "Maple Letters", "Maple Leter", "Maple Lettr",
                     "Maple Lettter", "ML", "枫信"):
            with self.subTest(text=text):
                candidates = candidate_works(self.records, text, language="en", limit=6)
                ids = [c["contract"] for c in candidates]
                self.assertIn("DOC-MAP", ids, text)
                self.assertEqual(ids[0], "DOC-MAP", text)
                target = next(c for c in candidates if c["contract"] == "DOC-MAP")
                self.assertTrue(target["signed"])
                self.assertIn(target["match"], {"exact", "alias_exact", "abbreviation",
                                                "initialism", "fuzzy"})

    def test_same_title_different_languages_are_separate_candidates(self):
        candidates = candidate_works(self.records, "Maple Letter", limit=6)
        maple = [c for c in candidates if c["work"] == "Maple Letter"]
        by_id = {c["contract"]: c for c in maple}
        self.assertEqual(set(by_id), {"DOC-MAP", "DOC-MAP-FR"})
        self.assertIn("en", by_id["DOC-MAP"]["languages"])
        self.assertIn("fr", by_id["DOC-MAP-FR"]["languages"])
        en_entry, _, en_status = resolve_work(self.records, "Maple Leter", "en")
        fr_entry, _, fr_status = resolve_work(self.records, "Maple Leter", "fr")
        self.assertEqual(en_status, "resolved")
        self.assertEqual(fr_status, "resolved")
        self.assertEqual(en_entry["id"], "DOC-MAP")
        self.assertEqual(fr_entry["id"], "DOC-MAP-FR")

    def test_body_mentioning_long_contract_cannot_displace_titled_work(self):
        candidates = candidate_works(self.records, "Maple Leter", limit=6)
        ranks = {c["contract"]: i for i, c in enumerate(candidates)}
        self.assertEqual(candidates[0]["contract"], "DOC-MAP")
        long_hit = next(c for c in candidates if c["contract"] == "DOC-LONG")
        self.assertEqual(long_hit["match"], "body")
        self.assertGreater(ranks["DOC-LONG"], ranks["DOC-MAP"])
        entry, _, status = resolve_work(self.records, "Maple Leter", "en")
        self.assertEqual(status, "resolved")
        self.assertEqual(entry["id"], "DOC-MAP")

    def test_candidate_list_caps_at_six_and_six_matches_all_return(self):
        small = []
        for i in range(6):
            cid = f"DOC-Z{i}"
            small.append(contract(cid, f"Zephyr Volume {i}", language="en"))
            small.append(clause(cid, f"{cid}:v1:1", locator="1.1"))
        six = candidate_works(small, "Zephyr", limit=6)
        self.assertEqual(len(six), 6)
        self.assertEqual({c["contract"] for c in six}, {f"DOC-Z{i}" for i in range(6)})
        capped = candidate_works(self.records, "Benchmark", limit=6)
        self.assertLessEqual(len(capped), 6)
        self.assertEqual(len(candidate_works(small, "Zephyr", limit=20)), 6)

    def test_candidates_survive_expansion_to_three_hundred_works(self):
        self.assertEqual(sum(1 for r in self.records if r.get("kind") == "contract"), 300)
        for text in ("Maple", "Maple Leter", "Maple Lettr"):
            with self.subTest(text=text):
                candidates = candidate_works(self.records, text, language="en", limit=6)
                self.assertTrue(candidates)
                self.assertEqual(candidates[0]["contract"], "DOC-MAP")
                unbiased = candidate_works(self.records, text, limit=6)
                self.assertIn("DOC-MAP", [c["contract"] for c in unbiased])

    def test_unknown_language_duplicate_title_stays_ambiguous(self):
        bare = [
            contract("DOC-DUP-A", "Shared Title"),
            contract("DOC-DUP-B", "Shared Title"),
        ]
        entry, candidates, status = resolve_work(bare, "Shared Title", "en")
        self.assertIsNone(entry)
        self.assertEqual(status, "ambiguous_work")
        self.assertEqual({c["contract"] for c in candidates}, {"DOC-DUP-A", "DOC-DUP-B"})

    def test_evaluate_answers_typo_query_with_signed_clause(self):
        result = evaluate({**PRIMARY, "text": "Maple Leter"}, self.records, POLICY, VIEWER_CTX)
        self.assertEqual(result["status"], "allowed")
        self.assertEqual(result["work"], "Maple Letter")
        self.assertEqual(result["contract_revision"], 1)
        self.assertEqual(result["items"][0]["id"], "DOC-MAP:v1:canada")
        self.assertIsNone(result["items"][0]["quote"])  # viewer ACL

    def test_evaluate_french_typo_query_answers_french_contract(self):
        query = {"text": "Maple Leter", "territory": "FR", "language": "fr",
                 "format": "audiobook", "day": 90}
        result = evaluate(query, self.records, POLICY,
                          {**VIEWER_CTX, "role": "publisher"})
        self.assertEqual(result["status"], "reserved")
        self.assertEqual(result["items"][0]["id"], "DOC-MAP-FR:v1:fr")
        self.assertEqual(result["scope"]["language"], "fr")

    def test_catalog_resolve_is_repeatable_and_thread_safe(self):
        catalog = WorkCatalog.from_records(self.records)
        with ThreadPoolExecutor(max_workers=32) as pool:
            outcomes = list(pool.map(
                lambda _: catalog.resolve("Maple Leter", "en")[0].cid, range(64)))
        self.assertTrue(all(cid == "DOC-MAP" for cid in outcomes))


class CandidateServiceTests(CatalogCase):
    def test_service_candidates_and_fuzzy_search(self):
        self.seed()
        candidates = self.catalog.candidates(VIEWER, {"text": "Maple Leter"})
        self.assertEqual(candidates["generation"], 1)
        self.assertEqual(candidates["candidates"][0]["contract"], "DOC-MAP")
        result = self.catalog.search(VIEWER, {**PRIMARY, "text": "Maple Leter"})
        self.assertEqual(result["generation"], 1)
        self.assertEqual(result["items"][0]["id"], "DOC-MAP:v1:canada")
        # Envelope form {"query": {...}} is accepted too.
        wrapped = self.catalog.candidates(VIEWER, {"query": {"text": "Maple"}})
        self.assertEqual(wrapped["candidates"][0]["contract"], "DOC-MAP")

    def test_candidate_validation(self):
        self.seed()
        with self.assertRaises(Exception):
            self.catalog.candidates(VIEWER, {"text": ""})
        with self.assertRaises(Exception):
            self.catalog.candidates(VIEWER, {"text": "Maple", "language": "klingon"})
        with self.assertRaises(Exception):
            self.catalog.candidates(VIEWER, {"text": "Maple", "limit": 99})


class CandidateHttpTests(CatalogCase):
    def setUp(self):
        super().setUp()
        from app.access import Actor
        from app.http_api import create_server
        self.server = create_server(("127.0.0.1", 0), self.catalog, {
            VIEW_TOKEN: VIEWER, EDIT_TOKEN: Actor("http-editor", "editor"),
            PUBLISH_TOKEN: Actor("http-publisher", "publisher")})
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02},
                              daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.generation = self.seed()

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def post(self, path, token, body):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request("POST", path, json.dumps(body),
                         {"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_http_candidates_and_fuzzy_search(self):
        status, body = self.post("/v1/candidates", VIEW_TOKEN, {"text": "Maple Leter"})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["candidates"][0]["contract"], "DOC-MAP")
        status, body = self.post("/v1/search", VIEW_TOKEN,
                                 {"query": {**PRIMARY, "text": "Maple Leter"}})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["items"][0]["id"], "DOC-MAP:v1:canada")
        status, _ = self.post("/v1/candidates", None, {"text": "Maple"})
        self.assertEqual(status, 401)


AMENDMENT = {
    "contract": "DOC-MAP", "base_revision": 1, "version_day": 68,
    "clauses": [{"code": "canada", "territory": "CA", "language": "en", "format": "audio",
                 "from_day": 68, "until_day": 365, "effect": "reserve", "locator": "C.1",
                 "summary_roles": ALL, "quote_roles": ["publisher"],
                 "public_reason": "Canada audio rights require separate clearance.",
                 "excerpt": "Amendment C reserves Canadian audio for a separately negotiated schedule."}],
}


def approved_amendment(service, generation):
    from app.domain.workflow import apply
    from app.domain.contracts import RECORDS, POLICY as SEED_POLICY
    draft = apply("verify_amendment", AMENDMENT, RECORDS, SEED_POLICY,
                  {"actor": "rights-wu", "role": "publisher", "generation": generation})
    return {**AMENDMENT, "checksum": draft["response"]["checksum"]}


class PublicationVisibilityTests(CatalogCase):
    def test_concurrent_queries_during_publish_stay_on_one_generation_answer(self):
        generation = self.seed()
        stop = threading.Event()
        outcomes = []
        errors = []
        lock = threading.Lock()

        def worker():
            while not stop.is_set():
                try:
                    result = self.catalog.search(VIEWER, PRIMARY)
                except Exception as error:  # pragma: no cover - surfaced below
                    with lock:
                        errors.append(repr(error))
                    return
                item = result["items"][0]["id"] if result.get("items") else None
                with lock:
                    outcomes.append((result["generation"], item, result["status"]))

        threads = [Thread(target=worker, daemon=True) for _ in range(16)]
        for thread in threads:
            thread.start()
        time.sleep(0.2)
        published = self.edit("operate", {
            "command": "publish_amendment",
            "payload": approved_amendment(self.catalog, generation),
            "expected_generation": generation}, "atomic-concurrent-publish", PUBLISHER)
        self.assertEqual(published["generation"], generation + 1)
        time.sleep(0.3)
        stop.set()
        for thread in threads:
            thread.join(5)
        self.assertFalse(errors, errors[:5])
        by_generation = {}
        for gen, item, status in outcomes:
            by_generation.setdefault(gen, set()).add((item, status))
        # Every observed answer is internally consistent with its pinned release.
        self.assertIn(("DOC-MAP:v1:canada", "allowed"),
                      by_generation.get(generation, set()))
        self.assertIn(("DOC-MAP:v2:canada", "reserved"),
                      by_generation.get(generation + 1, set()))
        for gen, answers in by_generation.items():
            if gen == generation:
                self.assertTrue(all(item == "DOC-MAP:v1:canada" for item, _ in answers))
            elif gen == generation + 1:
                self.assertTrue(all(item == "DOC-MAP:v2:canada" for item, _ in answers))

    def test_failed_publish_keeps_old_answer(self):
        generation = self.seed()
        bad_payload = {"revision": 1, "expected_generation": generation, "require_match": True,
                       "examples": [[PRIMARY, "DOC-MAP:wrong-citation"]]}
        with self.assertRaises(Conflict):
            self.edit("publish", bad_payload, "failed-strict-publish", PUBLISHER)
        stale_cas = {"revision": 1, "expected_generation": generation + 42}
        with self.assertRaises(Conflict):
            self.edit("publish", stale_cas, "stale-cas-publish", PUBLISHER)
        self.assertEqual(self.catalog.status()["generation"], generation)
        result = self.catalog.search(VIEWER, PRIMARY)
        self.assertEqual(result["generation"], generation)
        self.assertEqual(result["status"], "allowed")
        self.assertEqual(result["items"][0]["id"], "DOC-MAP:v1:canada")
