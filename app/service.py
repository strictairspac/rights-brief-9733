from app import deltas, feedback, inventory, journal, observability, policies, release_checks, releases
from app.access import Actor
from app.catalog_index import CatalogCache
from app.db import Store
from app.domain.contracts import COMMANDS, DEMOS, OTHER_POLICY, POLICY, PROFILE, RECORDS
from app.errors import BusinessError
from app.jsoncodec import integer, object_value
import logging
import platform
from app.mutations import operate
from app.search import candidate_search, live_search

LOG = logging.getLogger("app.service")


class CatalogService:
    def __init__(self, database):
        self.store = Store(database)
        self.store.initialize()
        self.catalog_cache = CatalogCache()

    def warm_cache(self):
        """Build the shared snapshot for the live generation outside a request.

        Keeps the one-time large-catalog scan out of measured query latency.
        Best effort: the next search builds lazily and reports real errors.
        """
        try:
            with self.store.transaction() as db:
                current = releases.active(db)
                if current is not None:
                    # Building the shared work catalog is the one-time scan; clause
                    # parsing stays per resolved contract and is cached by the
                    # snapshot's per-contract parse cache.
                    self.catalog_cache.get(db, current)
        except Exception:  # pragma: no cover - warming is an optimization
            LOG.debug("snapshot warm-up failed", exc_info=True)

    def seed(self):
        with self.store.transaction(write=True) as db:
            current = releases.active(db)
            if current is not None:
                result = {"created": False, **current}
            else:
                inventory.ingest(db, [{"id": row["id"], "sequence": 1, "record": row} for row in RECORDS])
                revision = policies.stage(db, POLICY, "seed")["revision"]
                alternate = policies.stage(db, OTHER_POLICY, "seed")["revision"]
                release = releases.publish(db, revision, 0, "seed", "seed")
                journal.append(db, "seed", "seed", release["generation"], {"alternate_revision": alternate})
                result = {"created": True, **release}
        self.warm_cache()
        return result

    def profile(self):
        return {**PROFILE, "operations": COMMANDS, "sample_queries": [item[0] for item in DEMOS]}

    def status(self):
        mode = self.store.check()
        with self.store.transaction() as db:
            release = releases.active(db)
        return {"status": "ok", "python": platform.python_version(), "journal_mode": mode, "generation": release["generation"] if release else 0}

    def info(self, actor):
        actor.require("preview")
        with self.store.transaction() as db:
            return {"current": releases.active(db), "policies": policies.inventory(db),
                    "releases": releases.all_releases(db), "input_high_water": inventory.change_number(db)}

    def search(self, actor, query, observe=False):
        actor.require("search")
        if type(observe) is not bool:
            raise BusinessError("observe must be boolean")
        with self.store.transaction(write=observe) as db:
            result = live_search(db, query, actor, cache=self.catalog_cache)
            if observe:
                result["impression_id"] = feedback.expose(db, actor.name, result["generation"], result)
            return result

    def candidates(self, actor, payload):
        actor.require("search")
        with self.store.transaction() as db:
            return candidate_search(db, payload, actor, cache=self.catalog_cache)

    def preview(self, actor, payload):
        actor.require("preview")
        with self.store.transaction() as db:
            return release_checks.preview(db, actor, payload)

    def deltas(self, actor, after=0, ceiling=None, limit=25):
        actor.require("preview")
        with self.store.transaction() as db:
            return deltas.changes_page(db, after, ceiling, limit)

    def events(self, actor, after=0):
        actor.require("audit")
        with self.store.transaction() as db:
            return journal.recent(db, after)

    def measurements(self, actor, generation):
        actor.require("audit")
        with self.store.transaction() as db:
            return observability.measurements(db, generation)

    def add_feedback(self, actor, payload):
        actor.require("feedback")
        with self.store.transaction(write=True) as db:
            return feedback.record(db, actor.name, payload)

    def edit(self, actor, action, body, key):
        actor.require("publish" if action in {"publish", "rollback"} else
                      "workflow" if action == "operate" else "edit")
        body = object_value(body)
        with self.store.transaction(write=True) as db:
            def apply():
                if action == "ingest":
                    output = inventory.ingest(db, body.get("events"))
                elif action == "stage":
                    output = policies.stage(db, body.get("policy"), actor.name)
                elif action == "publish":
                    output = release_checks.publish(db, actor, body)
                elif action == "rollback":
                    current = releases.require_generation(db, body.get("expected_generation"))
                    if current is None:
                        raise BusinessError("No publication to roll back")
                    output = releases.publish(db, current["revision"], current["generation"], actor.name,
                                              "rollback", integer(body.get("target_generation"), "target_generation", 1))
                elif action == "operate":
                    output = operate(db, actor, body.get("command"), body.get("payload", {}),
                                     body.get("expected_generation"))
                else:
                    raise BusinessError("Unknown change operation")
                current = releases.active(db)
                journal.append(db, actor.name, action, current["generation"] if current else None,
                               {"result": {name: item for name, item in output.items() if name != "response"}})
                return output
            result = journal.once(db, actor.name, key, action, body, apply)
        # The publication transaction is committed; refresh the shared snapshot
        # before the edit response returns so query latency stays on the hot path.
        if action in {"publish", "rollback", "operate"}:
            self.warm_cache()
        return result

    def demo(self):
        self.seed()
        actor = Actor("demo-viewer", "viewer")
        examples = []
        for query, expected in DEMOS:
            result = self.search(actor, query)
            actual = result["items"][0]["id"] if result["items"] else None
            examples.append({"query": query, "expected": expected, "actual": actual,
                             "pass": actual == expected, "generation": result["generation"]})
        return {"project": PROFILE["title"], "examples": examples,
                "passed": sum(example["pass"] for example in examples)}
