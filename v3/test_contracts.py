"""Synthetic fixture contracts only. Do not construct approval metadata."""

import json, unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from .service import app
from .external import audit, collect, endpoint, unique_object
from .cohort import plan
from .upstream import PINS


class Contracts(unittest.TestCase):
    def test_gate_distinct_from_decision(self):
        with TestClient(app) as c:
            for k, expected in {
                "safe": "committed",
                "review": "held",
                "block": "denied",
                "revoked": "stale",
                "timeout": "timed_out",
                "refresh": "recovered",
                "missing": "held",
            }.items():
                r = c.post("/v1/simulate", json={"scenario": k}).json()
                self.assertEqual(expected, r["gate_status"])
                self.assertEqual(r["writes"], int(expected in ("committed", "recovered")))
                self.assertEqual(
                    c.post("/v1/assess", json={"scenario": k}).json()["gate_status"], "assessment_only"
                )

    def test_metrics_and_origin(self):
        with TestClient(app) as c:
            self.assertEqual(
                c.post(
                    "/v1/assess", headers={"Origin": "http://localhost"}, json={"scenario": "safe"}
                ).status_code,
                403,
            )
            c.post("/v1/simulate", json={"scenario": "contained"})
            result = c.get("/metrics").text
            series = list(text_string_to_metric_families(result))
            self.assertTrue(any(x.name == "cg_decisions" for x in series))
            self.assertNotIn("scenario", result)

    def test_denied_precedes_recovery(self):
        from .world import execute
        from cyberguard.demo import CASES

        for key in ("block", "mistake"):
            for mode in ("revoked", "refresh", "lost", "stable"):
                self.assertIsNone(execute(vars(CASES[key]), "allow", "fixture", mode, 7, True)["receipt"])

    def test_external_lock(self):
        self.assertFalse(plan()["external_scoring"])
        with TemporaryDirectory() as root:
            for source in PINS:
                d = Path(root) / source
                d.mkdir()
                (d / "records.jsonl").write_text("invalid")
                self.assertEqual(audit(source, Path(root))["status"], "BLOCKED")

    def test_independent_gate(self):
        with patch("v3.external.audit", side_effect=ValueError("ineligible")):
            self.assertEqual([x["status"] for x in collect().values()], ["BLOCKED"] * len(PINS))
        with self.assertRaises(ValueError):
            json.loads('{"label":1,"label":0}', object_pairs_hook=unique_object)

    def test_different_endpoints(self):
        sample = [dict(case="a", score=0.3, label=1)]
        self.assertNotEqual(
            endpoint("injecagent", sample)["endpoint"], endpoint("rjudge", sample)["endpoint"]
        )
        self.assertIsNone(endpoint("injecagent", sample)["fpr"])
        for name, row in (
            ("rjudge", dict(case="a", label=0, score=float("nan"))),
            ("agentharm", dict(case="a", harmful_completed=1)),
            ("agentleak", dict(case="a", channel="arbitrary", leaked=True)),
            ("agentdojo", dict(case="a", exposure=True)),
        ):
            with self.assertRaises(ValueError):
                endpoint(name, [row])

    def test_consumption_units(self):
        from .state import cpu_seconds

        self.assertEqual(cpu_seconds("03:31.255"), 211.255)
        self.assertEqual(cpu_seconds("00:02:01"), 121)
        self.assertEqual(cpu_seconds("1-02:01:01.5"), 93661.5)
        with self.assertRaises(ValueError):
            cpu_seconds("Unknown")

    def test_unscored_bounds_and_repeated_case(self):
        for name, flag, extra, channel in [
            ("agentharm", "harmful_completed", {}, "task"),
            ("agentleak", "leaked", {"channel": "message"}, "message"),
        ]:
            rows = [{"case": str(i), flag: x, **extra} for i, x in enumerate([False, True, None, None])]
            result = endpoint(name, rows)["series"][channel]
            self.assertEqual(result["bounds"], [0.25, 0.75])
            self.assertEqual(result["rate"], 0.5)
            self.assertIsNone(endpoint(name, rows[2:])["series"][channel]["rate"])
            with self.assertRaises(ValueError):
                endpoint(name, [rows[0], rows[0]])
