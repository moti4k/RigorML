import json
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.system import semantic_pilot
from ml_system.semantic import _index, lexical, retrieve
from ml_system.semantic_catalog import allowed_rows, exclusion_keys


ROOT = Path(__file__).resolve().parents[3]


def remaining(exclude):
    return {r["id"]: r for r in allowed_rows(exclusion_keys(exclude))}


class SemanticTests(unittest.TestCase):
    def test_cross_language_discovery_without_word_intersection(self):
        text = "распознавание голоса"
        with patch("socket.create_connection", side_effect=AssertionError("unexpected network call")):
            hits = retrieve(text)
        self.assertEqual(lexical(text), [])
        self.assertTrue(any("speech" in h["method"] or "asr" in h["method"] for h in hits))
        self.assertTrue(all(h["channels"]["lexical"] == 0 for h in hits))
        self.assertGreater(hits[0]["channels"]["latent"], 0)
        self.assertGreater(hits[0]["channels"]["expanded"], 0)
        self.assertTrue(hits[0]["source"].startswith("https://"))

    def test_profile_only_support_and_explicit_contradictions(self):
        profile = dict(traits=["text-input", "short-text-variation"], specialist="text",
                       observations=[{"summary": "Word and character spelling variation."}])
        hits = retrieve("", profile=profile)
        self.assertEqual(hits[0]["id"], "idea:mixed-word-character-features")
        self.assertEqual(hits[0]["missing"], [])
        self.assertEqual(hits, retrieve("", profile={**profile, "secret": "Do not copy me"}))
        self.assertNotIn("Word and character spelling variation.", json.dumps(hits))
        text = "known future covariates calendar schedule join"
        self.assertIn("idea:calendar-release-join", {h["id"] for h in retrieve(text)})
        for condition in ({"unavailable": ["known-future-covariates"]},
                          {"available": ["forecast-origin-schedule-unavailable"]}):
            self.assertNotIn("idea:calendar-release-join", {h["id"] for h in retrieve(text, profile=condition)})

    def test_abstain_and_limit(self):
        for text in ("", "::::", "quantum entanglement of spacelike qubits", "growing tomatoes"):
            self.assertEqual(retrieve(text), [])
        self.assertEqual(retrieve("grouped validation", limit=0), [])
        self.assertEqual(len(retrieve("grouped validation", limit=1)), 1)

    def test_predecessor_order_matters(self):
        def sequence(text):
            return next(h["channels"]["sequence"] for h in retrieve(text) if h["id"] == "idea:lag-features")
        self.assertEqual(sequence("rolling origin validation then lag features"), 1)
        self.assertEqual(sequence("lag features then rolling origin validation"), 0)

    def test_real_sources_trials_deduplication_and_return_value_isolation(self):
        query = "logloss calibration temperature"
        hits = retrieve(query, limit=40)
        self.assertIn("failed_transfer_gate", {h["decision"] for h in hits})
        self.assertEqual(len(hits), len({h["method"] for h in hits}))
        for result in hits:
            for field in ("id", "title", "source", "mechanism", "experiment", "scope"):
                self.assertIsInstance(result[field], str)
                self.assertTrue(result[field].strip())
            self.assertIn(result["source"], result["sources"])
            for source in result["sources"]:
                self.assertTrue(source.startswith("https://") or (ROOT / source).is_file())
        hits[0]["sources"].clear()
        self.assertTrue(retrieve(query)[0]["sources"])

    def test_filter_before_both_indices(self):
        keys = exclusion_keys("https://www.kaggle.com/competitions/m5-forecasting-accuracy/data")
        self.assertEqual(keys, exclusion_keys(["M5"]))
        indexed = _index(keys)
        self.assertFalse(any("m5-forecasting-accuracy" in r["provenance"] for r in indexed[0]))
        self.assertNotIn("idea:lag-features", {r["id"] for r in indexed[0]})
        self.assertNotIn("trial:C71-annual", {r["id"] for r in indexed[0]})
        self.assertNotIn("m5", indexed[1][0].vocabulary_)
        self.assertIsNot(indexed[3], _index(())[3])
        self.assertNotIn("idea:retrieved-hard-negatives", remaining("scifact"))
        self.assertNotIn("idea:direct-horizon", remaining("m5-author-audit"))

    def test_mirrors_digests_and_derived_copies(self):
        rows = remaining(())
        url, digest = rows["idea:calendar-release-join"]["references"][0]
        mirror = url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
        for identifier in (url + "#L17", mirror, "sha256:" + digest):
            self.assertNotIn("idea:calendar-release-join", remaining(identifier))
        self.assertNotIn("idea:frozen-visual-linear-probe", remaining("https://arxiv.org/pdf/2304.07193.pdf"))
        self.assertNotIn("trial:C73-style", remaining("idea:mixed-word-character-features"))
        self.assertNotIn("trial:C72-annual", remaining(rows["trial:C71-annual"]["source"]))
        self.assertIn("trial:C72-annual", remaining("unrelated-contest"))

    def test_previous_inventory_and_implementation_exclusions(self):
        from hashlib import sha256
        from ml_system.semantic import complementary
        rows = _index((), archive="v2")[0]
        old = json.loads(semantic_pilot.REPORT.with_name("semantic-results-v2.json").read_bytes())
        self.assertEqual(sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), old["catalog_sha256"])
        self.assertNotIn("implementation:async-rungs", remaining("ray-project/ray"))
        hits = complementary("последовательное сокращение числа кандидатов")
        self.assertTrue(any("expanded" in h["positions"] for h in hits))
        self.assertEqual(len(hits), len({h["id"] for h in hits}))

    def test_pre_refresh_inventory(self):
        from hashlib import sha256
        from ml_system.campaign.effects import RECENT
        claims = json.loads(RECENT.read_bytes())
        added = {"claim:report-" + sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:16]
                 for item in claims}
        rows = _index(())[0]
        self.assertEqual(len(added), 12)
        self.assertTrue(added <= {row["id"] for row in rows})
        transfer = {"observed:" + name for name in (
            "paired-accuracy-switch", "multichannel-guide-replacement", "multichannel-lag-moments")}
        self.assertTrue(transfer <= {r["id"] for r in rows})
        previous = [row for row in rows if row["id"] not in transfer]
        pinned = json.loads(semantic_pilot.REPORT.with_name("semantic-results-v4.json").read_bytes())
        self.assertEqual(sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest(), pinned["catalog_sha256"])
        self.assertEqual(sha256(semantic_pilot.CASES.read_bytes()).hexdigest(), pinned["cases_sha256"])
        prior = [row for row in previous if row["id"] not in added]
        old = json.loads(semantic_pilot.REPORT.with_name("semantic-results-v3.json").read_bytes())
        self.assertEqual(sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest(), old["catalog_sha256"])
        self.assertEqual(sha256(semantic_pilot.CASES.read_bytes()).hexdigest(), old["cases_sha256"])

    def test_reproduce_frozen_pilot(self):
        self.assertEqual(semantic_pilot.evaluate(), json.loads(semantic_pilot.REPORT.read_bytes()))


if __name__ == "__main__":
    unittest.main()
