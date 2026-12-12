import json
import subprocess
import sys
import unittest

from ml_system.campaign import transfer_cards, trial_lookup
from ml_system.sealed import read


class EvidenceTests(unittest.TestCase):
    def test_receipt_rebuild(self):
        actual = transfer_cards.build()
        self.assertEqual(actual, read(transfer_cards.RECORD))
        self.assertEqual(len(actual["trials"]), 8)

    def test_negative_evidence_and_exclusions(self):
        q = "калибровка вероятности log loss"
        records = trial_lookup.context(q, ["time-order"])["trials"]
        by_id = {r["id"]: r for r in records}
        self.assertEqual(by_id["C80-selected"]["decision"], "failed_transfer_gate")
        self.assertIn("time-order", by_id["C81-mean"]["blocked_by"])
        self.assertIn("baseline-probabilities", by_id["C81-floor"]["missing"])
        excluded = trial_lookup.context(q, exclude=["leaf-classification"])["trials"]
        self.assertFalse(any(t["study"] in {"C80", "C81"} for t in excluded))
        self.assertFalse(any(t["study"] == "C81" for t in trial_lookup.context("risk volatility")["trials"]))

    def test_brief_keeps_control_and_respects_source_filter(self):
        base = [sys.executable, "-m", "superml", "brief", "document denoising", "--with-trials", "--json"]
        rows = json.loads(subprocess.check_output(base))["trials"]
        self.assertEqual({x["id"] for x in rows}, {"C82-overlap", "C82-illumination", "C83-pages"})
        rows = json.loads(subprocess.check_output([*base, "--exclude", "denoising-dirty-documents"]))["trials"]
        self.assertFalse(rows)
