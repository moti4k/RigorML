from pathlib import Path
import unittest

from benchmarks.system import lab_wave
from ml_system import evolution
from ml_system.lab_agents import digest
from ml_system.sealed import read

ROOT = Path(__file__).resolve().parents[1]


class WaveTest(unittest.TestCase):
    def test_paired_families_and_replay(self):
        manifest = read(ROOT / "lab-wave-sources.json")
        wave = read(ROOT / "lab-wave.json")
        before, after = wave["events"]
        self.assertEqual(after["previous"], digest(before))
        self.assertTrue(after["replay"])
        self.assertEqual(after["version"], before["version"])
        self.assertEqual(after["action"], "keep")
        self.assertEqual(after["proposal"], digest(wave["proposal"]))
        self.assertEqual(wave["proposal"]["previous"], before["version"])
        self.assertEqual(wave["completed"], wave["reserved"])
        self.assertEqual(wave["completed"] + wave["interrupted"] - wave["reused"], 464)
        rows = after["rows"]
        self.assertEqual({r["family"] for r in rows if r["eligible"]}, {"uci-"+k for k in manifest})
        self.assertEqual(sum(r["rows"] for r in manifest.values()), 5509)
        for k, row in manifest.items():
            self.assertEqual(row["source_sha256"], lab_wave.SOURCES[int(k)][1])
        self.assertEqual(len(rows), len(wave["seeds"])*(len(manifest)+1))
        for row in rows:
            a, b = row["measurements"]
            for field in ("control", "rows", "folds", "higher", "fits"):
                self.assertEqual(a[field], b[field])
            self.assertEqual((row["old"], row["new"]), (a["score"], b["score"]))
            self.assertFalse(a["failed"] or b["failed"])
        result = evolution.evaluate(rows, wave["minimum"], wave["severe"], specialized=True)
        for k in ("reason", "accept", "families", "unaffected"):
            self.assertEqual(after["result"][k], result[k])
        for k in ("lower", "upper", "mean"):
            self.assertAlmostEqual(after["result"][k], result[k], places=12)
