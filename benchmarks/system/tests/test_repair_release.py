import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmarks.system import repair_report, repair_first, btc_horizon, repair_overlap
from ml_system import repair, papers, crossing


class RepairTest(unittest.TestCase):
    def test_receipts(self):
        r = repair_report.report()
        self.assertEqual(r["common_rule"]["wtl"], [62, 33, 5])
        self.assertEqual(r["test_rows"], 83182)
        self.assertEqual(r["precommitted_transfer"]["wtl"], [9,18,9])
        self.assertLess(r["precommitted_transfer"]["delta"], 0)
        self.assertEqual(r["vs_fixed_recipes"]["wtl"], [27,49,24])

    def test_exact_input_audit(self):
        x = pd.DataFrame(dict(a=[0,0,1], b=[np.nan,np.nan,1.]))
        t = pd.DataFrame(dict(a=[1,0,0,1], b=[1.,np.nan,1.,1.001]))
        np.testing.assert_array_equal(repair_overlap.novel_mask(x,t), [False,False,True,True])
        doc = json.loads((repair_report.ROOT/"overlap.json").read_text())
        self.assertTrue(repair_report.same(repair_overlap.summarize(doc["tasks"]),doc["summary"]))
        self.assertEqual(doc["summary"]["retained"],79349)
        self.assertEqual(doc["summary"]["adaptive_vs_fixed"], [25,49,26])

    def test_train_only_thresholds_and_batch_invariance(self):
        x = np.random.default_rng(42).normal(size=(12, 32))
        model = repair.Patterns(True).fit(x[:9])
        cut = np.array(model.thresholds_).copy()
        alone = model.transform(x[9:10])
        batch = model.transform(np.vstack([x[9:10], x[10:]*1e5]))
        np.testing.assert_array_equal(alone[0], batch[0])
        np.testing.assert_array_equal(cut, model.thresholds_)
        with self.assertRaises(ValueError):
            model.transform(x[:, :-1])
        with self.assertRaises(ValueError):
            model.transform(np.full_like(x, np.nan))

    def test_singleton_retained_and_no_reuse(self):
        y = np.array(["a"]*7+["b"]*5+["c"])
        used = []
        for fit, held in repair_first.splits(y):
            self.assertIn(12, fit)
            self.assertFalse(set(fit).intersection(held))
            used.extend(held)
        self.assertEqual(sorted(used), list(range(12)))

    def test_must_fix_more_than_one_fold(self):
        labels = np.array([0,1])
        y = np.tile(labels, 6)
        fold = np.repeat(np.arange(3), 4)
        p = np.eye(2)[y]
        base = p.copy()
        base[:3] = 1-p[:3]
        self.assertEqual(repair.choose(y, labels, fold, dict(linear=base,other=p))["selected"], "linear")
        base[6] = 1-p[6]
        self.assertEqual(repair.choose(y, labels, fold, dict(linear=base,other=p))["selected"], "other")
        with self.assertRaises(ValueError):
            repair.choose(y, labels, fold, dict(linear=base,other=p*2))

    def test_macro_loss_blocks_majority_shortcut(self):
        y = np.array([0]*27+[1]*3)
        p = np.eye(2)[y]
        base = p.copy()
        base[:12] = 1-base[:12]
        result = repair.choose(y, np.arange(2), np.arange(len(y))%3,
                               dict(linear=base, majority=np.tile([1.,0.], (30,1))))
        self.assertEqual(result["selected"], "linear")
        self.assertEqual(result["development"]["majority"]["broken"], 3)

    def test_cli_mixed_table_unknown_category(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)/"out"
            x = pd.DataFrame(dict(text=["a","b"]*10, value=list(range(20)), target=[1,0]*10))
            x.to_csv(out.parent/"fit.csv", index=False)
            query = pd.DataFrame(dict(text=["c"], value=[6]))
            query.to_csv(out.parent/"q.csv", index=False)
            with patch("sys.argv", ["repair", str(out.parent/"fit.csv"), str(out),
                                   "--target","target","--kind","table","--independent-rows",
                                   "--predict",str(out.parent/"q.csv")]), patch("builtins.print"):
                repair.main()
            self.assertAlmostEqual(pd.read_csv(out/"probabilities.csv").values.sum(), 1.)
            self.assertTrue((out/"first.npz").exists())
            with self.assertRaises(ValueError):
                repair.predictions(x.drop(columns="target"),x.target.values,
                                   query[["value","text"]], "table","linear")


class PaperTest(unittest.TestCase):
    def test_catalogue_and_pair(self):
        cards = papers.load()
        self.assertGreaterEqual(len(cards), 22)
        self.assertEqual(set(papers.readings(cards, "2102.00457")), {"2102.00457","2012.08791"})
        self.assertEqual(len(papers.readings(cards, "trading")), 2)
        with self.assertRaises(ValueError):
            papers.readings(cards, "missing")

    def test_locators_require_exact_page(self):
        card = {"anchors":[{"page":2, "find":"different   fields"}], "id":"ref"}
        papers.verify_pages(card, ["absent","Different ﬁelds"])
        with self.assertRaises(ValueError):
            papers.verify_pages(card, ["different fields","unrelated"])

    def test_paper_file_changed(self):
        with tempfile.TemporaryDirectory() as td:
            card = papers.load()["2102.00457"]
            (Path(td)/"2102.00457.pdf").write_bytes(b"other document")
            with self.assertRaisesRegex(ValueError, "revision"):
                papers.verify_pdf(card, Path(td))

    def test_unmeasured_and_single_write(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"entry.json"
            spec = dict.fromkeys(papers.DECISIONS, "trial")
            with self.assertRaises(ValueError):
                papers.register(papers.load(), "2012.08791", spec, p)
            spec["control"] = "raw coordinates"
            self.assertEqual(len(papers.register(papers.load(),"2012.08791",spec,p)),64)
            self.assertEqual(json.loads(p.read_text())["status"],"unmeasured")
            with self.assertRaises(FileExistsError):
                papers.register(papers.load(),"2012.08791",spec,p)


class QuoteTest(unittest.TestCase):
    @staticmethod
    def frame():
        t = np.arange(4000, 6600, 100)
        mid = np.where(t >= 6200, 103., 100.)
        return pd.DataFrame(dict(ms=t, bid=mid-.5, ask=mid+.5, bid_size=10., ask_size=1.,
                                 bid_five=20., ask_five=4., segment=1))

    def test_cross_both_sides_and_exact_fee(self):
        x = self.frame()
        row = dict(crossing.opportunities(x))["queue"]
        self.assertEqual(row["measured"],1)
        self.assertAlmostEqual(row["gross_bps"],200)
        self.assertAlmostEqual(row["midpoint_bps"],300)
        self.assertAlmostEqual(crossing.summarize([row],[1.])["net_per_trip"]["1.0"],197.97)
        x["bid_size"],x["ask_size"],x["bid_five"],x["ask_five"] = 1.,10.,4.,20.
        self.assertAlmostEqual(dict(crossing.opportunities(x))["queue"]["gross_bps"], -400.)

    def test_unavailable_exits_and_insufficient_depth(self):
        x = self.frame()
        x.loc[x.ms==6200,"bid_size"] = .00001
        self.assertEqual(dict(crossing.opportunities(x))["queue"]["insufficient_size"],1)
        x.loc[x.ms>=6000,"segment"] = 2
        row = dict(crossing.opportunities(x))["queue"]
        self.assertEqual((row["unknown_clock"],row["measured"]),(1,0))
        self.assertIsNone(crossing.summarize([row])["gross_per_trip"])

    def test_future_cannot_change_action(self):
        x = self.frame()
        before = dict(crossing.opportunities(x))
        x.loc[x.ms > 5000,["bid_size","ask_size","bid_five","ask_five"]] = [1.,50.,2.,60.]
        after = dict(crossing.opportunities(x))
        self.assertEqual({k:r["decisions"] for k,r in before.items()},
                         {k:r["decisions"] for k,r in after.items()})
        self.assertEqual(after["flat"]["decisions"], 0)

    def test_stale_history_and_overlap(self):
        with self.assertRaises(ValueError):
            list(crossing.opportunities(self.frame(),delay=4001))
        x = self.frame()
        x.loc[x.ms==4400,"bid"] = np.nan
        self.assertEqual(dict(crossing.opportunities(x))["queue"]["opportunities"],0)

    def test_archived_crossing(self):
        root = Path(__file__).parents[1]/"crossing"
        for phase in ["early","later"]:
            record = json.loads((root/(phase+".json")).read_text())
            self.assertEqual(record["decision"], "flat")
            for d, rules in record["pooled"].items():
                for rule, metrics in rules.items():
                    summaries = [v[d][rule] for v in record["by_file"].values()]
                    self.assertTrue(repair_report.same(crossing.summarize(summaries),metrics))
                    self.assertEqual(metrics["decisions"], metrics["unknown_clock"] +
                                     metrics["insufficient_size"] + metrics["measured"])
            self.assertLess(record["pooled"]["250"]["agreement"]["net_per_trip"]["0.5"], 0)
            self.assertEqual(record["code"], repair_first.digest(Path(crossing.__file__)))

    def test_paired_exits_use_one_signal(self):
        t = np.arange(14000, 25600, 100)
        mid = np.where(t >= 25200, 104., np.where(t >= 16200, 103., 100.))
        x = pd.DataFrame(dict(ms=t, bid=mid-.5, ask=mid+.5, bid_size=np.where(t < 15000,3.,10.),
                              ask_size=1., bid_five=20., ask_five=4., segment=1))
        pair = btc_horizon.matched(x)
        self.assertEqual((pair["decisions"],pair["paired"]), (1,1))
        self.assertAlmostEqual(pair["short_sum"], 200-.5*2.03)
        self.assertAlmostEqual(pair["long_sum"], 300-.5*2.04)
        x.loc[x.ms>=21000,"segment"] = 2
        failed = btc_horizon.matched(x)
        self.assertEqual((failed["decisions"],failed["paired"]), (1,0))

    def test_horizon_receipt(self):
        root = Path(__file__).parents[1]/"crossing"
        record = json.loads((root/"horizon.json").read_text())
        rows = record["daily"]
        self.assertEqual([x["source"]["part"] for x in rows],btc_horizon.PARTS)
        self.assertEqual(sum(r["paired"] for r in rows),record["paired"])
        self.assertEqual(sum(r["decisions"]-r["paired"] for r in rows),record["unmatched"])
        for key,reported in [("short_sum","one_second_net"),("long_sum","ten_second_net")]:
            self.assertAlmostEqual(sum(r[key] for r in rows)/record["paired"],record[reported])
        self.assertTrue(all(r["short_sum"] < r["long_sum"] < 0 for r in rows))
        self.assertFalse(record["clears_hurdle"])
