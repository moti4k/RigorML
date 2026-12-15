"""Recheck decisions independently of an attractive backtest."""

from copy import deepcopy
import itertools
import json
from pathlib import Path
import unittest

import numpy as np
from ml_system import rank_audit, trading
from benchmarks.system.auto.factor import study


class ComparisonCards(unittest.TestCase):
    def test_find_the_two_locations_and_the_limit(self):
        cards = [c for c in trading.library()[0] if "contrast" in c]
        for name in (
            "jane-street",
            "optiver",
            "ubiquant",
            "g-research",
            "wunder",
            "imc",
            "numerai",
            "worldquant",
            "two-sigma",
            "rotman",
            "quantconnect",
            "quantopian",
            "polymarket",
            "kalshi",
            "defi",
        ):
            self.assertEqual(
                trading.search(cards, name.replace("-", " "))[0]["id"],
                "contrast-" + name,
            )
        self.assertIn(
            "contrast-worldquant", [c["id"] for c in trading.search(cards, "pandas")]
        )
        self.assertEqual(
            trading.search(cards, "полимаркет")[0]["id"], "contrast-polymarket"
        )
        for field, value in [
            ("sha256", "unknown"),
            ("url", "https://github.com/account/repo/blob/main/script.py"),
            ("span", [0, 1]),
            ("observation", ""),
        ]:
            c = deepcopy(cards[0])
            c["contrast"]["files"][1][field] = value
            with self.assertRaises(ValueError):
                trading.validate_contrast(c)


class Ranking(unittest.TestCase):
    def test_reversal_matches_explicit_sort(self):
        for size in range(2, 7):
            for values in itertools.product(range(3), repeat=size):
                pairs = list(zip(map(str, range(size)), values))
                for k in range(1, size):

                    def members(order):
                        return {
                            i for i, _ in sorted(order, key=lambda row: -row[1])[:k]
                        }

                    changed = len(members(pairs) - members(reversed(pairs)))
                    result = rank_audit.audit([("group", pairs)], k)
                    self.assertEqual(result["changed_slots"], changed)
                    self.assertEqual(result["cutoff_ties"], int(changed > 0))
                    self.assertEqual(
                        result["constant"], int(min(values) == max(values))
                    )
                    self.assertEqual(result["disjoint_on_reversal"], int(changed == k))

    def test_long_form_table(self):
        header = b"decision,item,score\n"
        r = rank_audit.from_csv(header + b"a,x,1\nb,y,3\na,y,1\nb,x,2\n", 1)
        self.assertEqual((r["decisions"], r["cutoff_ties"], r["constant"]), (2, 1, 1))
        for bad in (
            b"",
            b"a,x,NaN\na,y,2",
            b"a,x,inf\na,y,2",
            b"a,x,1\na,x,2",
            b"a,y,2",
            b"a,,2\na,x,1",
        ):
            with self.assertRaises(ValueError):
                rank_audit.from_csv(header + bad, 1)

    def test_rolling_signal_matches_scalar_oracle(self):
        rng = np.random.default_rng(128)
        panel = rng.lognormal(size=(140, 10, 3))
        altered = panel.copy()
        altered[70:] = rng.lognormal(size=altered[70:].shape)
        for mode in ("trailing", "cross"):
            for alpha in (2, 3):
                f = study.signal(panel, mode, alpha)
                np.testing.assert_array_equal(
                    study.signal(altered, mode, alpha)[36:70], f[36:70]
                )
                for i in [36, 100]:
                    left, right = [], []
                    for t in range(i - (5 if alpha == 2 else 9), i + 1):

                        def values(j):
                            o, c, v = panel[j].T
                            if alpha == 3:
                                return o, v
                            return np.log(v / panel[j - 2, :, 2]), (c - o) / o

                        for axis, history in enumerate((left, right)):
                            pool = (
                                values(t)[axis]
                                if mode == "cross"
                                else [values(j)[axis][1] for j in range(t - 23, t + 1)]
                            )
                            history.append(sum(x <= values(t)[axis][1] for x in pool))
                    self.assertAlmostEqual(f[i, 1], -np.corrcoef(left, right)[0, 1])

    def test_transaction_cost_and_drift(self):
        w = np.full((2, 2), 0.5)
        r = np.array([[0, 1], [0, 0]])
        # Buy 1. Drift to 1/3 and 2/3. Rebalance both legs. Sell 1.
        p = study.performance(w, r)
        self.assertAlmostEqual(p["one_way_volume_per_hour"], 7 / 6)
        self.assertAlmostEqual(p["bps"]["5"], 2500 - 5 * 7 / 6)

    def test_no_implicit_alpha_from_a_tie(self):
        base = Path(study.__file__).parent
        results = json.loads((base / "summary.json").read_text())
        audit = json.loads((base / "order.json").read_text())
        self.assertEqual(
            study.summarize(list(results["months"].values())), results["summary"]
        )
        for year, data in audit.items():
            for key, entry in data.items():
                self.assertAlmostEqual(
                    entry["net5"][0],
                    results["months"][year]["strategies"][key]["bps"]["5"],
                )
            self.assertEqual(data["3_cross"]["audit"]["disjoint_on_reversal"], 681)
            self.assertEqual(results["months"][year]["strategies"]["3_cross"]["ic"], 0)
