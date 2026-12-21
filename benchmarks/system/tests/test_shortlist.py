"""Small closed-form development examples. No sessions, account access or network."""

from math import log, sqrt
import unittest

from ml_system.auto import refit_choice, shortlist, team
from benchmarks.system.tests.test_team import EXAMPLE
from benchmarks.system.tests.test_team_effort import catalog


def pilot():
    return team.parse(EXAMPLE.with_name("pilot-table.json"))


class ChoiceTests(unittest.TestCase):
    def test_complement_despite_no_single_gain(self):
        v = shortlist.analyze(pilot())
        self.assertEqual(v["shortlist"][0]["model"], "lag")
        self.assertEqual(v["shortlist"][0]["partners"], ["ridge"])
        self.assertAlmostEqual(v["shortlist"][0]["criterion"], 0)
        self.assertEqual(v["candidates"]["lag"]["gain"], 0)
        self.assertEqual(v["candidates"]["boost"]["losses"], 1)
        self.assertEqual(v["candidates"]["boost"]["worst_block"], 4)
        self.assertAlmostEqual(v["candidates"]["boost"]["largest_harm_share"], 1)
        self.assertEqual(v["candidates"]["boost"]["reversals"], 1)

    def test_order_invariant_and_weighted(self):
        d = pilot()
        d["rows"][-1][1] = "e"
        a = shortlist.analyze(d)
        d["predictions"] = dict(reversed(list(d["predictions"].items())))
        self.assertEqual(a, shortlist.analyze(d))
        self.assertAlmostEqual(a["control_loss"], sqrt((7 * 4 + 9) / 8))
        self.assertEqual(a["block_rows"], [2, 2, 2, 1, 1])

    def test_dominant_and_unbalanced(self):
        base, leave = shortlist._scores([1e90, 4, 50], [2, 1, 2], False)
        self.assertAlmostEqual(base, sqrt(1e90 / 5))
        self.assertAlmostEqual(leave[0], sqrt(54 / 3))

    def test_probability_scale(self):
        d = pilot()
        d["metric"] = "log_loss"
        d["rows"] = [["k", "a", 1], ["l", "b", 0]]
        d["predictions"] = {"ridge": [0.2, 0.3], "other": [0.6, 0.1]}
        r = shortlist.analyze(d)
        self.assertAlmostEqual(
            r["candidates"]["other"]["loss"], -(log(0.6) + log(0.9)) / 2
        )
        d["predictions"]["other"][0] = 1
        with self.assertRaises(ValueError):
            shortlist.analyze(d)

    def test_coverage_and_boundary(self):
        d = pilot()
        for bad in (
            dict(scope="final"),
            dict(audit=[]),
            dict(goal=" "),
            dict(control="x"),
            dict(metric="auc"),
            dict(rows=[]),
            dict(predictions={"x": []}),
            dict(rows=d["rows"][:7]),
        ):
            with self.assertRaises(ValueError):
                shortlist.analyze(d | bad)
        for v in (None, float("nan"), False, -float("inf")):
            d = pilot()
            d["predictions"]["lag"][3] = v
            with self.assertRaises(ValueError):
                shortlist.analyze(d)
        for col in (0, 1):
            d = pilot()
            d["rows"][-1][col] = d["rows"][0][col]
            with self.assertRaises(ValueError):
                shortlist.analyze(d)

    def test_small_randomization_and_global_null(self):
        d = pilot()
        with self.assertRaisesRegex(ValueError, "ordered"):
            shortlist.analyze(d, sign_symmetry=True)
        self.assertIsNone(shortlist.analyze(d)["sign_test"])
        # Exact two-sided extreme by including both directions in the family.
        self.assertAlmostEqual(
            shortlist._signs([[1] * 6, [-1] * 6])["global_p"], 2 / 64
        )
        self.assertEqual(shortlist._signs([[0] * 6])["global_p"], 1)
        self.assertEqual(shortlist._signs([[1] * 6, [1] * 6])["global_p"], 1 / 64)
        self.assertEqual(shortlist._signs([[1] * 13]), shortlist._signs([[1] * 13]))
        self.assertFalse(shortlist._signs([[1] * 13])["exact"])
        d["split"] = "grouped"
        d["predictions"]["lag"] = [r[-1] for r in d["rows"]]
        self.assertEqual(
            shortlist.analyze(d, sign_symmetry=True)["sign_test"]["reference_count"], 16
        )

    def test_refit_requires_identical_rows(self):
        d = pilot()
        later = team.parse(EXAMPLE.with_name("refit-table.json"))
        v = refit_choice.compare(d, later)
        self.assertEqual(v["choices"]["recent"], "boost")
        self.assertEqual(v["choices"]["minimax"], "boost")
        # A later winner can still have greater worst excess over its two fits.
        a = refit_choice.choose({"x": 4, "y": 1}, {"x": 1, "y": 2})
        self.assertEqual((a["recent"], a["minimax"]), ("x", "y"))
        later["rows"][1][-1] += 1
        with self.assertRaisesRegex(ValueError, "same"):
            refit_choice.compare(d, later)
        with self.assertRaises(ValueError):
            refit_choice.choose({"x": 1}, {"y": 2})
        with self.assertRaises(ValueError):
            refit_choice.choose({"y": -1}, {"y": 2})

    def test_reviewer_only(self):
        card = team.parse(EXAMPLE)
        d = pilot()
        d["rows"][0][0] = "private-row"
        spec = team.prepare(card, pilot_table=d, structure="separable", tokens=None)
        self.assertEqual(spec["profile"], "team")
        for role in spec["settings"]:
            packet = team.request(spec, role, {})["packet"]
            self.assertEqual("development_review" in packet, role in ("critic", "lead"))
            self.assertNotIn("private-row", team.compact(packet))
            self.assertNotIn("predictions", team.compact(packet))
            if role in spec["waves"][0]:
                self.assertNotIn("stalled", team.compact(packet))
        self.assertNotIn("pilot_review", team.summary(spec))
        spec = team.prepare(card, pilot_table=d, structure="sequential", tokens=None)
        self.assertEqual(spec["profile"], "deep")
        with self.assertRaisesRegex(ValueError, "Blind"):
            team.prepare(
                card | dict(mode="blind", notes=[]), tokens=None, pilot_table=d
            )
        for field in ("goal", "metric"):
            with self.assertRaisesRegex(ValueError, "matching"):
                team.prepare(card, tokens=None, pilot_table=d | {field: "x"})

    def test_review_budget_and_explicit_overrides(self):
        card = team.parse(EXAMPLE) | dict(signals=["conflict", "fragile"], notes=[])
        kw = dict(model="primary", catalog=catalog(), structure="sequential")
        before = team.prepare(card, tokens=None, **kw)
        cap = before["tokens"] - 1
        plain = team.prepare(card, tokens=cap, **kw)
        saved = team.prepare(card, tokens=cap, preserve_review=True, **kw)
        self.assertEqual(plain["profile"], "quick")
        self.assertEqual(saved["profile"], "deep")
        self.assertEqual(saved["settings"]["lead"], before["settings"]["lead"])
        self.assertLessEqual(sum(saved["allowances"].values()) + saved["reserve"], cap)
        self.assertNotEqual(saved["settings"]["solver"], before["settings"]["solver"])
        card["roles"] = {k: dict(reasoning="ultra") for k in ("solver", "critic")}
        explicit = team.prepare(card, tokens=cap, preserve_review=True, **kw)
        self.assertEqual(explicit["settings"]["solver"]["reasoning"], "ultra")
        self.assertEqual(explicit["profile"], "quick")
        for priority in ("quality", "balanced", "fast"):
            override = team.prepare(
                card, tokens=None, priority=priority, profile="quick", **kw
            )
            self.assertEqual(override["profile"], "quick")


class ArchivedChoiceTests(unittest.TestCase):
    def results(self, group):
        from benchmarks.system.auto.shortlist import report

        root = EXAMPLE.parents[2] / "benchmarks/system/auto/shortlist/results"
        receipt = {
            "a": "3ae3d686836e89ba85afb40eadfd42070bb8478f9686ddd34c6f3a63ae6b2c6c",
            "b": "0b0cd029bb4b4c55f518593bc4560010f29b30ee951e405a8fcd64662d4afcb2",
        }[group]
        return report.verified(
            *(
                root / f"{group}-{stage}.json"
                for stage in ("pilot", "decide", "assess")
            ),
            receipt,
        )

    def test_receipts_and_opportunity_loss(self):
        for group, n in (("a", 12), ("b", 8)):
            r = self.results(group)
            self.assertEqual(len(r["tasks"]), n)
            for task in r["tasks"].values():
                for pool in task["slots"].values():
                    for row in pool.values():
                        self.assertGreaterEqual(row["omitted"], 0)
                        self.assertGreaterEqual(row["selection"], 0)
                        self.assertAlmostEqual(
                            row["omitted"] + row["selection"], row["regret"]
                        )
                self.assertEqual(
                    len(
                        {
                            t["method"]
                            for k, t in task["slots"]["6"].items()
                            if k != "random"
                        }
                    ),
                    1,
                )
            self.assertEqual(
                r["by_slots"]["2"]["score"]["robust_against"],
                dict(win=2, tie=n - 3, loss=1),
            )

    def test_published_table(self):
        text = (
            EXAMPLE.parents[2]
            .joinpath("benchmarks/system/auto/shortlist/README.md")
            .read_text()
        )
        for code, label in (("a", "Initial 12"), ("b", "Additional 8")):
            out = self.results(code)
            for slots in ("1", "2", "4"):
                block = out["by_slots"][slots]
                values = " | ".join(
                    f"{block[k]['median_regret']:.2%}"
                    for k in ("score", "pairs", "robust", "fixed", "random")
                )
                self.assertIn(f"| {label} | {slots} | {values} |", text)
            for k in ("mean_omitted", "mean_selection"):
                value = out["by_slots"]["2"]["robust"][k]
                self.assertIn(f"{100*value:.2f}", text)

    def test_mixed_transfer(self):
        r = self.results("b")
        self.assertEqual(r["robust_change"]["2_vs_1"], {"win": 1, "tie": 3, "loss": 4})
        self.assertEqual(r["stability"]["minimax"]["win"], 1)
        self.assertEqual(r["stability"]["minimax"]["loss"], 1)

    def test_null_orbit(self):
        from benchmarks.system.auto.shortlist import controls

        out = controls.check()
        self.assertEqual(out["global_rejections"], 9)
        self.assertEqual(out["uncorrected_any"], 27)
