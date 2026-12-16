"""Exercise label isolation, receipt checks, original forecasts and cross-domain claims."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from ml_system.auto import brief, knowledge, mechanisms, mix, open_search as engine, portfolio, tracker
from ml_system.auto.seal import load, sha


class OpenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "data.csv"
        self.card = dict(
            family="example",
            domain="physics",
            unit="pair",
            goal="forecast",
            known_at="before",
            failure_cost="error",
            data_origin="generated",
            trials=8,
            seconds=120,
            contract=dict(task="regression", metric="rmse", target="target", split="group", group="group"),
        )
        rng = np.random.default_rng(42)
        self.x = pd.DataFrame(
            dict(a=rng.normal(size=1200), b=rng.normal(size=1200), group=np.repeat(np.arange(120), 10))
        )
        a, b = self.x.a, self.x.b
        self.x["target"] = a * b / (1 + a * a + b * b) + rng.normal(scale=0.02, size=len(a))
        self.x.to_csv(self.path, index=False)
        self.run = self.root / "run"

    def test_table_receipt_is_private_and_bound_to_the_run(self):
        self.x["group_label"] = "private label"
        self.x.loc[1, "group_label"] = None
        self.x.to_csv(self.path, index=False)
        _, pin = engine.table_receipt(self.path)
        self.assertNotIn("private", json.dumps(pin))
        self.assertNotIn("group_label", json.dumps(pin))
        self.assertNotIn(str(self.path), json.dumps(pin))
        card = dict(self.card, csv_receipt=pin)
        exchange = self.root / "exchange"
        engine.export(exchange, self.path, card)
        self.assertEqual(json.loads((exchange / "schema.json").read_bytes())["csv_precision"], "round_trip")
        for changed in (dict(parsed="0" * 64), dict(file="0" * 64), dict(rows=0), dict(precision="fast")):
            with self.assertRaises(ValueError):
                engine.design(self.path, dict(card, csv_receipt=dict(pin, **changed)))
        self.x.loc[1, "group_label"] = "new"
        self.x.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "parsed table"):
            engine.freeze(self.run, self.path, card)
        self.assertFalse(self.run.exists())

    def test_table_receipt_detects_float_conversion_and_replays(self):
        self.x.loc[0, "a"] = 0.12345678901234567
        self.x.to_csv(self.path, index=False)
        parsed, pin = engine.table_receipt(self.path)
        self.assertEqual(self.x.a[0], parsed.a[0])
        self.assertNotEqual(pin["parsed"], engine.table_receipt(self.path, "default")[1]["parsed"])
        card = dict(self.card, csv_receipt=pin)
        receipt = engine.freeze(self.run, self.path, card)
        self.assertEqual(load(self.run / "choice.json", receipt)["card"]["csv_receipt"], pin)
        self.assertIn("scores", engine.audit(self.run, self.path, receipt))

    def test_parity_checks_alignment_without_targets(self):
        exchange = self.root / "exchange"
        pin = engine.export(exchange, self.path, self.card)
        a = pd.read_csv(exchange / "query.csv")[["token"]]
        a["prediction"] = np.arange(len(a)) / 10
        first, second = self.root / "one.csv", self.root / "two.csv"
        a.to_csv(first, index=False)
        a.iloc[::-1].to_csv(second, index=False)
        self.path.unlink()
        self.assertTrue(engine.parity(exchange, pin, first, second, 0)["ok"])
        a.loc[1, "prediction"] += .25
        a.to_csv(second, index=False)
        delta = engine.parity(exchange, pin, first, second, .1)
        self.assertEqual(delta["outside"], 1)
        self.assertFalse(delta["ok"])
        self.assertIsNone(delta["changed_classes"])
        for bad in [float("nan"), -1, float("inf")]:
            with self.assertRaises(ValueError):
                engine.parity(exchange, pin, first, second, bad)
        a.loc[1, "token"] = a.loc[0, "token"]
        a.to_csv(second, index=False)
        with self.assertRaisesRegex(ValueError, "query token"):
            engine.parity(exchange, pin, first, second, 0)

    def test_class_change_fails_within_tolerance(self):
        self.x.target = (self.x.target > 0).astype(int)
        self.x.to_csv(self.path, index=False)
        self.card["contract"].update(task="classification", metric="log_loss")
        exchange = self.root / "classification"
        pin = engine.export(exchange, self.path, self.card)
        a = pd.read_csv(exchange / "query.csv")[["token"]].assign(p0=.49, p1=.51)
        first, second = self.root / "one.csv", self.root / "two.csv"
        a.to_csv(first, index=False)
        a.loc[0, ["p0", "p1"]] = [.51, .49]
        a.to_csv(second, index=False)
        result = engine.parity(exchange, pin, first, second, .03)
        self.assertFalse(result["ok"])
        self.assertEqual((result["outside"], result["changed_classes"]), (0, 1))
        with self.assertRaises(ValueError):
            engine.parity(exchange, "0" * 64, first, second, 0)
        (exchange / "fit.csv").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Exchange changed"):
            engine.parity(exchange, pin, first, second, 0)

    def test_synthesis_recovers_pair_and_checks_both_ablations(self):
        r = engine.freeze(self.run, self.path, self.card)
        choice = load(self.run / "choice.json", r)
        self.assertEqual(choice["formula"]["primitive"], "coupling")
        self.assertEqual(choice["formula"]["normalizer"], "local")
        self.assertEqual(choice["selected"], "joint")
        report = engine.audit(self.run, self.path, r)
        self.assertEqual(report, engine.audit(self.run, self.path, r))
        self.assertGreater(report["comparisons"][-1]["ci95"][0], 0)
        self.assertLess(report["scores"]["joint"], report["scores"]["boost"])
        with self.assertRaises(ValueError):
            mix.freeze(self.run, self.path, r)

    def test_held_targets_cannot_change_predictions_or_proposal(self):
        card = self.card
        d = engine.design(self.path, card)
        r = engine.freeze(self.run, self.path, card)
        self.x.loc[d.audit, "target"] += 100
        self.x.to_csv(self.path, index=False)
        p = self.root / "second"
        other = engine.freeze(p, self.path, card)
        a, b = load(self.run / "choice.json", r), load(p / "choice.json", other)
        for k in ("formula", "selected", "check", "forecasts"):
            self.assertEqual(a[k], b[k])
        with self.assertRaisesRegex(ValueError, "Changed data"):
            engine.audit(self.run, self.path, r)

    def test_external_only_accepts_new_domain_and_scrambled_tokens(self):
        x = self.root / "design"
        self.x["string"] = "native only"
        self.x.to_csv(self.path, index=False)
        engine.export(x, self.path, self.card)
        frame = pd.read_csv(x / "query.csv")
        self.assertNotIn("target", frame)
        self.assertFalse(set(pd.read_csv(x / "fit.csv")["__unit"]) & set(frame["__unit"]))
        code = self.root / "external.py"
        code.write_text("raise RuntimeError('Never import this file')")
        entries = []
        for k, v in (("original", 0.0), ("equation", frame.a * frame.b / (1 + frame.a**2 + frame.b**2))):
            csv = self.root / (k + ".csv")
            frame[["token"]].assign(prediction=v).iloc[::-1].to_csv(csv, index=False)
            entries.append((k, code, csv))
        r = engine.freeze(self.run, self.path, self.card, entries, "original", False)
        report = engine.audit(self.run, self.path, r, entries)
        self.assertEqual(report["selected"], "equation")
        self.assertLess(report["scores"]["equation"], 0.04)
        code.write_text("changed")
        with self.assertRaisesRegex(ValueError, "external input"):
            engine.audit(self.run, self.path, r, entries)
        frame = frame.iloc[:-1]
        frame[["token"]].assign(prediction=1).to_csv(entries[0][2], index=False)
        with self.assertRaisesRegex(ValueError, "token"):
            engine.native(entries[0], engine.design(self.path, self.card))

    def test_probability_shape_and_alignment(self):
        self.x.target = (self.x.target > 0).astype(int)
        self.x.to_csv(self.path, index=False)
        self.card["contract"].update(task="classification", metric="log_loss")
        d = engine.design(self.path, self.card)
        csv = self.root / "ext.csv"
        p = pd.DataFrame(dict(token=engine.tokens(d), p0=0.4, p1=0.6))
        for bad in (
            p.assign(p0=0.2),
            p.assign(p0=-1.0, p1=2.0),
            p.assign(token="dup"),
            p.assign(p0=np.nan),
        ):
            bad.to_csv(csv, index=False)
            with self.assertRaises(ValueError):
                engine.native(("model", __file__, csv), d)
        p.to_csv(csv, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            engine.compute(d, self.card, [("m", __file__, csv)] * 2, "m", False)

    def test_vote_preserves_clone_mass_and_replays(self):
        d = engine.design(self.path, self.card)
        bank = dict(a=np.zeros((len(d.check), 1)), b=np.ones((len(d.check), 1)))
        w = portfolio.weights(d, self.card, bank)
        v = portfolio.weights(d, self.card, dict(**bank, copy=bank["a"]))
        self.assertEqual(w, {"a": 1.0})
        self.assertEqual(v, {"a": 0.5, "copy": 0.5})
        with self.assertRaises(ValueError):
            portfolio.blend(bank, {"a": 1.2, "b": -0.2})
        r = engine.freeze(self.run, self.path, self.card)
        m = mix.freeze(self.run, self.path, r)
        report = mix.audit(self.run, self.path, m)
        self.assertEqual(report, mix.audit(self.run, self.path, m))
        self.assertLess(report["score"], 0.06)
        (self.run / "allocation.json").write_text("{}")
        with self.assertRaises(ValueError):
            mix.audit(self.run, self.path, m)

    def test_temporal_gap_and_small_group(self):
        self.x = self.x.rename(columns={"group": "time"})
        self.x.to_csv(self.path, index=False)
        c = self.card["contract"]
        c.pop("group")
        c.update(time="time", gap=2, split="time")
        d = engine.design(self.path, self.card)
        self.assertEqual(d.roles["gap_rows"], 40)
        rng = np.random.default_rng(5)
        bank = {k: rng.normal(size=(len(d.check), 1)) for k in "ab"}
        w = portfolio.weights(d, self.card, bank)
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertEqual(w, portfolio.weights(d, self.card, bank))
        d.check = d.check[:30]
        with self.assertRaises(ValueError):
            portfolio.weights(d, self.card, {k: x[:30] for k, x in bank.items()})

    def test_card_budget_and_degenerate_columns(self):
        with self.assertRaisesRegex(ValueError, "Reserve"):
            engine.freeze(self.run, self.path, dict(self.card, trials=5))
        with self.assertRaises(ValueError):
            mechanisms.invent(np.ones((100, 2)), np.ones((100, 1)), 77)
        self.assertFalse(self.run.exists())

    def test_original_brief_and_exclusions(self):
        spec = brief.start("unusual reward", "missing", "general", "blind")
        self.assertEqual(spec["routes"][0]["path"], "native")
        self.assertTrue(spec["questions"])
        self.assertFalse(any(c["queries"] for c in spec["channels"].values()))
        data = knowledge.graph(exclude=["DIGITS"])
        self.assertNotIn("digits", {n.get("family") for n in data["nodes"]})
        ids = {n["id"] for n in data["nodes"]}
        for edge in data["edges"]:
            self.assertIn(edge["source"], ids)
            self.assertIn(edge["target"], ids)

    def test_costs_keep_diagnostic_and_real_fill_evidence_separate(self):
        from ml_system.auto.friction import summarize

        p = knowledge.PANEL
        study = json.loads((p / "results.json").read_bytes())
        cfg = json.loads(Path("examples/auto/market.json").read_bytes())["contract"]
        for k, r in study["audit"].items():
            primary = summarize(r, cfg, "flat")
            self.assertEqual(primary["assessment"], "inactive")
            self.assertIsNone(primary["fixed_action_break_even_fee_bps"])
            extra = summarize(r, cfg, "flat", "queue", unseen=True)
            self.assertEqual(extra["evidence_ceiling"], "E2")
            self.assertEqual(extra["positive_sessions"], 0)
            self.assertEqual(extra["fixed_action_break_even_fee_bps"] > 0, k in ("BTCUSDT", "ETHUSDT"))
            self.assertLess(extra["fixed_action_break_even_fee_bps"], cfg["fee_bps"])
            self.assertTrue(
                summarize(r, cfg, "flat", unseen=True)["evidence_ceiling"].startswith("E3 conditional")
            )
            with self.assertRaises(ValueError):
                summarize(r, dict(cfg, stress_fee_bps=cfg["fee_bps"]), "flat")

    def test_published_results_match_choices(self):
        p = knowledge.PANEL
        study = json.loads((p / "transfer.json").read_bytes())
        self.assertEqual(sha(p / "transfer.py"), study["protocol"])
        self.assertEqual(sha(Path(portfolio.__file__)), study["policy"])
        self.assertEqual(len(study["results"]), 48)
        self.assertEqual(len(study["means"]), 16)
        for task, m in study["means"].items():
            splits = [r for r in study["results"] if r["name"] == task]
            self.assertEqual(len({r["seed"] for r in splits}), 3)
            for k, v in m.items():
                self.assertAlmostEqual(v, np.mean([s["scores"][k] for s in splits]))

        def win(a, b):
            return Counter(np.sign(round(r[b] - r[a], 10)) for r in study["means"].values())

        self.assertEqual(win("direct", "guarded"), {1: 10, 0: 4, -1: 2})
        self.assertEqual(win("vote", "direct"), {1: 12, 0: 3, -1: 1})
        self.assertEqual(win("direct", "direct_local"), {1: 5, 0: 8, -1: 3})


class Progress(unittest.TestCase):
    def test_changed_evidence_reopens_a_check(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "progress"
            evidence = folder / "proof.txt"
            res = tracker.init(folder, [dict(id="01", area="research", check="test")])
            with self.assertRaises(ValueError):
                tracker.record(folder, res["receipt"], "01", "passed", "no files")
            evidence.write_text("a")
            update = tracker.record(folder, res["receipt"], "01", "passed", "verified", [evidence])
            self.assertTrue(update["complete"])
            with self.assertRaisesRegex(ValueError, "Stale"):
                tracker.record(folder, res["receipt"], "01", "open", "race")
            evidence.write_text("b")
            state = tracker.status(folder, update["receipt"])
            self.assertFalse(state["complete"])
            self.assertEqual(state["counts"], {"stale": 1})
            tracker.render(folder, state)
            self.assertIn("- [ ]", (folder / "PROGRESS.md").read_text())
            (folder / "events/000000.json").write_text("{}")
            with self.assertRaises((KeyError, ValueError)):
                tracker.status(folder, update["receipt"])

    def test_plan_and_chain_cannot_silently_shrink(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "progress"
            res = tracker.init(folder, [dict(id="01", area="test", check="first")])
            head = tracker.record(folder, res["receipt"], "01", "blocked", "needs data")["receipt"]
            (folder / "events/000000.json").unlink()
            with self.assertRaises(ValueError):
                tracker.status(folder, head)
            (folder / "checks.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "list changed"):
                tracker.status(folder)
