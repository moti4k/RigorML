import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml_system import lab, lab_agents, lab_policy, evolution, fewshot
from ml_system.challenge import Run
from ml_system.recipes import BANK
from ml_system.sealed import read


class LabTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.folder = self.work / "study"
        self.csv = self.work / "train.csv"
        rng = np.random.default_rng(16)
        x = rng.normal(size=216)
        pd.DataFrame(dict(x=x, z=rng.uniform(size=len(x)), y=x**2,
                          device=np.repeat(np.arange(36), 6))).to_csv(self.csv, index=False)
        self.cfg = dict(task=dict(target="y", metric="rmse", group="device", split="group", name="units"),
                        brief="Estimate a real response on previously unseen devices.", folds=2, max_fits=9)

    def test_packets_avoid_crosstalk(self):
        profile = dict(rows=80, traits=["time-order"], metric="rmse", split="time", task="regression",
                       family="devices", observations=[{"summary": "different support by device"}])
        with patch("ml_system.semantic.retrieve", return_value=[dict(id="secret-idea", method="tree",
                                                                   title="Canary", source="some_url")]):
            pair = lab_agents.packets("test", profile, {"hist_ordinal": BANK[2]},
                                     {"lessons": [{"recipe": "secret", "gain": 1}]}, [], route_mode="static")
        self.assertNotIn("secret", json.dumps(pair["a"]))
        self.assertNotIn("Canary", json.dumps(pair["a"]))
        self.assertIn("Canary", json.dumps(pair["b"]))
        pair["b"]["traits"].append("new")
        self.assertNotIn("new", pair["a"]["traits"])
        with patch("ml_system.lab_agents.codex", return_value=(
                dict(recipe="hist_ordinal", reference="secret-idea"), {})):
            with self.assertRaises(ValueError):
                lab_agents.propose(pair["a"], "a", {"hist_ordinal": BANK[2]}, engine="codex")

    def test_new_entities_in_future_windows(self):
        time = np.repeat(np.arange(100), 2)
        frame = pd.DataFrame(dict(t=time, sensor=np.arange(200), y=time+.1,
                                  id=np.where(np.arange(200) % 2, time, -1), label_time=time+1))
        cfg = lab.policy.contract(dict(task=dict(name="new", target="y", metric="rmse", split="time",
                                                group="id", time="t", gap=1), label_end="label_time"), frame)
        parts, folds = lab.policy.partition(frame, cfg)
        groups = [set(frame.id.iloc[r]) for r in parts.values()]
        self.assertTrue(all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i)))
        dev = frame.iloc[parts["dev"]]
        for a, b in folds:
            self.assertLess(dev.iloc[a].label_time.max(), dev.iloc[b].t.min())
            self.assertTrue(set(dev.iloc[a].id).isdisjoint(dev.iloc[b].id))
        ids = lab.policy.grouped_time_blocks([0, 1, 1, 2, 3], [1, 1, 3, 3, 4])
        self.assertEqual(len(set(ids)), 2)
        with self.assertRaisesRegex(ValueError, "newly observed"):
            lab.policy.partition(frame.assign(id=1), cfg)

    def test_excluding_retrieval_and_branches(self):
        for branches in ("a", "both", "b"):
            path = self.work / branches
            with patch("ml_system.semantic_catalog.allowed_rows") as rows, patch("ml_system.semantic.retrieve") as query:
                lab.begin(path, self.csv, self.cfg, family="devices", mode="phases",
                          branches=branches, retrieval=(branches == "a"))
                lab.resume(path, "packets")
                context = read(path / "packets.json")["packets"]
                self.assertEqual(set(context), set("ab" if branches == "both" else branches))
                if "b" in context:
                    self.assertEqual(context["b"]["evidence"], [])
                self.assertIsNone(read(path / "run.json")["lab"]["snapshot"]["catalog"])
                rows.assert_not_called()
                query.assert_not_called()
                if branches == "a":
                    report = lab.resume(path)
                    self.assertEqual(lab.resume(path, "verify"), report)
                    self.assertEqual(set(read(path / "frozen.json")["proposals"]), {"a"})
                    self.assertFalse((path / "proposal-b.json").exists())
                    self.assertEqual(report["fits_charged"], 9)
        with self.assertRaisesRegex(ValueError, "retrieval"):
            lab.begin(self.folder, self.csv, self.cfg, family="devices", branches="a",
                      history=[{"test": "prior"}], mode="phases")

    def test_one_clean_rescue_with_no_holdout_or_draft(self):
        with self.assertRaisesRegex(ValueError, "hosted"):
            lab.begin(self.folder, self.csv, self.cfg, family="units", models={"rescue": "strong"})
        lab.begin(self.folder, self.csv, self.cfg, family="units", engine="codex",
                  mode="phases", models={"rescue": "strong"})
        run = Run(self.folder)
        options = {r.name: r for r in BANK}
        original, alternative = list(options)[:2]
        stop = dict(recipe=original, utility={"weak": -1})
        with patch.object(lab_agents, "codex") as call:
            unchanged = dict(stop, utility={"good": 1})
            self.assertEqual(lab.reconsider(run, options, set(options), unchanged), unchanged)
            call.assert_not_called()
            call.return_value = (dict(recipe=alternative, hypothesis="new", falsifier="flat"), {})
            request = lab.reconsider(run, options, set(options), stop)
            self.assertEqual(request["recipe"], alternative)
            self.assertEqual(set(call.call_args.args[0]), {"brief", "metric", "higher", "split", "scores", "options"})
            self.assertEqual(lab.reconsider(run, options, set(options), stop)["rescue"]["status"], "interrupted")
            call.assert_called_once()

    def test_control_reservation(self):
        with self.assertRaisesRegex(ValueError, "Reserve"):
            lab.begin(self.folder, self.csv, dict(self.cfg, max_fits=8), family="alpha", mode="phases")
        self.assertFalse(self.folder.exists())
        with self.assertRaisesRegex(ValueError, "isolation"):
            lab.begin(self.folder, self.csv, self.cfg, family="alpha", mode="phases", engine="author")

    def test_sharing_adaptive_selection_and_safety(self):
        proposals = {"a": {"recipe": "first"}, "b": {"recipe": "first"}}
        self.assertEqual(lab_policy.initial(proposals)[0]["authors"], ["a", "b"])
        proposals["b"]["recipe"] = "second"
        self.assertEqual(len(lab_policy.initial(proposals)), 2)
        pred = {"a": np.array([3, 5]), "b": np.array([6, 8]), "c": np.array([6, 2])}
        np.testing.assert_array_equal(lab_policy.mix(pred, "a+b+c"), [5, 5])
        with self.assertRaises(ValueError):
            lab_policy.mix(pred, "a+a")
        decision = {"reason": "insufficient_support"}
        slate = {"finalist": "a+b", "purpose": "production"}
        self.assertEqual(lab_policy.choose(slate, decision)["selected"], "control")
        slate["purpose"] = "contest"
        self.assertTrue(lab_policy.choose(slate, decision)["uncertain"])
        self.assertEqual(lab_policy.choose(slate, {"reason": "confirmation_failed"})["selected"], "control")

    def test_real_resume_output_and_tamper(self):
        lab.begin(self.folder, self.csv, self.cfg, family="sensor-a", purpose="contest", mode="phases")
        lab.resume(self.folder, "packets")
        run = Run(self.folder)
        self.assertEqual({"control"}, set(run.entries()))
        original = Run.data
        def dev_only(instance, role):
            self.assertEqual(role, "dev")
            return original(instance, role)
        with patch.object(Run, "data", dev_only):
            slate = lab.resume(self.folder, "development")
        self.assertEqual(len(slate["receipts"]), 3)
        self.assertFalse(run.decision.exists())
        self.assertFalse(run.report.exists())
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            lab.resume(self.folder, "verify")
        with self.assertRaisesRegex(ValueError, "belongs to Lab"):
            run.nominate()
        with patch.object(Run, "fit", side_effect=AssertionError("repeated fit")):
            report = lab.resume(self.folder)
            with patch.object(Run, "worker", side_effect=AssertionError("repeated scoring")):
                self.assertEqual(report, lab.resume(self.folder, "verify"))
        self.assertEqual(report["fits_charged"], 9)
        self.assertEqual(report["failed"], [])
        out = self.work / "predictions.csv"
        result = lab.predict(self.folder, self.csv, out)
        self.assertEqual(len(pd.read_csv(out)), result["rows"])
        (self.folder / "audit.npz").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "artifact"):
            lab.resume(self.folder, "verify")
        (self.folder / "proposal-a.json").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            lab.resume(self.folder, "verify")

    def test_fewshot(self):
        rng = np.random.default_rng(302)
        x = rng.normal(size=(45, 5))
        classes, probs, weights = fewshot.solve(x, np.arange(45) % 3, x[:2], 42)
        np.testing.assert_array_equal(classes, [0, 1, 2])
        np.testing.assert_allclose(probs.sum(1), 1.)
        self.assertTrue(all(w >= 0 for w in weights.values()))

    def test_sources_and_registered_limits(self):
        case = dict(family="a", csv=str(self.csv), config=self.cfg)
        copy = self.work / "renamed.csv"
        pd.read_csv(self.csv, float_precision="round_trip").iloc[::-1, ::-1].to_csv(copy, index=False)
        other = dict(case, family="b", csv=str(copy))
        plan = dict(research=[case], purpose="contest", cycles=[dict(level="knowledge", cases=[other])],
                    max_fits=27, minimum=.002, severe=.03)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            evolution.register(plan)
        pd.DataFrame(dict(y=np.arange(80), x=np.arange(80))).to_csv(copy, index=False)
        with self.assertRaisesRegex(ValueError, "budget"):
            evolution.register(dict(plan, max_fits=26))
        self.assertEqual(evolution.register(plan)["reserved_fits"], 27)
        other["related"] = ["A"]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            evolution.register(plan)

    def test_promotion_specialization_and_rollback(self):
        def row(family):
            return dict(family=family, eligible=True, old=.71, new=.75, higher=True)
        records = [row("a") for _ in range(25)]
        self.assertFalse(evolution.evaluate(records, .001, .03)["accept"])
        good = [row(str(i)) for i in range(6)]
        self.assertTrue(evolution.evaluate(good, .001, .03)["accept"])
        self.assertFalse(evolution.evaluate(good, .001, .03, specialized=True)["accept"])
        mixed = good + [dict(row("other"), new=.71, eligible=False)]
        self.assertTrue(evolution.evaluate(mixed, .001, .03, specialized=True)["accept"])
        self.assertFalse(evolution.evaluate(good+[dict(row("other"), new=0.)], 0, .03)["accept"])
        self.assertFalse(evolution.evaluate(good+[dict(error="interrupted")], 0, .03)["accept"])
        (self.work / "events").mkdir()
        events = []
        first = evolution.append(self.work, events, evolution.START, action="baseline")
        custom = {**evolution.START, "specialists": {"group": {"components": 2, "lineage": ["family"]}}}
        evolution.append(self.work, events, custom, action="promote")
        self.assertEqual(evolution.current(self.work, self.cfg, "elsewhere")["components"], 2)
        with self.assertRaisesRegex(ValueError, "family"):
            evolution.current(self.work, self.cfg, "family")
        evolution.rollback(self.work, first["version"])
        self.assertEqual(evolution.current(self.work, self.cfg, "elsewhere"), lab.BASE)
        record = self.work / "events/000001.json"
        record.write_text(json.dumps({**read(record), "action": "edited"}))
        with self.assertRaisesRegex(ValueError, "chain"):
            evolution.records(self.work)

    def test_proposer_compares_children(self):
        lessons = [dict(recipe="lab_shape", family="source", gain=.1)]
        old, new, proposed = evolution.variant(lab.BASE, lessons, "proposer")
        self.assertNotEqual(old, new)
        self.assertNotEqual(proposed, old)
        self.assertEqual(old["lessons"][0]["recipe"], "lab_shape")
        self.assertEqual(new["skill"]["prefer"], ["lab_shape"])
        self.assertEqual(lab.BASE["lessons"], [])


if __name__ == "__main__":
    unittest.main()
