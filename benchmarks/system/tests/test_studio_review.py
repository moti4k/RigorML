"""Only pinned local aggregates may enter the continuation dashboard."""

import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import urlopen

from ml_system.auto import continuation, paired_oof, prior_work
from ml_system.studio import review, runtime, server


class StudioReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "private.json"
        project = self.root / "work"
        project.mkdir()
        (project / "log_private.log").write_text("out of memory PRIVATE")
        (project / "private_train.py").write_text("m.fit(X_test)")
        rows = []
        for i, (before, after) in enumerate([(3, 2), (4, 5), (5, 5)]):
            for method, score in (("private_base", before), ("private_alt", after)):
                rows.append(
                    dict(
                        method=method,
                        status="ok",
                        seed=1,
                        fold=i,
                        metric="rmse",
                        score=score,
                        data_id="private_data",
                        split_id="s",
                        evaluator="eval",
                        panel="dev",
                        direction="min",
                    )
                )
        rows.extend(
            [
                dict(rows[-1], status="failed"),
                dict(rows[-1], panel="test", score=782.42),
            ]
        )
        (project / "trials.json").write_text(json.dumps(rows))
        d = prior_work.inspect(project, "general")
        control = "private_base"
        d.update(
            schema="rigorml.continue/1",
            context=dict(control=control, metric="rmse"),
            changes=None,
            claims=["PRIVATE"],
            inspect=continuation.diagnose(d),
            comparison=continuation.contrast(d["trials"], control, "rmse"),
        )
        self.data = d

    def attach(self, names=False):
        raw = json.dumps(self.data).encode()
        self.file.write_bytes(raw)
        return self.file, hashlib.sha256(raw).hexdigest(), names

    def test_comparisons_and_privacy(self):
        out = review.snapshot(self.attach())
        self.assertNotIn("private", json.dumps(out).lower())
        self.assertNotIn("782.42", json.dumps(out))
        self.assertEqual(out["pending"], {"held-name-in-fit": 1, "memory": 1})
        self.assertEqual((out["failed"], out["excluded"]), (1, 2))
        row = out["pairs"][0]
        self.assertEqual((row["wins"], row["ties"], row["losses"]), (1, 1, 1))
        self.assertEqual(row["scores"], dict(before=4, after=4, worst=-1))
        self.assertIsNone(row["method"])
        self.assertFalse(row["higher"])
        named = review.snapshot(self.attach(True))
        self.assertEqual(named["pairs"][0]["method"], "private_alt")
        self.assertNotIn("private_data", json.dumps(named))

    def test_independent_integrity(self):
        self.assertIsNone(review.snapshot(None))
        attachment = self.attach()
        self.file.write_text("{}")
        self.assertEqual(review.snapshot(attachment), {"error": True})
        self.file.unlink()
        self.assertEqual(review.snapshot(attachment), {"error": True})
        self.assertFalse(review.snapshot(self.attach()).get("error"))
        self.data["comparison"]["groups"][0]["comparisons"][0]["wins"] = 3
        self.assertEqual(review.snapshot(self.attach()), {"error": True})

    def test_link_requires_confirmed_choice(self):
        run = dict(kind="choice", receipt="1" * 64, state="unconfirmed")
        self.data["runs"] = [run]
        study = {"receipt": run["receipt"]}
        self.assertFalse(review.snapshot(self.attach(), study)["linked"])
        run["state"] = "local-match"
        self.assertTrue(review.snapshot(self.attach(), study)["linked"])
        self.assertFalse(
            review.snapshot(self.attach(), {"receipt": "2" * 64})["linked"]
        )
        self.assertIsNone(review.snapshot(self.attach())["linked"])

    def test_oof_gate(self):
        f = self.root / "rows.csv"
        f.write_text(
            ",".join(paired_oof.FIELDS)
            + "\n"
            + "\n".join(
                f"d,s,5,private_base,private_other,oof,accuracy,private_{i},{i % 2},y,{prediction},y"
                for i, prediction in enumerate(("y", "x", "y"))
            )
        )
        oof = paired_oof.assess(f, 3, control="private_base", metric="accuracy")
        self.data.update(
            context=dict(control="private_base", metric="accuracy"),
            comparison=continuation.contrast(
                self.data["trials"], "private_base", "accuracy"
            ),
            paired_oof=oof,
        )
        out = review.snapshot(self.attach())
        self.assertNotIn("private", json.dumps(out))
        self.assertFalse(out["oof"]["confirm"])
        self.assertEqual(out["oof"]["better"], 1)
        oof["next"] = "confirm_on_fresh_units"
        self.assertEqual(review.snapshot(self.attach()), {"error": True})

    def test_live_api(self):
        home = runtime.dbdir(self.root / "home")
        with server.make_server(home, 0, {}, False, history=self.attach()) as srv:
            task = threading.Thread(target=srv.serve_forever)
            task.start()
            try:

                def load():
                    with urlopen(
                        f"http://127.0.0.1:{srv.server_port}/api/state", timeout=10
                    ) as r:
                        return json.load(r)

                state = load()
                self.assertIsNone(state["control"])
                self.assertNotIn("private", json.dumps(state["history"]))
                self.assertEqual(state["history"]["trials"], 8)
                self.file.write_text("changed")
                self.assertEqual(load()["history"], {"error": True})
            finally:
                srv.shutdown()
                task.join()
