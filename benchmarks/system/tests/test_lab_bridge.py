from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from benchmarks.system import lab_ablation, lab_bridge
from ml_system import lab_agents, lab_models, lab_transfer as transfer
from ml_system.recipes import BANK
from ml_system.sealed import read
from ml_system.task import Task


ROOT = Path(__file__).resolve().parents[1]


class TransferTests(unittest.TestCase):
    def test_log_ratios(self):
        matrix = csr_matrix([[1, 0], [1, 0], [0, 1], [1, 1]])
        ratio = transfer.LogRatio().fit(matrix, [0, 0, 1, 1])
        np.testing.assert_allclose(ratio.weights_, np.log([.4/.75, .6/.25]))
        np.testing.assert_allclose(ratio.transform(matrix[-1:]).toarray()[0], ratio.weights_)
        with self.assertRaises(ValueError):
            transfer.LogRatio().fit(matrix, [1]*4)

    def test_fold_local_models_and_restore(self):
        reg = Task("numeric", "y", "rmse", "iid")
        cls = Task("numeric", "y", "log_loss", "iid")
        txt = Task("documents", "y", "accuracy", "iid", text="doc")
        numeric = pd.DataFrame(dict(x=np.arange(15.), z=[None, 0., 1.]*5))
        documents = pd.DataFrame(dict(doc=["aa xx", "ab yy", "ac zz"]*5))
        for task, x, spec in [(reg, numeric, transfer.SMOOTH), (cls, numeric, transfer.CLASS),
                              (txt, documents, transfer.TEXT)]:
            y = np.arange(15) % 3
            self.assertEqual(transfer.eligible(task, x), spec)
            model = lab_models.construct(task, spec.recipe, x, 12).fit(x, y)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.joblib"
                joblib.dump(model, path)
                other = joblib.load(path)
                np.testing.assert_allclose(other.predict(x), model.predict(x))
                if task.classification:
                    np.testing.assert_allclose(other.predict_proba(x).sum(axis=1), 1.)
        self.assertIsNone(transfer.eligible(reg, numeric.assign(other="unknown")))
        self.assertIsNone(transfer.eligible(reg, pd.DataFrame(dict(x=np.arange(2049)))))

    def test_scoped_permission_and_no_cross_talk(self):
        profile = dict(rows=15, traits=["supervised-regression", "numeric-input"], metric="rmse",
                       split="iid", task="regression", family="trial", observations=[dict(summary="Smooth trend")])
        spec = transfer.SMOOTH
        options = {BANK[1].name: BANK[1]}
        pair = lab_agents.packets("Regression", profile, options, {}, [], transfer=spec)
        self.assertNotIn(spec.recipe.name, pair["a"]["options"])
        self.assertIn(spec.recipe.name, pair["b"]["options"])
        proposal = lab_agents.propose(pair["b"], "b", {**options, spec.recipe.name: spec.recipe})
        self.assertEqual(proposal["recipe"], spec.recipe.name)
        blocked = lab_agents.packets("Regression", profile, options, {}, [proposal["source"]], transfer=spec)
        self.assertEqual(pair["a"], blocked["a"])
        self.assertNotIn("translation", blocked["b"])
        self.assertNotIn(spec.recipe.name, blocked["b"]["options"])

    def test_measured_ablations(self):
        data = read(ROOT / "lab-ablation.json")
        legacy = read(lab_ablation.LEGACY)["panels"]
        self.assertEqual(lab_ablation.analyze(data["groups"], legacy, data["snapshots"]), data["comparisons"])
        data["snapshots"]["a"]["files"]["lab.py"] = "changed"
        with self.assertRaises(ValueError):
            lab_ablation.analyze(data["groups"], legacy, data["snapshots"])
        bridge = read(ROOT / "lab-bridge.json")
        self.assertEqual(lab_bridge.analyze(bridge["panels"], legacy), bridge["comparisons"])
        bridge["panels"]["enabled"]["panels"]["fruit-42"]["fits"] += 1
        with self.assertRaises(ValueError):
            lab_bridge.analyze(bridge["panels"], legacy)


if __name__ == "__main__":
    unittest.main()
