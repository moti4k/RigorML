"""Exact identities and development checks. Keep search, checks and audit separate."""

from fractions import Fraction
import unittest
import numpy as np
import pandas as pd
from ml_system.auto.identity import verify
from ml_system.auto import information as info
from ml_system.deep_eda.design import Contract, Design


class RationalChecks(unittest.TestCase):
    def test_gain_and_scaled_duplicates(self):
        for a, b, c, d in [
            ("x**2+y**2", "1+x*x+y*y", "1", "1+x*x+y*y"),
            ("x-y", "2", "(x+t-y-t)/2", "1"),
            ("1", "1", "(z-1)**2", "z*z-2*z+1"),
            ("a*a+2*a*b+b**2", "1", "(a+b)**2", "1"),
        ]:
            r = verify(dict(left=a, left_den=b, right=c, right_den=d))
            self.assertEqual(r["identity"], a != "x**2+y**2")

    def test_counterexample_is_exact_and_in_domain(self):
        r = verify(dict(left="(x+t-y-t)**2", left_den="x-1", right="x*x+y*y", right_den="y-1"))
        point = r["counterexample"]
        x, y = point["inputs"]["x"], point["inputs"]["y"]
        self.assertNotEqual(x, 1)
        self.assertNotEqual(y, 1)
        self.assertNotEqual(point["left"], point["right"])
        self.assertEqual(Fraction(point["left"]), Fraction((x - y) ** 2, x - 1))
        self.assertEqual(Fraction(point["right"]), Fraction(x * x + y * y, y - 1))

    def test_no_expression_execution_or_unbounded_expansion(self):
        for expr in ("f(a)", "1/0", "y/y", "2**500", "(a+b+c+d+e+f+g+h)**12", "x.__class__", "a[1]", "1.5"):
            with self.assertRaises(ValueError):
                verify(dict(left=expr, right="0"))
        with self.assertRaises(ValueError):
            verify(dict(left="x", right="x", left_den="0"))


class ConditionalChecks(unittest.TestCase):
    @staticmethod
    def data():
        rng = np.random.default_rng(413)
        x, y, z = rng.normal(size=(3, 2000))
        return pd.DataFrame(dict(x=x, y=y, z=z, label=(x * y > 0).astype(int)))

    def design(self, df):
        return Design(df, Contract(target="label", task="classification", split="iid", permutations=199))

    def test_conditional_redundancy_and_weak_marginals(self):
        z = np.repeat([0, 1], 32)
        x = np.tile([0, 1], 32)
        y = x ^ z
        self.assertAlmostEqual(info.conditional(z, y, z), 0)
        self.assertAlmostEqual(info.conditional(x, y, z), np.log(2))
        self.assertIsNone(info.permute(z, y, z, 199, np.random.default_rng(0)))
        self.assertAlmostEqual(info.permute(x, y, z, 199, np.random.default_rng(0)), 1 / 200)

    def test_xor_and_audit_invariance(self):
        df = self.data()
        d = self.design(df)
        report, terms, _ = info.probe(d)
        pair = report["candidates"][1]
        self.assertCountEqual(pair["columns"], ["x", "y"])
        self.assertEqual(pair["decision"], "replicate")
        self.assertLess(pair["score"], report["control"])
        df.loc[d.audit, "label"] = 1 - df.loc[d.audit, "label"]
        self.assertEqual(report, info.probe(self.design(df))[0])
        df.loc[d.check, "label"] = 1 - df.loc[d.check, "label"]
        flipped, new_terms, _ = info.probe(self.design(df))
        self.assertEqual(flipped["candidates"][1]["decision"], "association_only")
        self.assertEqual([x[0] for x in terms], [x[0] for x in new_terms])

    def test_external_and_unaligned(self):
        d = self.design(self.data())
        frame = d.layout().iloc[np.r_[d.val, d.check]][["token"]].assign(p0=0.5, p1=0.5)
        r = info.probe(d, frame.iloc[::-1])[0]
        self.assertEqual(r["reference"], "external")
        self.assertEqual(r["candidates"][1]["decision"], "replicate")
        with self.assertRaises(ValueError):
            info.probe(d, frame.iloc[1:])
        with self.assertRaises(ValueError):
            info.probe(d, frame.assign(p1=-1))

    def test_temporal_group_and_regression(self):
        for split in ("group", "time"):
            data = self.data()
            data["label"] = data.x * data.y
            data["key"] = np.arange(len(data)) // 4
            d = Design(data, Contract(task="regression", target="label", split=split, **{split: "key"}))
            report = info.probe(d)[0]
            self.assertEqual(report["permutations"], 0)
            for c in report["candidates"]:
                self.assertIsNone(c["p_win"])
                self.assertIsNone(c["holm_info"])
                self.assertNotEqual(c["decision"], "replicate")


class DecisionReplay(unittest.TestCase):
    def test_decisions_and_grade_are_distinct(self):
        import json
        from benchmarks.system.auto.math_review import HERE, review

        panel = json.loads((HERE / "math-panel.json").read_bytes())
        self.assertEqual(len(review(panel)), 2)
        panel["results"][0]["results"]["joint"]["gain"] += 1
        with self.assertRaisesRegex(ValueError, "paired gain"):
            review(panel)
        panel["results"][0]["development"]["control"] += 1
        with self.assertRaisesRegex(ValueError, "record changed"):
            review(panel)
