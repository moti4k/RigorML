"""Local verification of the bytes that will actually be handed off."""

from pathlib import Path
import tempfile
import unittest

from ml_system.auto.export_check import check


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.template = Path(tmp.name) / "sample.csv"
        self.template.write_text("a,id,b\n0,001,0\n0,002,0\n")
        self.output = Path(tmp.name) / "out.csv"
        self.output.write_text("a,id,b\n0.1,001,0.9\n0,002,1\n")

    def test_alignment_and_probabilities(self):
        result = check(self.output, self.template, key="id")
        self.assertEqual(result["outputs"], ["a", "b"])
        self.assertEqual(result["rows"], 2)
        original = self.output.read_text()
        for a, b in [
            ("001", "1"),
            ("002", "001"),
            ("a,id,b", "b,id,a"),
            ("0.1", "NaN"),
            ("0.1", "Inf"),
            ("0.1", "0.2"),
            ("0.1", "-1"),
            ("0,002,1\n", ""),
            ("0,002,1", "0,002,1\n0,003,1"),
            ("002", "002,1"),
        ]:
            with self.subTest(b=b), self.assertRaises(ValueError):
                self.output.write_text(original.replace(a, b))
                check(self.output, self.template, key="id")
        self.output.write_text(original.replace("0.1,001,0.9", "0.2,001,0.8"))
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            check(self.output, self.template, key="id", expect=result["receipt"])
        self.output.write_text(original)
        self.assertEqual(
            check(self.output, self.template, key="id", expect=result["receipt"]),
            result,
        )

    def test_unkeyed_single_probability_and_changed_reference(self):
        self.output.write_text("p\n0.2\n0\n")
        receipt = check(self.output, self.template, columns=["p"])
        self.assertEqual(receipt["alignment"], "row_count_only")
        self.template.write_text("q\nchanged\nquery\n")
        with self.assertRaises(ValueError):
            check(self.output, self.template, columns=["p"], expect=receipt["receipt"])
        self.output.write_text("p,p\n0.2,0.8\n0,1\n")
        with self.assertRaises(ValueError):
            check(self.output, self.template, columns=["p", "p"])
