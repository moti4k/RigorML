import unittest

from ml_system.campaign import briefing, ideas


class BriefingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards, cls.digest = briefing.catalog()

    def results(self, text, source="all", exclude=()):
        result = briefing.search(self.cards, text, [], [], source, 3, exclude)
        return [r["id"] for rows in result.values() for r in rows]

    def test_domain_terms(self):
        for text, expected in [
            ("Denoising dirty documents", "local-residual-denoising"),
            ("очистка сканов документов", "local-residual-denoising"),
            ("log loss", "class-temperature-scaling"),
            ("калибровка вероятностей", "class-temperature-scaling"),
            ("duplicate template leakage", "source-template-overlap"),
            ("дубликаты на сканах документов", "source-template-overlap"),
            ("document retrieval hard negatives", "retrieved-hard-negatives"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.results(text)[0], expected)
        self.assertNotIn("lag-features", self.results("document denoising with grayscale scans"))
        self.assertFalse(self.results("and with a"))

    def test_provenance_and_exclusion(self):
        base, old = ideas.load_catalog()
        self.assertEqual(len(self.cards), len(base)+3)
        self.assertNotEqual(self.digest, old)
        self.assertEqual(self.results("denoising dirty documents", "paper")[0], "local-residual-denoising")
        self.assertFalse(self.results("denoising dirty documents", exclude=["denoising-dirty-documents"]))
        self.assertNotIn("class-temperature-scaling", self.results("log loss", "competition"))
