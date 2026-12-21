"""Append-only literature updates must preserve the evidence for prior code comparisons."""

from copy import deepcopy
import unittest

from ml_system import trading


class MarketSources(unittest.TestCase):
    def test_domain_terms(self):
        cards, _ = trading.library()
        queries = {
            "направление сделки Polymarket": "poly-trade-sign",
            "PMXT архив снимок": "pmxt-clocks",
            "транзакции фрагментация": "poly-fragmentation",
            "дисбаланс очереди стакана": "queue-next-tick",
            "частичное исполнение цензурирование": "fill-survival",
            "калибровка пороги Brier": "decision-thresholds",
            "Polymarket выплаты": "poly-public-payouts",
            "неблагоприятный отбор задержка": "latency-selection",
        }
        for q, key in queries.items():
            hits = trading.search(cards, q, limit=3)
            self.assertIn(key, {r["id"] for r in hits})
            self.assertFalse(any(r["kind"] == "claim" for r in hits))

    def test_study_binding(self):
        cards, key = trading.library()
        paired = deepcopy([c for c in cards if "contrast" in c])
        self.assertTrue(trading.contrast_results(paired, key))
        paired[0]["control"] = "This control has changed"
        self.assertFalse(trading.contrast_results(paired, key))
