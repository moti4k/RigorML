from collections import Counter
import gzip
import json
import unittest

from benchmarks.campaign.chain_scan import scan
from ml_system.campaign import study
from ml_system.campaign.expanded import Expanded


class ResearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = Expanded()

    def test_population(self):
        out = study.coverage(self.db)
        self.assertEqual(len(self.db.ids), 85295)
        self.assertEqual(out["notebooks"]["graphs"], 39614)
        self.assertEqual(out["contests_with_contrasts"], 354)
        self.assertEqual(out["top_ten_posts"], 2661)
        self.assertEqual(out["chain_scan"]["chains"], 5177)
        self.assertTrue(all(c["method"] in self.db.labels for c in study.library()))
        chains = [json.loads(line) for line in gzip.decompress(study.CHAINS.read_bytes()).splitlines()]
        self.assertEqual(len(chains), len({r["id"] for r in chains}))
        self.assertEqual(len(chains), out["chain_scan"]["records"])
        self.assertTrue(all(r["id"] in self.db.ids for r in chains))
        counts = Counter(k[0] for r in chains for k in r["checks"])
        self.assertEqual(dict(counts), out["chain_scan"]["review_sites"])

    def test_duplicate_exclusion(self):
        for i in self.db.copies:
            row = self.db._get(i)
            for tag in self.db.copies[i][0]["contests"]:
                with self.assertRaises(ValueError):
                    self.db.get(row["id"], exclude=[tag])
        blocked = "optiver-trading-at-the-close"
        report = study.build("HFT imbalance", db=self.db, exclude=[blocked])
        self.assertNotIn(blocked, json.dumps({k: v for k, v in report.items() if k != "excluded"}))
        self.assertFalse(report["measured"])
        self.assertFalse(study.chains(self.db, contests=[blocked], exclude=[blocked]))
        self.assertFalse(study.team_comparisons([], [blocked], contests=[blocked]))

    def test_syntax(self):
        chains, flags = scan(b"""df.groupby('asset')['v'].shift(-1).bfill()
df.rolling(5, center=True).mean()
pd.merge_asof(a,b,direction='nearest')
a = data.groupby('x')
b = x.shift(1)
raise RuntimeError('this program cannot be executed')
""")
        self.assertEqual([[w[0] for w in p] for _, p in chains], [["groupby", "shift", "bfill"], ["rolling", "mean"]])
        self.assertEqual({f[0] for f in flags}, {"negative-period", "backfill", "centered-window", "inspect-clock"})
        self.assertTrue(study.chains(self.db, query="groupby shift", flags_only=True))

    def test_intents(self):
        checks = {"прогноз спроса магазина": "timeseries", "order book dynamics": "hft",
                  "модель микроструктуры стакана": "hft", "stock market returns": "trading",
                  "Polymarket probability": "binary", "Solana AMM landing": "onchain",
                  "вероятность оттока": "probability", "сегментация снимков": "vision",
                  "звук птиц": "audio", "анализ отзывов": "text", "GNN inductive": "graph",
                  "copy trading imitation": "behavior", "RAG answer quality": "retrieval",
                  "text generation LLM": "generation", "sales forecast": "timeseries",
                  "high-dimensional PCA": "geometry", "covariate shift": "shift", "consumer credit": "table"}
        for q, route in checks.items():
            self.assertIn(route, study.routes(q), q)
        for q in ["inventory demand", "прогноз погоды", "customer service queue", "retail market basket"]:
            self.assertNotIn("trading", study.routes(q), q)

    def test_contrasts(self):
        pairs = study.team_comparisons(["hft"], [])
        self.assertTrue(pairs)
        for p in pairs:
            a, b = p["teams"]
            self.assertNotEqual(a["rank"], b["rank"])
            self.assertEqual(sorted(set(a["sites"]) & set(b["sites"])), p["shared"])
            self.assertIn(p["contest"], a["url"])
            self.assertIn(p["contest"], b["url"])

    def test_render_and_warnings(self):
        r = study.build("модель HFT стакана <script>", db=self.db)
        self.assertNotIn("generation", r["routes"])
        self.assertTrue(r["cards"][0]["missing"])
        self.assertGreater(r["measured"][0]["signed_mid_bps"], 0)
        self.assertLess(r["measured"][0]["crossing_bps"], 0)
        self.assertTrue(r["reviews"])
        html = study.render(r)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("Code paths", html)
