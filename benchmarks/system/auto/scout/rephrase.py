"""Small diagnostic of manually rephrasing a task after observing search misses."""
from pathlib import Path
import json

from ml_system.auto.scout import find
from ml_system.campaign.solutions import search

REWRITES = [
    "basket purchase order prediction recommendations",
    "cloud segmentation satellite",
    "mortality survival hazard",
    "audio rainforest species call detection",
    "fraud anomaly temporal drift",
    "equities trading volatility forecasting",
    "buildings energy demand forecasting",
    "urban taxi transport duration",
    "housing apartment price prediction",
    "multilingual question answering",
]


def compare():
    questions = json.loads(Path(__file__).with_name("questions.json").read_bytes())
    for (q, names), rewrite in zip(questions, REWRITES, strict=True):
        result = dict(task=q, reformulation=rewrite)
        for label, rows in [("prior", search(q, limit=5)), ("scout", find(q)["leads"]),
                            ("combined", find(q + " " + rewrite)["leads"])]:
            contests = [r["contest"] for r in rows]
            result[label] = dict(hit=any(n in c for c in contests for n in names), contests=contests)
        yield result


if __name__ == "__main__":
    print(json.dumps(list(compare()), indent=2, ensure_ascii=False))
