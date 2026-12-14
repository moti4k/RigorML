"""Build a self-contained experiment explorer with no remote assets."""
import argparse
from pathlib import Path

from benchmarks.system.arena16.summary import raw, summary, FROZEN
from benchmarks.system.arena16.followup import additional, transfer
from ml_system.deep_eda.view import compose


def data():
    report = {}
    for wave in FROZEN:
        rows, _ = raw(wave)
        metrics = summary(wave)
        metrics["rows"] = []
        for record in rows:
            r = record["row"]
            item = {k: r[k] for k in ("name", "domain", "metric", "seed", "choices", "trajectory", "seconds")}
            item["scores"] = record["scores"]
            item["scores"]["random"] = (1.-record["loss"]["random"] if r["metric"] == "ndcg10"
                                        else record["loss"]["random"])
            item["trials"] = [dict(id=t["id"], parent=t["parent"], check=t["paired"]["gain"],
                                   test=record["scores"]["trial-"+t["id"]], selected=r["status"][t["id"]]["selected"])
                              for t in r["trials"]]
            metrics["rows"].append(item)
        report[wave] = metrics
    report.update(extra=additional(), transfer=transfer())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    html = compose(Path(__file__).with_name("arena.html"), data())
    with args.out.open("x", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    main()
