"""Small public projections for Studio. Also works in the standard-library-only preview."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent
FILES = {
    "archive30/later": "80888283d42b864cb043e4c8164452f583cc5fa3769e0fd85bf4b46c552ba46d",
    "archive30/controls": "bd5edc60e3db9c8bd344180e66a4b9fc36444b9b00ba917f15bbed54e6817ec3",
    "receipt/results": "67a6eb4056c8ebb22036d094b5d72f83ecf65e698d338149aba250e0e929a74c",
    "risk/freeze": "b31e3962800552855bc0fa58187dc9cb904d7dd4c1a477a155ff7746f37b6e27",
    "risk/audit": "342672c066b20be2008877cf2ada3a3d806776744db3dc33670e6e9edcd9e27d",
    "risk/weekly": "d75762ade9fa4f5c69e26a20b25fe44c462565bdefec7b55d177196f7839cc6c",
    "archive30/results": "b625ca67d25bf9eb8b85012ecd55add8dd5a6c448b71aeeaba91538696a10368",
}


def read(name):
    data = (ROOT / (name + ".json")).read_bytes()
    if sha256(data).hexdigest() != FILES[name]:
        raise ValueError("Unexpected report")
    return json.loads(data)


def show():
    archive = read("archive30/results")
    classification = {name: {k: r["score"] for k, r in rows.items()} for name, rows in archive.items()}
    models = {
        k: dict(
            score=mean(r[k]["score"] for r in archive.values()),
            cpu=sum(r[k]["cpu_s"] for r in archive.values()),
        )
        for k in next(iter(archive.values()))
    }
    choice = read("risk/freeze")
    audit = read("risk/audit")
    weekly = read("risk/weekly")

    def score(r):
        return mean([r[k]["score"] for k in ("btc", "eth")])

    ranking = {k: [score(v), score(audit[k])] for k, v in choice["check"].items()}
    if choice["selected"] != min(ranking, key=lambda k: ranking[k][0]) or len(classification) != 30:
        raise ValueError("Mismatch with the frozen decision")
    return dict(
        models=models,
        tape=read("receipt/results")["summary"],
        classification=classification,
        ranking=ranking,
        choice=choice["selected"],
        weekly={k: [weekly["check"][k]["score"], v] for k, v in weekly["result"]["scores"].items()},
        selected=weekly["result"]["selected"],
    )
