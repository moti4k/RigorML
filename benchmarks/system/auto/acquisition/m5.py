"""Rebuild a compact inventory from locally held, pinned M5 notebook sources."""

from pathlib import Path
import json
import sys
from urllib.parse import quote

from ml_system.auto import omissions
from ml_system.auto.seal import sha, save

ROOT = Path(__file__).parent
FILES = ROOT.parents[2] / "campaign" / "source-repositories-m5-20261210.json"


def collect(cache):
    rows = []
    for i, rec in enumerate(json.loads(FILES.read_bytes())):
        path = rec["path_prefix"]
        url = f"https://github.com/{rec['repository']}/blob/{rec['commit']}/{quote(path)}"
        info = omissions.inspect(cache / (str(i) + Path(path).suffix))
        rows.append(
            dict(file=i, rank=rec["rank"], source=url, rank_source=rec["rank_source"], **info)
        )
    return dict(
        schema=1,
        contest="m5-forecasting-accuracy",
        scanner=sha(omissions.__file__),
        roster=sha(FILES),
        scope="Stored code compared with notebook Markdown or module docstring only.",
        files=rows,
    )


if __name__ == "__main__":
    print(save(Path(sys.argv[2]), collect(Path(sys.argv[1]))))
