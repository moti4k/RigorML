"""Download the twelve additional tables from the same PMLB commit."""

from pathlib import Path
import sys
from urllib.request import urlopen
from ..transfer import REF
from ml_system.auto import seal

CLASS = "analcatdata_lawsuit irish mofn_3_7_10 spectf threeOf9 xd6".split()
REG = (
    "1030_ERA 519_vinnie 522_pm10 547_no2 666_rmftsa_ladata 712_chscase_geyser1".split()
)
HERE = Path(__file__).parent


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)
    out = {}
    for name in CLASS + REG:
        path = root / (name + ".tsv.gz")
        if not path.exists():
            with urlopen(
                f"https://media.githubusercontent.com/media/{REF}/datasets/{name}/{path.name}",
                timeout=40,
            ) as r:
                body = r.read()
            with path.open("xb") as f:
                f.write(body)
        out[name] = seal.sha(path)
    return out


if __name__ == "__main__":
    print(seal.encode(fetch(Path(sys.argv[1]))).decode().strip())
