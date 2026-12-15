"""Download public UCR archives into a private directory without unpacking them."""

from pathlib import Path
import hashlib, sys, subprocess
from zipfile import ZipFile

ROOT = Path(__file__).parent
NAMES = (ROOT / "tasks.txt").read_text().split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(folder, names=NAMES):
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    for name in names:
        if not name.isascii() or not name.isalnum():
            raise ValueError("Invalid archive name")
        dst = folder / (name + ".zip")
        if not dst.exists():
            tmp = folder / (name + ".part")
            url = f"https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip"
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "90",
                    "--max-filesize",
                    "50000000",
                    "--retry",
                    "2",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            with ZipFile(tmp) as z:
                for side in ("TRAIN", "TEST"):
                    if z.getinfo(f"{name}_{side}.txt").file_size > 100_000_000:
                        raise ValueError(name)
            tmp.rename(dst)
        print(name, digest(dst), flush=True)


if __name__ == "__main__":
    download(Path(sys.argv[1]))
