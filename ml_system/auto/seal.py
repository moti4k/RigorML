"""Pin the code, data and decision. The caller must retain the receipt separately."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import tempfile


def sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source():
    here = Path(__file__).parent
    return dict(
        files={p.name: sha(p) for p in (here / x for x in ["book.py", "market.py", "seal.py"])},
        versions={
            k: version(k) for k in ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "threadpoolctl")
        },
    )


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def save(path, obj):
    with path.open("xb") as f:
        f.write(encode(obj))
    return sha(path)


def load(path, expected):
    data = path.read_bytes()
    if not expected or sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the frozen receipt")
    return json.loads(data)


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
