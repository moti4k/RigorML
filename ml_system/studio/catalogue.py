"""Serialize only public evidence records for a local browser."""

import json

if __name__ == "__main__":
    from benchmarks.system.studio.preview import catalogue

    print(json.dumps(list(catalogue()), allow_nan=False, ensure_ascii=True, separators=(",", ":")))
