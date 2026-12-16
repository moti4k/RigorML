"""Build source histories and target development profiles. Keep audit rows private."""

from time import perf_counter
from .tasks import (
    SOURCES,
    MENU,
    load,
    split,
    describe,
    manifest,
    save,
    evaluate,
    digest,
)


def prepare(root):
    bank = {}
    queries = {}
    splits = {}
    for s in manifest():
        start = perf_counter()
        i = s["id"]
        data = load(root, s)
        if i in SOURCES:
            dev = data
        else:
            dev, test = split(data)
            splits[str(i)] = dict(n=len(test[1]), audit=digest(test[2].tolist()))
        profile = describe(dev)
        row = dict(
            profile=profile, seconds=perf_counter() - start, dev=digest(dev[2].tolist())
        )
        if i in SOURCES:
            row["results"] = {name: evaluate(dev, name) for name in MENU}
            bank[str(i)] = row
        else:
            queries[str(i)] = row
        print(i, "ready", flush=True)
    return dict(bank=bank, queries=queries, splits=splits)


if __name__ == "__main__":
    save("profiles.json", prepare("raw"))
