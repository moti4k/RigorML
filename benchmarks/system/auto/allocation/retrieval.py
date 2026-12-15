"""Small Russian development queries. Keep same-topic rephrasings separate from tuned prompts."""

import json
from pathlib import Path
import re
from unittest.mock import patch

from ml_system import semantic
from ml_system.semantic_catalog import allowed_rows


def english():
    for row in allowed_rows(()):
        if row["id"].startswith(("paper:", "implementation:")):
            yield dict(row, terms=re.sub("[а-яёА-ЯЁ].*$", "", row["terms"]).rstrip())
        else:
            yield row


def probe():
    queries = json.loads(Path(__file__).with_name("queries.json").read_bytes())
    result = {}
    for mode, cards in (
        ("without_tags", list(english())),
        ("with_tags", allowed_rows(())),
    ):
        semantic._index.cache_clear()
        with patch.object(semantic, "allowed_rows", return_value=cards):
            for field in ("probe", "other"):
                misses = []
                for i, q in enumerate(queries):
                    found = {row["id"] for row in semantic.retrieve(q[field], limit=5)}
                    if not set(q["targets"]) & found:
                        misses.append(i + 1)
                result[mode + "/" + field] = dict(
                    hits=len(queries) - len(misses), misses=misses
                )
    semantic._index.cache_clear()
    return result


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
