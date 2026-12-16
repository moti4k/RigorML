"""Offline BGE scoring. Input consists of public aggregate profiles only."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import time

CHECKPOINTS = (
    (
        "bge-m3",
        "5617a9f61b028005a4858fdac845db406aefb181",
        "pytorch_model.bin",
        "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
    ),
    (
        "bge-reranker-v2-m3",
        "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "model.safetensors",
        "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
    ),
)


def votes(orders, n):
    scores = [0.0] * n
    for order in orders:
        for i, k in enumerate(order):
            scores[k] += 1 / (21 + i)
    return sorted(range(n), key=lambda k: -scores[k])


def compute(packet, cache):
    start = time.perf_counter()
    import torch
    import transformers
    from transformers import (
        AutoModel,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("A free GPU is required for this measurement")

    def score(index, rows):
        name, rev, filename, reference = CHECKPOINTS[index]
        root = cache / ("models--BAAI--" + name) / "snapshots" / rev
        h = sha256()
        with (root / filename).open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                h.update(chunk)
        if h.hexdigest() != reference:
            raise ValueError("Unexpected checkpoint")
        config = dict(local_files_only=True, trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(root, **config)
        cls = AutoModelForSequenceClassification if index else AutoModel
        model = cls.from_pretrained(
            root, weights_only=True, use_safetensors=bool(index), **config
        )
        model = model.to(dtype=torch.float16, device="cuda").eval()
        outputs = []
        with torch.inference_mode():
            for j in range(0, len(rows), 16):
                batch = rows[j : j + 16]
                args = list(map(list, zip(*batch))) if index else [batch]
                encoded = tok(
                    *args,
                    truncation=True,
                    max_length=320,
                    padding=True,
                    return_tensors="pt",
                )
                result = model(**encoded.to("cuda"))
                values = (
                    result.logits.flatten()
                    if index
                    else torch.nn.functional.normalize(
                        result.last_hidden_state[:, 0].float(), dim=-1
                    )
                )
                outputs.append(values.float().cpu())
        return torch.cat(outputs)

    docs, queries = packet["docs"], packet["queries"]
    split = len(docs)
    emb = score(0, docs + queries)
    dense = (emb[split:] @ emb[:split].T).tolist()
    mid = time.perf_counter()
    fused = []
    pairs = []
    for q, sim, tf, bm in zip(
        queries, dense, packet["tfidf"], packet["bm25"], strict=True
    ):
        order = votes((tf, bm, sorted(range(split), key=lambda k: -sim[k])), split)
        fused.append(order)
        pairs.extend((q, docs[i]) for i in order[:5])
    logits = score(1, pairs).reshape(len(queries), 5).tolist()
    return dict(
        packet=sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest(),
        dense=dense,
        fused=fused,
        logits=logits,
        dense_seconds=mid - start,
        rerank_seconds=time.perf_counter() - mid,
        gpu_peak_bytes=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )


if __name__ == "__main__":
    cache = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path.home() / ".cache/huggingface/hub"
    )
    print(json.dumps(compute(json.load(sys.stdin), cache), allow_nan=False))
