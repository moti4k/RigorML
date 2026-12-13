"""Optional local neural search. Never fetch model weights or embed embargoed rows."""
from collections import Counter
import math
from pathlib import Path

import numpy as np

from .semantic import _index, retrieve
from .semantic_catalog import exclusion_keys
from .semantic_terms import words


def documents(rows):
    return [" ".join((r["title"], r["mechanism"], r["experiment"], r["scope"], r["terms"])) for r in rows]


class BM25:
    """Okapi BM25 with positive IDF and the same eligible documents as the dense path."""
    def __init__(self, texts):
        self.tokens = [Counter(words(t)) for t in texts]
        df = Counter(term for doc in self.tokens for term in doc)
        self.idf = {k: math.log1p((len(texts)-v+.5)/(v+.5)) for k, v in df.items()}
        lengths = np.asarray([sum(doc.values()) for doc in self.tokens])
        self.norm = 1.2*(.25+.75*lengths/max(1., lengths.mean()))

    def score(self, text):
        tokens = set(words(text)) & set(self.idf)
        return np.asarray([sum(self.idf[t]*doc[t]*2.2/(doc[t]+norm) for t in sorted(tokens))
                           for doc, norm in zip(self.tokens, self.norm, strict=True)])


def fuse(rankings, width, offset=20):
    values = np.zeros(width)
    for order in rankings:
        for i, index in enumerate(dict.fromkeys(order)):
            values[index] += 1/(offset+i+1)
    return values


def rank(values, allowed, n, floor=-np.inf):
    return [int(i) for i in np.argsort(-values, kind="stable") if allowed[i] and values[i] > floor][:n]


def load(path, device, classification=False):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    import torch
    path = Path(path).resolve(strict=True)
    if not path.is_dir() or device not in ("cpu", "cuda"):
        raise ValueError("Supply a local checkpoint directory and cpu or cuda")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    cls = AutoModelForSequenceClassification if classification else AutoModel
    model = cls.from_pretrained(path, local_files_only=True, trust_remote_code=False, weights_only=True)
    model = model.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32).eval()
    def infer(inputs):
        with torch.inference_mode():
            parts = []
            for start in range(0, len(inputs), 16):
                batch = inputs[start:start+16]
                fields = [list(v) for v in zip(*batch)] if classification else [batch]
                encoded = tok(*fields, truncation=True, max_length=320, padding=True, return_tensors="pt")
                out = model(**encoded.to(device))
                vector = (out.logits.reshape(-1) if classification
                          else torch.nn.functional.normalize(out.last_hidden_state[:, 0].float(), dim=-1))
                parts.append(vector.float().cpu().numpy())
            return np.concatenate(parts)
    return infer


def batch(queries, *, encoder, reranker=None, device="cpu", exclude=(), profile=None, limit=5):
    """Retrieve over an eligible snapshot. BGE-M3 uses normalized first-token embeddings."""
    if not queries or limit < 1:
        raise ValueError("Require queries and a positive limit")
    profile = profile or {}
    index = _index(exclusion_keys(exclude))
    rows = index[0] if index else []
    available = set(profile.get("available", ())) | set(profile.get("traits", ()))
    unavailable = set(profile.get("unavailable", ()))
    rows = [r for r in rows if not unavailable.intersection(r["requires"])
            and not available.intersection(r["conflicts"])]
    if not rows:
        return [dict(bm25=[], dense=[], fused=[], reranked=[]) for _ in queries]
    positions = {r["id"]: i for i, r in enumerate(rows)}
    texts = documents(rows)
    bm = BM25(texts)
    encode = load(encoder, device)
    dense = encode(queries) @ encode(texts).T
    del encode
    depth = max(12, limit)
    jobs, pairs = [], []
    for q, scores in zip(queries, dense, strict=True):
        mask = np.ones(len(rows), dtype=bool)
        sparse = rank(bm.score(q), mask, depth, floor=0)
        neural = rank(scores, mask, depth, floor=.45)
        hybrid = [positions[r["id"]] for r in retrieve(q, exclude=exclude, profile=profile, limit=depth)
                  if r["id"] in positions]
        combined = fuse([sparse, neural, hybrid], len(rows))
        order = rank(combined, mask, depth, floor=0)
        pairs.extend((q, texts[i]) for i in order)
        jobs.append(dict(bm25=sparse, dense=neural, fused=order))
    logits = load(reranker, device, True)(pairs) if reranker and pairs else None
    cursor = 0
    results = []
    for n, job in enumerate(jobs):
        order = job["fused"]
        if reranker:
            values = logits[cursor:cursor+len(order)] if order else np.empty(0)
            cursor += len(order)
            job["reranked"] = [order[k] for k in np.argsort(-values, kind="stable") if values[k] > -4.]
        def pack(i):
            row = {k: v for k, v in rows[i].items() if k not in ("references", "terms")}
            return dict(row, missing=sorted(set(row["requires"])-available), cosine=round(float(dense[n, i]), 6))
        results.append({k: [pack(i) for i in ids[:limit]] for k, ids in job.items()})
    return results
