"""Find nonlinear repairs and error regions using search-fold residuals only."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import sparse

from .encoding import codes, onehot
from .signals import MAX_CLOCK, MAX_PAIRS, MAX_SAMPLE, EventClock, mutual, sub, target_code


@dataclass(frozen=True)
class Term:
    kind: str
    keys: tuple
    delay: int = 0

    @property
    def title(self):
        names = " × ".join(self.keys)
        if self.kind == "lag":
            return f"{names} · {self.delay} earlier ticks"
        if self.kind == "regime":
            return "Three input regimes"
        return f"{self.kind.capitalize()} · {names}"

    def signature(self):
        return dict(kind=self.kind, fields=list(self.keys), lag=self.delay, title=self.title)


class Blocks:
    def __init__(self, d, enc, clusters):
        self.enc, self.d, self.clusters = enc, d, clusters
        self.clock = EventClock(d) if d.timed else None

    def feature(self, term):
        if term.kind == "regime":
            return self.clusters
        f = self.enc.fields[term.keys[0]]
        if term.kind == "interaction":
            return 16*f.code + self.enc.fields[term.keys[1]].code
        if term.kind == "lag":
            return codes(self.clock.lag(f.z, term.delay), self.d.search)
        if term.kind == "missing":
            return f.missing.astype(np.int32)
        return f.code

    def matrix(self, term, additive=False):
        if term.kind == "interaction":
            a, b = [self.enc.fields[k] for k in term.keys]
            # Both sides of the ablation include the same marginal bins.
            parts = [onehot(a.code), onehot(b.code)]
            if not additive:
                parts.append(onehot(self.feature(term)))
                if a.numeric and b.numeric:
                    parts.append(sparse.csr_matrix((a.z*b.z)[:, None]))
            return sparse.hstack(parts, format="csr")
        if term.kind == "lag":
            past = self.clock.lag(self.enc.fields[term.keys[0]].z, term.delay)
            return sparse.csr_matrix(np.column_stack([np.nan_to_num(past), np.isnan(past)]))
        if term.kind == "curve":
            z = self.enc.fields[term.keys[0]].z
            return sparse.hstack([onehot(self.feature(term)), sparse.csr_matrix((z*z)[:, None])], format="csr")
        return onehot(self.feature(term))


def _energy(code, residual):
    """Shrink the residual mean in small cells, discounting the independent noise floor."""
    count = np.bincount(code)
    sums = np.zeros((len(count), residual.shape[1]))
    np.add.at(sums, code, residual)
    explained = np.square(sums).sum(axis=1)
    noise = np.square(residual).sum()/len(code)
    return float(np.sum((explained-count*noise)/(count+5))/max(np.square(residual).sum(), 1.e-30))


def _worst_cell(code, loss):
    count = np.bincount(code)
    total = np.bincount(code, weights=loss)
    use = (count >= max(6, .05*len(loss))) & (count <= .7*len(loss))
    if not use.any():
        return None
    gap = total/np.maximum(count, 1) - (loss.sum()-total)/np.maximum(len(loss)-count, 1)
    severity = np.where(use, gap*np.sqrt(count/len(loss)), -np.inf)
    cell = int(severity.argmax())
    if severity[cell] <= 0:
        return None
    return float(severity[cell]), cell


def _rule(blocks, term, code):
    if term.kind == "regime":
        return f"Input cluster {code+1}"
    if term.kind == "lag":
        return f"{term.title} · "+("no history" if not code else f"bin {code}")

    def condition(k, value):
        f = blocks.enc.fields[k]
        if term.kind == "missing":
            return k+(" missing" if value else " present")
        if not value:
            return k+" missing"
        if f.numeric:
            return f"{k} · bin {value} of {int(f.code[blocks.d.search].max())}"
        return k+(" · pooled levels" if value == 1 else f" · frequency rank {value-1}")

    if term.kind == "interaction":
        return " & ".join(condition(k, v) for k, v in zip(term.keys, divmod(code, 16)))
    return condition(term.keys[0], code)


def screen(d, blocks, profile, pred, loss):
    """No check or audit labels participate. Leave independent room for low-marginal interactions."""
    enc = blocks.enc
    pos = sub(np.arange(len(d.val)), MAX_SAMPLE, d.spec.seed+7)
    rows = d.val[pos]
    residual = d.response[rows]-pred[pos]
    residual -= residual.mean(0)
    target = target_code(d)[rows]
    strengths, leads, regions, tested = {}, {}, [], {}
    single = {k: f.code[rows] for k, f in enc.fields.items()}

    def inspect(term, values, penalty=0.):
        if np.ptp(values) == 0:
            return 0.
        strength = _energy(values, residual)-penalty
        tested[term.kind] = tested.get(term.kind, 0)+1
        worst = _worst_cell(values, loss[pos])
        if worst:
            regions.append((*worst, term))
        if term.kind != "level":
            leads.setdefault(term.kind, []).append((strength, term))
        return strength

    for k, f in enc.fields.items():
        kind = "curve" if f.numeric and f.unique > 2 else "level"
        strengths[k] = inspect(Term(kind, (k,)), single[k])
        if f.missing[rows].any():
            inspect(Term("missing", (k,)), f.missing[rows].astype(int))
    if blocks.clusters is not None:
        inspect(Term("regime", ()), blocks.clusters[rows])

    keys = sorted(single, key=lambda a: (-strengths[a], a))
    if len(keys) > MAX_PAIRS:
        half = MAX_PAIRS//2
        random = np.random.default_rng(d.spec.seed+13).choice(len(keys)-half, MAX_PAIRS-half, replace=False)
        keys = keys[:half]+[keys[half+i] for i in random]
    for a, b in combinations(sorted(keys), 2):
        penalty = max(0., strengths[a])+max(0., strengths[b])
        inspect(Term("interaction", (a, b)), 16*single[a]+single[b], penalty)
    if d.timed:
        for k in sorted(enc.numeric, key=lambda k: (-strengths[k], k))[:MAX_CLOCK]:
            for delay in (1, 2, 4, 8, 16, 32, 64):
                term = Term("lag", (k,), delay)
                z = blocks.feature(term)[rows]
                if (z > 0).mean() >= .5:
                    inspect(term, z)

    # Keep one representative per mechanism before opening check. Avoid equating a high search score with a gain.
    picks = []
    for kind, choices in leads.items():
        strength, term = max(choices, key=lambda item: item[0])
        code = blocks.feature(term)[rows]
        stats = dict(residual_screen=strength, mi_nats=mutual(code, target))
        if kind == "interaction":
            stats["conditional_mi_nats"] = {
                k: max(0., stats["mi_nats"]-mutual(single[k], target)) for k in term.keys}
        picks.append((term, stats))
    picks.sort(key=lambda hit: -hit[1]["residual_screen"])

    # Use only discovery masks when suppressing nearly identical error regions.
    kept, seen = [], set()
    for _, cell, term in sorted(regions, key=lambda r: -r[0]):
        if term.keys in seen:
            continue
        mask = blocks.feature(term) == cell
        m = mask[d.val]
        if any(np.sum(m & old[d.val]) >= .75*np.sum(m | old[d.val]) for _, old in kept):
            continue
        seen.add(term.keys)
        kept.append((dict(**term.signature(), cell=cell, rule=_rule(blocks, term, cell)), mask))
        if len(kept) == 5:
            break
    profile["coverage"].update(screen_rows=len(rows), pair_fields=sorted(keys),
                               possible_pairs=len(enc.fields)*(len(enc.fields)-1)//2, screened=tested)
    return picks, kept
