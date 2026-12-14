"""Descriptive fit-only screens. Adjusted tests are reserved for frozen, held checks."""
from collections import Counter

import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans

from .encoding import codes
from ..structure import correlation

MAX_SAMPLE = 4096
MAX_KERNEL = 160
MAX_NUMERIC = 64
MAX_PAIRS = 64
MAX_CLOCK = 16


def mutual(x, y):
    """Plug-in mutual information of small non-negative integer codes, in nats."""
    n = len(x)
    width = int(y.max())+1
    counts = np.bincount(x*width+y, minlength=(int(x.max())+1)*width).reshape(-1, width)
    i, j = np.nonzero(counts)
    joint = counts[i, j]
    return float((joint*np.log(joint*n/(counts.sum(1)[i]*counts.sum(0)[j]))).sum()/n)


def center(a):
    a = a - a.mean(axis=0)
    a -= a.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(a)
    return a/norm if norm else np.zeros_like(a)


def matrices(v, categorical=False):
    if categorical:
        gram = (v[:, None] == v).astype(float)
        return center(1.-gram), center(gram)
    dist = np.abs(v[:, None]-v)
    observed = dist[dist > 0]
    scale = np.median(observed) if len(observed) else 1.
    with np.errstate(over="ignore"):
        gram = np.exp(-.5*(dist/scale)**2)
    return center(dist), center(gram)


def sub(rows, n, seed):
    if len(rows) <= n:
        return rows
    return np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))


def target_code(d):
    return codes(d.y, d.search, bins=6) if d.width == 1 else d.y.astype(np.int32)


def geometry(d, enc, cols):
    """Spectral concentration, local dimension and a small set of unlabeled regimes."""
    if not cols:
        return None, None
    fit = sub(d.search, MAX_SAMPLE, d.spec.seed)
    matrix = np.column_stack([enc.fields[k].z for k in cols])
    x = matrix[fit]
    s = np.linalg.svd(x-x.mean(0), compute_uv=False)
    if s[0] <= 0:
        return None, None
    p = (s[s > 0]**2)/np.sum(s*s)
    info = dict(rows=len(fit), columns=cols, leading_share=float(p.max()),
                effective_rank=float(np.exp(-np.dot(p, np.log(p)))),
                numerical_rank=int(np.sum(s > s[0]*max(x.shape)*np.finfo(float).eps)))
    # TWO-NN. Omit tied radii and report coverage rather than dividing by zero on discrete tables.
    points = np.unique(x, axis=0)
    sample = points[sub(np.arange(len(points)), 512, d.spec.seed)]
    info.update(two_nn=None, neighbor_sample=len(sample), untied=0)
    if len(sample) >= 32:
        dist = squareform(pdist(sample))
        np.fill_diagonal(dist, np.inf)
        first, second = np.partition(dist, 1, axis=1)[:, :2].T
        use = (first > 1e-12) & (second > first*(1+1e-9))
        info["untied"] = int(use.sum())
        if use.mean() >= .8 and use.sum() >= 32:
            info["two_nn"] = float(1/np.log(second[use]/first[use]).mean())
    if len(points) < 3:
        return info, None
    model = KMeans(n_clusters=3, random_state=d.spec.seed, n_init=3, max_iter=80).fit(x)
    groups = model.predict(matrix)
    info["cluster_sizes"] = np.bincount(groups[d.search], minlength=3).tolist()
    return info, groups


def clock_summary(d):
    """Inspect one long series of bucket means on search rows only. Periods use event ticks."""
    if not d.timed:
        return None
    fit = d.search
    totals = Counter(d.series[fit])
    key = max(totals, key=totals.get)
    rows = fit[d.series[fit] == key]
    ticks, idx = np.unique(d.units[rows], return_inverse=True)
    idx = idx.ravel()
    out = dict(series=len(totals), selected_rows=len(rows), ticks=len(ticks),
               period_unit="distinct observed timestamps", autocorrelation={}, haar=[], spectrum=[])
    if len(ticks) < 12:
        return out
    sums = np.zeros((len(ticks), d.width))
    np.add.at(sums, idx, d.response[rows])
    signal = sums/np.bincount(idx)[:, None]
    signal -= signal.mean(0)
    scale = np.linalg.norm(signal)
    if not scale:
        return out
    signal /= scale
    raw = d.clock.iloc[rows].drop_duplicates().sort_values().to_numpy()
    step = np.diff(raw)
    out["even_time_spacing"] = bool(np.all(step == step[0]))
    out["largest_cumulative_departure_fraction"] = float((1+np.linalg.norm(
        np.cumsum(signal, axis=0), axis=1).argmax())/len(signal))
    power = np.sum(np.abs(np.fft.rfft(signal, axis=0))**2, axis=1)
    power[0] = 0.
    for i in np.argsort(-power)[:3]:
        if i and power[i] > 1e-12:
            out["spectrum"].append(dict(period=float(len(signal)/i), share=float(power[i]/power.sum())))
    for lag in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        if len(signal)-lag >= 12:
            out["autocorrelation"][str(lag)] = correlation(signal[lag:].ravel(), signal[:-lag].ravel())
    width = 2
    while len(signal) >= 2 and width <= 4096:
        a, b = signal[:len(signal)//2*2:2], signal[1::2]
        out["haar"].append(dict(ticks=width, detail_energy=float(np.square(a-b).sum()/2)))
        signal = (a+b)/np.sqrt(2.)
        width *= 2
    return out


class EventClock:
    """One event per entity and timestamp. Never read a current-bucket value as history."""
    def __init__(self, d):
        order = np.lexsort((d.units, d.series))
        series, ticks = d.series[order], d.units[order]
        starts = np.r_[True, (ticks[1:] != ticks[:-1]) | (series[1:] != series[:-1])]
        self.stream = series[starts]
        self.index = np.empty(len(series), dtype=int)
        self.index[order] = starts.cumsum()-1
        self.n = np.bincount(self.index)

    def lag(self, values, steps):
        if steps < 1:
            raise ValueError("A lag must use at least one previous event")
        mean = np.bincount(self.index, weights=values)/self.n
        shifted = np.full(len(mean), np.nan)
        shifted[steps:] = np.where(self.stream[steps:] == self.stream[:-steps], mean[:-steps], np.nan)
        return shifted[self.index]


def describe(d, enc):
    """Column and matrix summaries on search rows. Inspect all surviving fields for marginal signal."""
    sparse = sub(d.search, MAX_SAMPLE, d.spec.seed)
    kernel = sub(d.search, MAX_KERNEL, d.spec.seed+1)
    dy, ky = matrices(d.y[kernel], categorical=d.width > 1)
    yc = target_code(d)
    columns = {}
    for name, f in enc.all.items():
        rec = dict(kind=f.kind, observed_levels=f.unique, flags=f.flags, missing=int(f.missing[d.search].sum()),
                   quarantined=f.reason)
        columns[name] = rec
        if f.reason:
            continue
        x = f.z if f.numeric else f.code
        dx, kx = matrices(x[kernel], categorical=not f.numeric)
        rec.update(mi_nats=mutual(f.code[sparse], yc[sparse]),
                   distance_correlation=float(np.sqrt(np.clip((dy*dx).sum(), 0, 1))),
                   normalized_hsic=float(np.clip((kx*ky).sum(), 0, 1)))
        if f.numeric and d.width <= 2:
            rec["pearson"] = correlation(f.z[sparse], d.y[sparse].astype(float))
            if rec["distance_correlation"]-(abs(rec["pearson"] or 0)) > .2:
                rec["flags"].append("nonlinear_lead")
    numeric = sorted(enc.numeric, key=lambda k: (-columns[k]["mi_nats"], k))[:MAX_NUMERIC]
    geom, clusters = geometry(d, enc, numeric)
    unique, ix = np.unique(d.signature[d.search], return_inverse=True)
    ix = ix.ravel()
    groups = np.bincount(ix)
    lo, hi = np.full(len(unique), np.inf), np.full(len(unique), -np.inf)
    np.minimum.at(lo, ix, d.y[d.search])
    np.maximum.at(hi, ix, d.y[d.search])
    duplicates = dict(distinct_inputs=len(unique), repeated_rows=int(groups[groups > 1].sum()),
                      conflicting_inputs=int((hi != lo).sum()), largest_multiplicity=int(groups.max()))
    return dict(columns=columns, geometry=geom, duplicates=duplicates, time=clock_summary(d),
                coverage=dict(marginal_rows=len(sparse), kernel_rows=len(kernel), features=len(enc.fields),
                              total_features=len(enc.all), numeric=len(enc.numeric))), clusters


def shift(d, enc, ix):
    out = []
    for key, f in enc.fields.items():
        p = np.bincount(f.code[d.search], minlength=16)/len(d.search)
        q = np.bincount(f.code[ix], minlength=16)/len(ix)
        out.append(dict(field=key, total_variation=float(abs(p-q).sum()/2),
                        novel_rate=float(f.novel[ix].mean()) if f.novel is not None else None,
                        missing_rate_change=float(f.missing[ix].mean()-f.missing[d.search].mean())))
    return sorted(out, key=lambda r: -r["total_variation"])[:8]
