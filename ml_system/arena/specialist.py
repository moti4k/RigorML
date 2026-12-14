"""Opt-in transfer tests for small numerical problems. All fits and filter thresholds stay local."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def applicable(d, domain):
    if len(d.search) > 900 or len(d.x) > 5000 or len(d.x.columns) > 128:
        return False
    if domain == "waveform":
        return d.width > 1 and len(d.x.columns) >= 16
    return domain in ("table", "forecast") and d.width == 1 and len(d.x.columns) <= 32


def similarities(x, fit, rows):
    """One view receives one vote. Normalize separately so a long vector cannot drown out a short one."""
    scale = StandardScaler().fit(x[fit])
    x = scale.transform(x).clip(-5., 5.)
    dist = cdist(x[fit], x[fit], "sqeuclidean")
    width = max(1e-8, float(np.median(dist)))
    training = np.exp(-dist/width)
    held = np.exp(-cdist(x[rows], x[fit], "sqeuclidean")/width)
    return training, held


def convolution_views(x, fit, seed):
    """Input rows are completed traces. Kernel coefficients and fitted quantiles never cross traces."""
    mu, sd = x.mean(axis=1), x.std(axis=1)
    z = (x-mu[:, None])/np.maximum(sd[:, None], 1e-8)
    yield x
    yield z
    yield np.diff(z, axis=1)
    yield np.c_[mu, sd, np.log1p(np.abs(np.fft.rfft(z, axis=1))[:, 1:])]
    filters = np.random.default_rng(seed).standard_normal((24, 7))
    filters -= filters.mean(1, keepdims=True)
    filters /= np.linalg.norm(filters, axis=1)[:, None]
    for stride in (1, 2, 4):
        if 6*stride+1 > x.shape[1]:
            continue
        def responses(arr):
            frames = np.lib.stride_tricks.sliding_window_view(arr, 6*stride+1, axis=1)
            return frames[:, :, ::stride] @ filters.T
        low, high = np.quantile(responses(z[fit]), [.25, .75], axis=(0, 1))
        parts = []
        for batch in range(0, len(z), 256):
            signal = responses(z[batch:batch+256])
            parts.append(np.hstack([(signal > low).mean(1), (signal > high).mean(1),
                                    signal.min(1), signal.max(1)]))
        yield np.vstack(parts)


def specialist(fold):
    d, enc, fit, rows = fold.d, fold.enc, fold.fit, fold.rows
    if not applicable(d, fold.domain):
        raise ValueError("Specialist exceeds the registered task or size envelope")
    if fold.domain == "waveform":
        # Preserve physical amplitudes where valid. Fill missing values using only training medians.
        x = np.zeros((len(d.x), len(d.x.columns)))
        for j, k in enumerate(d.x):
            if k in enc.fields:
                v = d.x[k].to_numpy(dtype=float)
                x[:, j] = np.where(np.isfinite(v), v, np.nanmedian(v[fit]))
        kernels = [similarities(view, fit, rows) for view in convolution_views(x, fit, d.spec.seed)]
        train = np.mean([k for k, _ in kernels], axis=0)
        query = np.mean([k for _, k in kernels], axis=0)
        model = SVC(kernel="precomputed", C=6., probability=True, random_state=d.spec.seed)
        model.fit(train, d.y[fit])
        out = np.zeros((len(rows), d.width))
        out[:, model.classes_.astype(int)] = model.predict_proba(query)
        return out
    x = enc.x.toarray()
    if fold.domain == "forecast":
        # Shrink one-step changes and periodic covariates jointly, with forward-only model selection.
        from .models import local_matrix
        from sklearn.model_selection import TimeSeriesSplit
        design = local_matrix(d, enc, fit, "forecast", fold.period, "local").toarray()
        times = np.unique(d.units[fit])
        splits = [(np.flatnonzero(np.isin(d.units[fit], times[i])),
                   np.flatnonzero(np.isin(d.units[fit], times[j])))
                  for i, j in TimeSeriesSplit(n_splits=3, gap=d.spec.gap).split(times)]
        model = RidgeCV(alphas=(.1, 1., 10., 100.), scoring="neg_mean_squared_error", cv=splits)
        return model.fit(design[fit], d.y[fit]).predict(design[rows])[:, None]
    kernel = (ConstantKernel(1., (1e-3, 100.))*Matern(length_scale=np.full(x.shape[1], np.sqrt(x.shape[1])),
                                                    length_scale_bounds=(.1, 100.), nu=2.5)
              + WhiteKernel(.05, (1e-5, 1.)))
    model = GaussianProcessRegressor(kernel=kernel, alpha=1e-7, normalize_y=True, random_state=d.spec.seed)
    return model.fit(x[fit], d.y[fit]).predict(x[rows])[:, None]
