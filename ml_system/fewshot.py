"""Cross-fitted calibration for small, dense multiclass problems with many classes."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

NAMES = ("shared_covariance", "root_covariance", "adaptive_diagonal", "local_similarity")


def logits(x, y, target, classes):
    """Fit only on x and y. Scores are in log-likelihood units before calibration."""
    results = []
    for transformed in (False, True):
        # A square root reduces heteroskedasticity in nonnegative histogram features.
        a, b = (np.sign(z)*np.sqrt(abs(z)) if transformed else z for z in (x, target))
        scale = StandardScaler().fit(a)
        a, b = scale.transform(a), scale.transform(b)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=np.full(classes, 1/classes))
        results.append(lda.fit(a, y).decision_function(b))
    center = np.stack([a[y == k].mean(0) for k in range(classes)])
    residual = (a-center[y])**2
    pool = residual.mean(0) + .025
    variance = np.stack([(residual[y == k].sum(0) + 10*pool) / ((y == k).sum()+10)
                         for k in range(classes)])
    natural = (b**2 @ (1/variance).T - 2*b @ (center/variance).T +
               (center**2/variance + np.log(variance)).sum(axis=1))
    results.append(-.5 * natural)
    distances = euclidean_distances(b/np.sqrt(pool), a/np.sqrt(pool), squared=True)
    results.append(np.stack([logsumexp(-distances[:, y == k]/(2*np.sqrt(a.shape[1])), axis=1)
                             - np.log((y == k).sum()) for k in range(classes)], axis=1))
    return np.stack(results, axis=2)


def calibrate(values, y):
    """Learn nonnegative weights on OOF logits. Standardization never uses test features."""
    scale = np.maximum(1e-8, np.median(values.std(axis=1), axis=0))
    x = values/scale
    idx = np.arange(len(y))
    def objective(w):
        scores = x @ w
        loss = np.mean(logsumexp(scores, axis=1) - scores[idx, y])
        errors = softmax(scores, axis=1)
        errors[idx, y] -= 1
        grad = np.einsum("ij,ijk->k", errors, x)/len(y)
        return loss + 1e-5*(w@w), grad + 2e-5*w
    fit = minimize(objective, np.ones(len(scale)), jac=True, method="L-BFGS-B", bounds=[(0, 40)]*len(scale))
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Invalid OOF calibration")
    return fit.x/scale


def solve(x, labels, test, seed):
    classes, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) < 3 or min(counts) < 3 or not all(np.isfinite(u).all() for u in (x, test)):
        raise ValueError("Require finite numeric data and three classes with three examples each")
    oof = np.full((len(x), len(classes), len(NAMES)), np.nan)
    for fit, valid in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y):
        oof[valid] = logits(x[fit], y[fit], x[valid], len(classes))
    weights = calibrate(oof, y)
    predictions = softmax(logits(x, y, test, len(classes)) @ weights, axis=1)
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite prediction")
    return classes, predictions, dict(zip(NAMES, weights.tolist()))
