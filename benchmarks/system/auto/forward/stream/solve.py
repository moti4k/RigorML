"""Offline forecast reproduction. Run in the directory containing the six CSVs."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import time
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from scipy.optimize import least_squares
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import PolynomialFeatures


def train_data(task):
    df = pd.read_csv(f'{task}_train.csv')
    y = df.pop('target').to_numpy()
    batches = df.pop('batch').to_numpy() if task == 'c' else None
    return df.to_numpy(), y, batches


def check_split(task, y, batches):
    if task == 'c':
        return np.flatnonzero(batches < 42), np.flatnonzero(batches >= 42)
    return train_test_split(np.arange(len(y)), test_size=.2, random_state=48,
                            stratify=y if task == 'a' else None)


def cv_splits(task, y, batches):
    if task == 'c':
        for start in [24, 30, 36]:
            yield np.flatnonzero(batches < start), np.flatnonzero(
                (batches >= start) & (batches < start+6))
    else:
        dev, _ = check_split(task, y, batches)
        folds = StratifiedKFold if task == 'a' else KFold
        for tr, va in folds(4, shuffle=True, random_state=721).split(dev, y[dev]):
            yield dev[tr], dev[va]


def standardize(x, q):
    return (x - x.mean(0)) / x.std(0), (q - x.mean(0)) / x.std(0)


def student(x, y, q, logs):
    # Regularized quadratic discriminant with heavy tails.
    if logs:
        x = x.copy()
        q = q.copy()
        cols = [1, 4, 9, 12]
        x[:, cols] = np.log(x[:, cols])
        q[:, cols] = np.log(q[:, cols])
    x, q = standardize(x, q)
    by_class = [x[y == c] for c in range(3)]
    within = sum((len(g)-1)*np.cov(g.T) for g in by_class)/(len(x)-3)
    df = 28
    scores = []
    for group in by_class:
        cov = .6*np.cov(group.T) + .4*within
        cov = .75*cov + .25*np.diag(cov.diagonal())
        diff = q - group.mean(0)
        d2 = (diff * np.linalg.solve(cov, diff.T).T).sum(1)
        scores.append(np.log(len(group)) - .5*np.linalg.slogdet(cov)[1]
                      - .5*(df+x.shape[1])*np.log1p(d2/df))
    return softmax(np.stack(scores, axis=1), axis=1)


def model_a(name, x, y, q):
    if name in ('student', 'logs'):
        return student(x, y, q, name == 'logs')
    x, q = standardize(x, q)
    model = {
        'lda': LinearDiscriminantAnalysis(solver='lsqr', shrinkage=.2),
        'logit': LogisticRegression(C=5, max_iter=500),
        'boost': GradientBoostingClassifier(n_estimators=90, learning_rate=.07,
                                            max_depth=2, min_samples_leaf=4, random_state=84)
    }[name]
    return model.fit(x, y).predict_proba(q)


def model_b(name, x, y, q):
    x, q = standardize(x, q)
    if name == 'boost':
        model = GradientBoostingRegressor(n_estimators=120, learning_rate=.034,
                                          max_depth=2, min_samples_leaf=9, random_state=84)
        return model.fit(x, y).predict(q)
    if name == 'sigmoid':
        # Ridge-penalized bounded mean. Keep unit slope in the middle.
        def prediction(w, data):
            return 65 + 215*expit((w[0] + data @ w[1:]) / 53.75)
        def residual(w):
            return np.r_[prediction(w, x) - y, np.sqrt(6)*w[1:]]
        w = least_squares(residual, np.zeros(11)).x
        return prediction(w, q)
    if name in ('poly', 'cross'):
        def basis(data):
            if name == 'poly':
                a, b = np.triu_indices(10)
                return np.c_[data, .105*data[:, a]*data[:, b]]
            a = [1, 2, 2, 1, 2, 3, 1, 8, 3, 9]
            b = [3, 3, 9, 2, 8, 8, 8, 9, 9, 9]
            return np.c_[data, .2*data[:, a]*data[:, b]]
        x, q = basis(x), basis(q)
    return np.maximum(60, Ridge(alpha=9.).fit(x, y).predict(q))


def model_c(name, x, y, q):
    if name == 'boost':
        return GradientBoostingRegressor(n_estimators=180, learning_rate=.06, max_depth=3,
                                         random_state=84).fit(x, y).predict(q)
    if name == 'poly':
        basis = PolynomialFeatures(2, include_bias=False)
        x, q = basis.fit_transform(x), basis.transform(q)
    if name in ('sparse', 'rounded'):
        def basis(t):
            return np.c_[(t[:, 0]-t[:, 1])**2, t[:, 2]*t[:, 3], t[:, 2]]
        x, q = basis(x), basis(q)
        if name == 'rounded':
            return q @ [.5, 1., .35]
    model = LinearRegression().fit(x, y)
    if name == 'sparse':
        print('sparse coefficients', model.coef_, 'offset', model.intercept_)
    return model.predict(q)


models = {'a': model_a, 'b': model_b, 'c': model_c}
options = {'a': ['lda', 'logit', 'boost', 'student', 'logs'],
           'b': ['ridge', 'boost', 'sigmoid', 'poly', 'cross'],
           'c': ['linear', 'boost', 'poly', 'sparse', 'rounded']}


def score(task, pred, actual):
    if task == 'a':
        return -np.log(pred[np.arange(len(actual)), actual]).mean()
    return np.sqrt(np.mean((pred - actual)**2))


def development(task):
    x, y, batch = train_data(task)
    trials = []
    targets = []
    for tr, va in cv_splits(task, y, batch):
        pred = {n: models[task](n, x[tr], y[tr], x[va]) for n in options[task]}
        pred['control mean'] = (pred[options[task][0]]+pred['boost'])/2
        if task == 'a':
            pred['t-mean'] = (pred['student']+pred['logs'])/2
            pred['mixed'] = .6*pred['t-mean']+.25*pred['lda']+.15*pred['logit']
            for name in ['mixed', 't-mean']:
                for power in (1.3, 1.65):
                    pred[f'{name}-{power}'] = softmax(power*np.log(pred[name]), axis=1)
        if task == 'b':
            pred['smoothed'] = .4*pred['ridge']+.3*pred['sigmoid']+.3*pred['poly']
            pred['mix'] = .35*pred['sigmoid']+.25*pred['poly']+.4*pred['cross']
        trials.append(pred)
        targets.append(y[va])
    actual = np.concatenate(targets)
    print(task, 'pooled, folds')
    for name in trials[0]:
        p = np.concatenate([t[name] for t in trials])
        print(name, round(score(task,p,actual), 5),
              [round(float(score(task, t[name], z)), 5) for t,z in zip(trials,targets)])
        if task == 'a':
            print('  errors', (actual!=p.argmax(1)).sum(), 'worst truth probabilities',
                  np.sort(p[np.arange(len(actual)), actual])[:6].round(5))
    return trials, targets


weights = {'a': {'student': .3, 'logs': .3, 'lda': .25, 'logit': .15},
           'b': {'ridge': .25, 'sigmoid': .2, 'cross': .2, 'boost': .35},
           'c': {'sparse': .8, 'poly': .2}}


def forecast(task, x, y, q):
    parts = {n: models[task](n, x, y, q) for n in weights[task]}
    total = sum(w*parts[n] for n, w in weights[task].items())
    return total, parts


def validate(task):
    x, y, batch = train_data(task)
    tr, va = check_split(task, y, batch)
    pred, parts = forecast(task, x[tr], y[tr], x[va])
    actual = y[va]
    print('reserve', task, 'rows', len(va))
    for k, p in dict(parts, chosen=pred).items():
        print(k, score(task, p, actual))
    if task == 'a':
        confidence = pred.max(1) >= .9
        mistakes = pred.argmax(1) != actual
        print('accuracy', 1-mistakes.mean(), 'confident errors',
              mistakes[confidence].sum(), 'of', confidence.sum())
    if task == 'b':
        print('simple mean', score(task, (parts['ridge']+parts['boost'])/2, actual))
    if task == 'c':
        for k in ['linear', 'boost']:
            print(k, score(task, models[task](k, x[tr], y[tr], x[va]), actual))
        print('RMSEs across recent batches',
              np.sqrt(np.mean(((pred-actual)**2).reshape(-1,30), axis=1)))


def export(task):
    x, y, _ = train_data(task)
    query = pd.read_csv(f'{task}_query.csv')
    if task == 'c':
        query = query.drop(columns='batch')
    expected = pd.read_csv(f'{task}_train.csv', nrows=0).drop(
        columns=['target', 'batch'], errors='ignore')
    assert query.columns.equals(expected.columns)
    predictions, _ = forecast(task, x, y, query.to_numpy())
    cols = ['p0', 'p1', 'p2'] if task == 'a' else ['prediction']
    out = pd.DataFrame(predictions, columns=cols)
    out.to_csv(f'{task}.csv', index=False)
    readback = pd.read_csv(f'{task}.csv')
    assert readback.columns.tolist() == cols and len(readback) == len(query)
    values = readback.to_numpy()
    assert np.isfinite(values).all() and np.allclose(out, values)
    if task == 'a':
        assert np.all(values > 0) and np.allclose(values.sum(axis=1), 1)
    print('exported', task, readback.shape)


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--validate']:
        for problem in 'abc':
            development(problem)
            validate(problem)
    for problem in 'abc':
        export(problem)
    print('process CPU seconds', time.process_time())
