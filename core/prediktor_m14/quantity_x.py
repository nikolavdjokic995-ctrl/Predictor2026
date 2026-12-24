"""CTMC-X (MDR-VER60): predictors adjust CTMC quantities.

For every origin class i a logistic propensity model pi_i(x) = P(class i changes within a calibration interval | x at its start)
is fitted on the calibration map pairs. The off-diagonal rates of class i are multiplied by
    r_i = mean pi_i(x at origin, cells of class i) / mean pi_i(x at interval starts, cells of class i),
clipped to [0.25, 4]. Covariates: user static predictors, optional dynamic predictors (per year), and two LULC-derived
covariates computed from the map at the start of each interval: share of the same class within 1 km and distance to the
nearest cell of another class. Core is not changed: the adjusted generator is passed to the same quota/LP functions."""
import numpy as np
from scipy import ndimage, signal

C_REG, MIN_CHANGES, R_LO, R_HI, RADIUS_M = 1.0, 50, 0.25, 4.0, 1000.0


def _disk(cell):
    k = int(round(RADIUS_M / cell)); yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return ((xx ** 2 + yy ** 2) <= k * k).astype(np.float64)


def lulc_covariates(lmap, mask, cell=100.0):
    """Same-class share within 1 km and distance (m) to the nearest in-domain cell of another class, for every cell."""
    fp = _disk(cell); den = signal.fftconvolve(mask.astype(float), fp, mode='same')
    share = np.zeros(lmap.shape); dist = np.zeros(lmap.shape)
    for c in np.unique(lmap[mask]):
        m = mask & (lmap == c)
        s = signal.fftconvolve(m.astype(float), fp, mode='same') / np.maximum(den, 1e-9)
        share[m] = np.clip(s[m], 0, 1)
        d = ndimage.distance_transform_edt(m | ~mask) * cell
        dist[m] = d[m]
    return share, dist


def _design(year, L, M, static, dynamic, cache, cell):
    if year not in cache:
        sh, di = lulc_covariates(L[year], M, cell)
        cols = [sh, np.log1p(di)] + list(static) + [d[year] for d in dynamic]
        cache[year] = np.stack([c[M] for c in cols], axis=1).astype(np.float64)
    return cache[year]


def adjust_generator(Q, codes, L, M, ys, origin, static=(), dynamic=(), cell=100.0):
    """Return (Q_X, info). static: list of 2-D arrays; dynamic: list of {year: 2-D array} (must hold every year in ys and origin)."""
    from sklearn.linear_model import LogisticRegression
    codes = np.asarray(codes); Qx = np.array(Q, dtype=float); cache = {}; info = {'r': {}, 'skipped': {}}
    starts = list(zip(ys[:-1], ys[1:]))
    Xs = {y: _design(y, L, M, static, dynamic, cache, cell) for y, _ in starts}
    Xo = _design(origin, L, M, static, dynamic, cache, cell)
    lab = {y: L[y][M] for y in set(ys) | {origin}}
    for k, c in enumerate(codes):
        rows = [(Xs[a], (lab[b][lab[a] == c] != c).astype(int), lab[a] == c) for a, b in starts]
        X = np.concatenate([x[sel] for x, _, sel in rows]) if rows else np.zeros((0, Xo.shape[1]))
        y = np.concatenate([yy for _, yy, _ in rows]) if rows else np.zeros(0, int)
        xo = Xo[lab[origin] == c]
        if X.shape[0] == 0 or xo.shape[0] == 0 or y.sum() < MIN_CHANGES or len(np.unique(y)) < 2 or Q[k].sum() == 0 and np.all(Q[k] == 0):
            info['skipped'][int(c)] = 'too few changes or no exposure'; continue
        med = np.nanmedian(X, axis=0); X = np.where(np.isfinite(X), X, med); xo = np.where(np.isfinite(xo), xo, med)
        mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
        lr = LogisticRegression(C=C_REG, max_iter=500).fit((X - mu) / sd, y)
        p_cal = lr.predict_proba((X - mu) / sd)[:, 1].mean(); p_o = lr.predict_proba((xo - mu) / sd)[:, 1].mean()
        r = float(np.clip(p_o / max(p_cal, 1e-12), R_LO, R_HI)); info['r'][int(c)] = round(r, 4)
        off = np.ones(len(codes), bool); off[k] = False
        Qx[k, off] = Q[k, off] * r; Qx[k, k] = -Qx[k, off].sum()
    return Qx, info
