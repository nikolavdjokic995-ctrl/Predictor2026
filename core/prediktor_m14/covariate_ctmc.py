"""CTMC with covariates (MDR-VER61): proportional exit intensities.

q_ij(z) = lambda_i(z) * pi_ij  (j != i),  pi_ij = q_ij / sum_k!=i q_ik  from the baseline CTMC (Core),
lambda_i(z) = (-q_ii) * exp(beta_i' s_i(z)) / m_i,  s_i = standardisation on class-i calibration rows,
m_i = mean exp(beta_i' s_i(z)) over class-i cells at the starts of the calibration intervals.
beta_i: penalised maximum likelihood of the grouped continuous-time exit model
P(leave i within Delta | z) = 1 - exp(-Delta * exp(alpha_i + beta_i' s_i(z)))   (cloglog link, offset log Delta).
Projection: cells of each origin class are split into 10 quantile groups of beta_i' s_i(z); each group uses its mean z."""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import expm
from .quantity_x import lulc_covariates

L2, MIN_EXITS, GROUPS = 1.0, 50, 10
LP_CLIP = 10.0  # numerical guard against overflow (exp(10) ~ 2.2e4 times the class mean); bug fix after smoke test, not tuning


def design(year, L, M, static=(), dynamic=(), cache=None, cell=100.0, dyn_year=None):
    """Covariate matrix (cells in M x p): LULC start-state covariates of `year`, static predictors, dynamic predictors of dyn_year (default year)."""
    key = (year, dyn_year)
    if cache is not None and key in cache: return cache[key]
    sh, di = lulc_covariates(L[year], M, cell)
    cols = [sh, np.log1p(di)] + list(static) + [d[dyn_year if dyn_year is not None else year] for d in dynamic]
    X = np.stack([np.asarray(c, float)[M] for c in cols], axis=1)
    if cache is not None: cache[key] = X
    return X


def softplus(x): return np.logaddexp(0.0, x)


def _g(eta, link):
    """Intensity link g(eta) and its derivative."""
    if link == 'softplus':
        return softplus(eta), 0.5 * (1.0 + np.tanh(0.5 * eta))  # derivative = logistic sigmoid
    e = np.exp(np.clip(eta, -30, 30)); return e, e


def _fit_cloglog(Z, y, dt, link='exp'):
    """Penalised ML of P(exit within dt | z) = 1 - exp(-dt * g(alpha + beta'z)); exp link = complementary log-log."""
    n, p = Z.shape
    def f(w):
        a, b = w[0], w[1:]; eta = a + Z @ b; gv, gd = _g(eta, link); mu = dt * gv
        lp1 = np.log(-np.expm1(-np.maximum(mu, 1e-300)))
        ll = np.sum(y * lp1 - (1 - y) * mu)
        dl_dmu = y * np.exp(-mu) / np.maximum(-np.expm1(-mu), 1e-300) - (1 - y)
        g_eta = dl_dmu * dt * gd
        grad = -np.concatenate([[g_eta.sum()], Z.T @ g_eta]); grad[1:] += L2 * b
        return -ll + 0.5 * L2 * b @ b, grad
    rate = max(y.mean(), 1e-6) / max(dt.mean(), 1e-9)
    w0 = np.zeros(p + 1); w0[0] = np.log(rate) if link == 'exp' else np.log(np.expm1(rate))
    r = minimize(f, w0, jac=True, method='L-BFGS-B', options={'maxiter': 500})
    return r.x, bool(r.success)


class CovariateCTMC:
    def __init__(self, Q, codes, link='exp'):
        self.Q = np.asarray(Q, float); self.codes = np.asarray(codes); K = len(codes); self.link = link; self.alpha = [0.0] * K
        self.exit = -np.diag(self.Q).copy(); off = self.Q.copy(); np.fill_diagonal(off, 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            self.pi = np.where(self.exit[:, None] > 0, off / self.exit[:, None], 0.0)
        self.beta = [None] * K; self.mu = [None] * K; self.sd = [None] * K; self.m = np.ones(K); self.info = {}
        self.lo = [None] * K; self.hi = [None] * K; self.clamp_cols = ()

    def fit(self, pairs):
        """pairs: list of (Z_start (n x p), labels_start (n,), labels_end (n,), Delta)."""
        for k, c in enumerate(self.codes):
            rows = [(Z[ls == c], (le[ls == c] != c).astype(float), np.full(int((ls == c).sum()), float(d))) for Z, ls, le, d in pairs]
            Z = np.concatenate([r[0] for r in rows]); y = np.concatenate([r[1] for r in rows]); dt = np.concatenate([r[2] for r in rows])
            if Z.shape[0] == 0 or self.exit[k] <= 0 or y.sum() < MIN_EXITS or y.sum() == len(y):
                self.info[int(c)] = 'baseline (too few exits or no exposure)'; continue
            med = np.nanmedian(Z, 0); Z = np.where(np.isfinite(Z), Z, med)
            self.lo[k], self.hi[k] = Z.min(0), Z.max(0)  # historical range of each covariate for this class (used for clamping)
            mu, sd = Z.mean(0), Z.std(0); sd[sd == 0] = 1.0; S = (Z - mu) / sd
            w, ok = _fit_cloglog(S, y, dt, self.link)
            self.beta[k], self.mu[k], self.sd[k], self.alpha[k] = w[1:], mu, sd, float(w[0])
            self.m[k] = float(np.mean(self._mult(k, S @ w[1:])))
            self.info[int(c)] = {'link': self.link, 'alpha': round(float(w[0]), 4), 'beta': [round(float(v), 4) for v in w[1:]], 'converged': ok, 'exits': int(y.sum()), 'rows': int(len(y))}
        return self

    def _clamp(self, k, z):
        """Limit the clamp columns (dynamic predictors) to the range seen in calibration (rows or matrix)."""
        if not self.clamp_cols or self.lo[k] is None: return z
        z = np.array(z, float, copy=True); c = list(self.clamp_cols)
        z[..., c] = np.clip(z[..., c], self.lo[k][c], self.hi[k][c]); return z

    def _mult(self, k, lp):
        """Unnormalised intensity multiplier for linear predictor lp = beta's (exp: alpha cancels; softplus: alpha shapes the curve)."""
        if self.link == 'softplus': return softplus(self.alpha[k] + lp)
        return np.exp(np.clip(lp, -LP_CLIP, LP_CLIP))

    def _lam(self, k, z):
        if self.beta[k] is None: return self.exit[k]
        z = self._clamp(k, z)
        s = (np.where(np.isfinite(z), z, self.mu[k]) - self.mu[k]) / self.sd[k]
        return self.exit[k] * float(self._mult(k, s @ self.beta[k])) / self.m[k]

    def _Qz(self, z):
        lam = np.array([self._lam(k, z) for k in range(len(self.codes))])
        Qz = lam[:, None] * self.pi; np.fill_diagonal(Qz, -lam); return Qz

    def expected(self, a_idx, segments):
        """a_idx: origin class index per cell (n,); segments: list of (duration, Z (n x p)). Returns expected endpoint counts E (K x K)."""
        K = len(self.codes); E = np.zeros((K, K))
        for i in range(K):
            cells = np.flatnonzero(a_idx == i)
            if cells.size == 0: continue
            Z0 = self._clamp(i, segments[0][1][cells])
            if self.beta[i] is None: lp = np.zeros(cells.size)
            else: lp = ((np.where(np.isfinite(Z0), Z0, self.mu[i]) - self.mu[i]) / self.sd[i]) @ self.beta[i]
            edges = np.unique(np.quantile(lp, np.linspace(0, 1, GROUPS + 1)))
            grp = np.clip(np.searchsorted(edges, lp, side='right') - 1, 0, max(len(edges) - 2, 0))
            for g in np.unique(grp):
                sel = cells[grp == g]; v = np.zeros(K); v[i] = sel.size
                for dur, Z in segments:
                    v = v @ expm(self._Qz(np.nanmean(Z[sel], 0)) * dur)
                v = np.clip(v, 0, None); E[i] += v * (sel.size / v.sum())  # remove round-off; keep the cell count
        return E
