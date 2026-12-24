"""Frozen historical hindcast with null models and multi-scale metrics.

For each fold: fit the CTMC on the training maps only, build integer quotas
with the unchanged Core routines, allocate with every model, write and hash
the predictions, and only then read the target map. Oracle models (observed
transition quotas) are run after the target is read; they isolate allocation
skill from quantity error and are labelled as such.

Built-in models
  persistence      no change
  ctmc_random_sN   CTMC quotas, LP allocation with random suitability (seed N)
  ctmc_distance    CTMC quotas, LP allocation by distance to each destination
                   class in the origin map. The set of optimal LP solutions does
                   not depend on the distance scale, but among tied optima the
                   solver may return a different map; cell_size and scale_m are
                   therefore recorded and kept fixed for reproducibility.
  oracle_*         same allocators with observed quotas
User models are callables suitability(origin_idx, codes, mask, fold) -> S[K,H,W]
satisfying the Core suitability contract; they receive no target information.
"""
from dataclasses import dataclass, asdict
import hashlib, io, json, time
from pathlib import Path
import numpy as np
from scipy import ndimage
from prediktor_core.ctmc.optimization import fit_ctmc
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.types import ClassRegistry
from prediktor_core.flus.endpoint_lp import quotas_from_generator, allocate
from . import DIAGNOSTICS_PROTOCOL


@dataclass(frozen=True)
class Fold:
    id: str
    train: tuple
    target: int
    role: str = 'development'

    def __post_init__(self):
        t = tuple(int(y) for y in self.train)
        if len(t) < 2 or list(t) != sorted(set(t)) or int(self.target) <= t[-1]:
            raise ValueError('Fold needs >=2 increasing training years and a later target')
        object.__setattr__(self, 'train', t); object.__setattr__(self, 'target', int(self.target))

    @property
    def origin(self): return self.train[-1]


def expanding_folds(years, *, min_train=2, report_only=()):
    """Growing windows: train on years[:i], predict years[i]."""
    ys = sorted(int(y) for y in years)
    out = []
    for i in range(min_train, len(ys)):
        role = 'report_only' if ys[i] in set(report_only) else 'development'
        out.append(Fold(f'F{len(out) + 1}_{ys[i - 1]}_{ys[i]}', tuple(ys[:i]), ys[i], role))
    return out


def _sha(b): return hashlib.sha256(b).hexdigest()


def _backstop_count(a, out, support, mask):
    ids = np.flatnonzero(mask); chg = out.ravel()[ids] != a.ravel()[ids]
    unsup = ~support.reshape(support.shape[0], -1)[out.ravel()[ids], ids]
    return {'changed_cells': int(chg.sum()), 'backstop_cells': int((chg & unsup).sum())}


def quantity_windows(load_map, mask, folds, windows=(None, 2, 1), solver='newton_staged_v14'):
    """Rolling-origin comparison of CTMC calibration windows by quota quantity error only.
    windows: number of most recent intervals (None = all). Reads targets: use on development folds."""
    out = []
    for f in folds:
        tr = [np.asarray(load_map(y)).astype(np.int64) for y in f.train]; tgt = np.asarray(load_map(f.target)).astype(np.int64)
        codes = np.unique(np.concatenate([x[mask] for x in tr])); K = len(codes); reg = ClassRegistry(tuple(int(c) for c in codes))
        C = np.stack([np.bincount(np.searchsorted(codes, x[mask]) * K + np.searchsorted(codes, z[mask]), minlength=K * K).reshape(K, K) for x, z in zip(tr, tr[1:])])
        a = np.where(mask, np.searchsorted(codes, np.where(mask, tr[-1], codes[0])), -1); n = int(mask.sum())
        u = np.unique(np.concatenate([codes, tgt[mask]])); obs = np.array([(tgt[mask] == c).sum() for c in u])
        rows = {}
        for w in windows:
            ww = len(C) if w is None else min(w, len(C))
            key = 'all' if w is None else f'last{w}'
            if any(v['intervals'] == ww for v in rows.values()): continue
            fit = fit_ctmc(C[-ww:], np.diff(f.train)[-ww:], REFERENCE_PROFILE, solver=solver)
            if not fit.valid: rows[key] = {'intervals': ww, 'status': fit.status}; continue
            _, q = quotas_from_generator(fit.generator, a, mask, reg, f.target - f.origin)
            pred = np.zeros(len(u)); pred[np.searchsorted(u, codes)] = q.sum(0)
            rows[key] = {'intervals': ww, 'status': fit.status, 'quantity_disagreement': float(abs(pred - obs).sum() / (2 * n)),
                         'quota_changes': int(n - np.trace(q)), 'observed_changes': int((tr[-1][mask] != tgt[mask]).sum())}
        pers = float(abs(np.array([(tr[-1][mask] == c).sum() for c in u]) - obs).sum() / (2 * n))
        out.append({'fold': f.id, 'role': f.role, 'persistence_quantity_disagreement': pers, 'windows': rows})
    return out


def select_window(qw, *, development_only=True):
    """MDR-VER47 D2: minimal mean quantity disagreement over development folds; ties -> longer window."""
    score = {}
    for f in qw:
        if development_only and f['role'] != 'development': continue
        for k, v in f['windows'].items():
            if 'quantity_disagreement' in v: score.setdefault((k, v['intervals']), []).append(v['quantity_disagreement'])
    if not score: return None, {}
    best = min(score, key=lambda kv: (round(float(np.mean(score[kv])), 12), -kv[1]))
    return best[0], {f'{k}': float(np.mean(v)) for (k, _), v in score.items()}


def prepare_calibration(train_maps, mask, *, unexposed_policy=None, rare_min_mean=None):
    """Apply MDR-VER48b/49 to calibration maps. Returns censored maps, rate-estimation mask, codes and rule info."""
    trf = [np.asarray(x).copy() for x in train_maps]
    unexp = _unexposed(trf, mask) if unexposed_policy else []
    for k in unexp:
        cells = mask & (trf[-1] == k); trf[-1][cells] = trf[-2][cells]
    fmask = mask.copy(); rare = []
    if rare_min_mean:
        cnt = {int(c): np.mean([(x[mask] == c).sum() for x in trf]) for c in np.unique(np.concatenate([x[mask] for x in trf]))}
        rare = sorted(c for c, v in cnt.items() if v < rare_min_mean)
        if rare:
            rc = np.zeros(mask.shape, bool)
            for x in trf: rc |= np.isin(x, rare)
            fmask &= ~rc
    cf = np.unique(np.concatenate([x[fmask] for x in trf]))
    return trf, fmask, cf, unexp, rare


def fit_generator(train_maps, years, mask, codes, *, solver='newton_staged_v14', unexposed_policy=None, rare_min_mean=None):
    """CTMC fit with MDR-VER48b (unexposed classes) and MDR-VER49 (rare classes) rules.
    Returns dict(fit, Q over `codes` or None, unexposed, rare). Only calibration maps are used."""
    codes = np.asarray(codes); K = len(codes); n = int(mask.sum())
    trf, fmask, cf, unexp, rare = prepare_calibration(train_maps, mask, unexposed_policy=unexposed_policy, rare_min_mean=rare_min_mean)
    Kf = len(cf)
    C = np.stack([np.bincount(np.searchsorted(cf, x[fmask]) * Kf + np.searchsorted(cf, z[fmask]), minlength=Kf * Kf).reshape(Kf, Kf)
                  for x, z in zip(trf, trf[1:])])
    fit = fit_ctmc(C, np.diff(years), REFERENCE_PROFILE, solver=solver)
    Q = None
    if fit.valid:
        Q = np.zeros((K, K)); ix = np.searchsorted(codes, cf); Q[np.ix_(ix, ix)] = np.asarray(fit.generator)
    nu = int(sum((mask & (np.asarray(train_maps[-1]) == k)).sum() for k in unexp))
    nr = int((mask & ~fmask).sum())
    return {'fit': fit, 'Q': Q,
            'unexposed': {'policy': unexposed_policy, 'codes': [int(k) for k in unexp], 'origin_cells': nu, 'share': nu / n,
                          'warning': 'UNEXPOSED_CLASS_MATERIAL' if nu / n > 1e-3 else None},
            'rare': {'min_mean_cells': rare_min_mean, 'codes': rare, 'excluded_cells': nr, 'share': nr / n,
                     'warning': 'RARE_CLASS_MATERIAL' if nr / n > 1e-3 else None}}


def _unexposed(train_maps, mask):
    """Classes present only in the last calibration map (no observed initial exposure). MDR-VER48b."""
    if len(train_maps) < 2: return []
    early = set(np.unique(np.concatenate([x[mask] for x in train_maps[:-1]])).tolist())
    return sorted(set(np.unique(train_maps[-1][mask]).tolist()) - early)


def _to_oracle(S, pos, Ko, mask):
    So = np.zeros((Ko, *mask.shape)); So[pos] = S; return So


def _normalize(S, mask):
    S = np.where(mask, S, 0.0)
    tot = S.sum(0, keepdims=True)
    return np.divide(S, tot, out=np.zeros_like(S), where=tot > 0)


def random_suitability(K, mask, seed):
    r = np.random.default_rng(seed).random((K, *mask.shape)) + 1e-6
    return _normalize(r, mask)


def distance_suitability(origin_idx, K, mask, scale_m=1e5, cell_size=1.0):
    D = np.empty((K, *mask.shape))
    absent = []
    for k in range(K):
        mk = mask & (origin_idx == k)
        if mk.any(): D[k] = ndimage.distance_transform_edt(~mk) * cell_size
        else: D[k] = np.nan; absent.append(k)
    dmax = np.nanmax(D[:, mask]) if np.isfinite(D[:, mask]).any() else 0.0
    D = np.where(np.isnan(D), dmax, D)
    return _normalize(np.exp(-D / scale_m), mask)


def _auc(score, positive):
    """Mann-Whitney AUC with average ranks for ties; None if a class is empty."""
    from scipy.stats import rankdata
    n1 = int(positive.sum()); n0 = len(positive) - n1
    if n1 == 0 or n0 == 0: return None
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def location_skill(origin_idx, observed_idx, S, mask, *, min_cells=10):
    """Threshold-free location skill of a suitability stack, independent of LP.
    change_auc: per origin class, score 1-S[i] ranks cells that changed above stays.
    transition_auc: per observed transition i->j (>= min_cells), S[j] among origin-i cells.
    Means are weighted by the number of positive cells. Also reports score ties."""
    a = origin_idx[mask]; b = observed_idx[mask]; Sm = S[:, mask]
    K = S.shape[0]; ch, tr = [], []
    tie = []
    for i in range(K):
        sel = a == i
        if not sel.any(): continue
        stay = Sm[i, sel]; pos = b[sel] != i
        v = _auc(1 - stay, pos)
        if v is not None: ch.append((int(pos.sum()), v, i))
        u = np.unique(stay); tie.append((int(sel.sum()), len(u)))
        for j in range(K):
            if j == i: continue
            pj = b[sel] == j
            if pj.sum() >= min_cells:
                v = _auc(Sm[j, sel], pj)
                if v is not None: tr.append((int(pj.sum()), v, i, j))
    w = lambda rows: float(sum(n * v for n, v, *_ in rows) / sum(n for n, *_ in rows)) if rows else None
    return {'change_auc_weighted': w(ch), 'transition_auc_weighted': w(tr),
            'change_auc_by_origin': {str(i): {'positives': n, 'auc': v} for n, v, i in ch},
            'transition_auc': [{'from': i, 'to': j, 'positives': n, 'auc': v} for n, v, i, j in tr],
            'distinct_stay_scores_share': float(sum(u for _, u in tie) / sum(n for n, _ in tie)) if tie else None}


def tie_probe(a, mask, allowed, S, q, seeds=(11, 12, 13), magnitude=1e-9):
    """Re-solve the LP with tiny random score offsets that can only reorder tied cells.
    Returns the alternative maps (internal indices) keyed by seed."""
    out = {}
    for sd in seeds:
        off = np.random.default_rng(sd).random(S.shape) * magnitude
        r = allocate(a, mask, allowed, S, q, score_offset=off)
        out[sd] = r.map if r.map is not None else None
    return out


def compare_maps(origin, predicted, observed, mask, *, regions=None, block_sizes=(1, 5, 10, 20, 50)):
    """Categorical comparison of one predicted map with the observed map."""
    o, p, t = origin[mask], predicted[mask], observed[mask]
    n = len(o); H, W = mask.shape
    u = np.unique(np.concatenate([p, t]))
    pc = np.array([(p == c).sum() for c in u]); tc = np.array([(t == c).sum() for c in u])
    OA = float((p == t).mean()); Qd = float(abs(pc - tc).sum() / (2 * n))
    oc = o != t; pch = o != p
    hits = oc & pch & (p == t); wrong = oc & pch & (p != t); miss = oc & ~pch; fa = pch & ~oc
    den = int(hits.sum() + wrong.sum() + miss.sum() + fa.sum())
    r = {'n': int(n), 'OA': OA, 'quantity_disagreement': Qd, 'allocation_disagreement': float(1 - OA - Qd),
         'observed_changes': int(oc.sum()), 'predicted_changes': int(pch.sum()),
         'hits': int(hits.sum()), 'wrong_hits': int(wrong.sum()), 'misses': int(miss.sum()), 'false_alarms': int(fa.sum()),
         'FoM': float(hits.sum() / den) if den else None,
         'recall': float(hits.sum() / oc.sum()) if oc.any() else None,
         'precision': float(hits.sum() / pch.sum()) if pch.any() else None}
    blocks = {}
    for b in block_sizes:
        wb = (W + b - 1) // b
        bid = ((np.arange(H) // b)[:, None] * wb + (np.arange(W) // b)[None, :])[mask]
        nb = int(bid.max()) + 1; err = 0.0
        for c in u:
            err += np.abs(np.bincount(bid, weights=(p == c), minlength=nb) - np.bincount(bid, weights=(t == c), minlength=nb)).sum()
        blocks[str(b)] = float(err / (2 * n))
    r['class_fraction_error_by_block_cells'] = blocks
    if regions is not None:
        rg = np.asarray(regions)[mask]; per = {}
        for i in np.unique(rg):
            if i <= 0: continue
            s = rg == i; ni = int(s.sum())
            e = sum(abs(int((p[s] == c).sum()) - int((t[s] == c).sum())) for c in u) / (2 * ni)
            per[str(int(i))] = {'cells': ni, 'class_fraction_error': float(e), 'pred_changes': int((o[s] != p[s]).sum()), 'obs_changes': int((o[s] != t[s]).sum())}
        r['regions'] = per
        if per:
            r['region_class_fraction_error_mean'] = float(np.mean([v['class_fraction_error'] for v in per.values()]))
            r['region_change_count_MAE'] = float(np.mean([abs(v['pred_changes'] - v['obs_changes']) for v in per.values()]))
    return r


def run_hindcast(load_map, mask, folds, out_dir, *, cell_size=1.0, regions=None, block_sizes=(1, 5, 10, 20, 50),
                 random_seeds=(1, 2, 3), solver='newton_staged_v14', suitability_models=None, include_oracle=True, tie_seeds=(11, 12, 13), rate_window=None, unexposed_policy=None, rare_min_mean=None, quota_model=None):
    """load_map(year) -> int array of codes. mask: common valid domain (bool).
    quota_model(fold, Q, codes, a, mask) -> (expected endpoint counts, integer quotas): optional replacement of the CTMC quotas.
    Returns a dict; also writes frozen predictions and results to out_dir."""
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.ndim != 2 or not mask.any(): raise ValueError('Invalid mask')
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    user = dict(suitability_models or {})
    res = {'protocol': DIAGNOSTICS_PROTOCOL, 'domain_cells': int(mask.sum()), 'solver': solver, 'folds': []}
    for f in folds:
        log = []; t0 = time.monotonic()
        def read(y, kind):
            log.append(f'{kind}:{y}'); a = np.asarray(load_map(y))
            if a.shape != mask.shape or a.dtype.kind not in 'iu': raise ValueError(f'Map {y} invalid')
            return a.astype(np.int64)
        tr = [read(y, 'train') for y in f.train]
        codes = np.unique(np.concatenate([x[mask] for x in tr])); K = len(codes)
        reg = ClassRegistry(tuple(int(c) for c in codes))
        w = len(tr) - 1 if rate_window is None else min(int(rate_window), len(tr) - 1)
        fq = fit_generator(tr[-(w + 1):], f.train[-(w + 1):], mask, codes, solver=solver,
                           unexposed_policy=unexposed_policy, rare_min_mean=rare_min_mean)
        fit = fq['fit']
        row = {'fold': asdict(f), 'codes': codes.tolist(), 'fit_status': fit.status, 'fit_valid': bool(fit.valid), 'access_log': log,
               'rate_window_intervals': w, 'rate_window_years': list(f.train[-(w + 1):])}
        if unexposed_policy: row['unexposed'] = fq['unexposed']
        if rare_min_mean: row['rare'] = fq['rare']
        Qfull = fq['Q']
        a = np.where(mask, np.searchsorted(codes, np.where(mask, tr[-1], codes[0])), -1)
        preds = {'persistence': a.copy()}; status = {}; stacks = {}; supports = {}
        if fit.valid:
            if quota_model is None:
                proj, q = quotas_from_generator(Qfull, a, mask, reg, f.target - f.origin); Eexp = proj.expected_endpoint_counts
            else:
                Eexp, q = quota_model(f, Qfull, codes, a, mask); row['quota_source'] = 'quota_model'
            row['ctmc_expected_changes'] = float(mask.sum() - np.trace(np.asarray(Eexp)))
            row['ctmc_quota_changes'] = int(mask.sum() - np.trace(q))
            allowed = np.ones((K, *mask.shape), bool)
            models = {'ctmc_distance': lambda: distance_suitability(a, K, mask, cell_size=cell_size)}
            for s in random_seeds: models[f'ctmc_random_s{s}'] = (lambda s=s: random_suitability(K, mask, s))
            for name, fn in user.items(): models[name] = (lambda fn=fn: fn(a, codes, mask, f))
            for name, mk in models.items():
                t1 = time.monotonic(); S = mk(); sup = None
                if isinstance(S, dict): sup = S.get('primary_support'); S = S['S']
                r = allocate(a, mask, allowed, S, q)
                status[name] = {'status': r.status, 'seconds': time.monotonic() - t1,
                                'hard_flow': r.metadata.get('hard_flow'), 'rf_flow': r.metadata.get('rf_flow')}
                if sup is not None and r.map is not None: status[name].update(_backstop_count(a, r.map, sup, mask))
                if not name.startswith('ctmc_random'): stacks[name] = S
                if sup is not None: supports[name] = sup
                if r.map is not None:
                    preds[name] = r.map
                    if tie_seeds and not name.startswith('ctmc_random'):
                        for sd, alt in tie_probe(a, mask, allowed, S, q, tie_seeds).items():
                            if alt is not None: preds[f'{name}__tie{sd}'] = alt
        dec = {k: np.where(mask, codes[np.clip(v, 0, K - 1)], -1).astype(np.int32) for k, v in preds.items()}
        buf = io.BytesIO(); np.savez_compressed(buf, **dec); blob = buf.getvalue()
        frozen = out / f'{f.id}_frozen_predictions.npz'; frozen.write_bytes(blob)
        row['frozen_sha256'] = _sha(blob); row['model_status'] = status
        (out / f'{f.id}_frozen.json').write_text(json.dumps({k: row[k] for k in row if k != 'access_log'} | {'access_log_before_target': list(log)}, indent=1))
        log.append('freeze')
        tgt = read(f.target, 'target')
        if include_oracle:
            o = tr[-1]; oc = np.unique(np.concatenate([codes, tgt[mask]])); Ko = len(oc)  # superset of training registry
            ao = np.where(mask, np.searchsorted(oc, np.where(mask, o, oc[0])), -1)
            qo = np.bincount(ao[mask] * Ko + np.searchsorted(oc, tgt[mask]), minlength=Ko * Ko).reshape(Ko, Ko)
            allowed = np.ones((Ko, *mask.shape), bool)
            omodels = {'oracle_distance': distance_suitability(ao, Ko, mask, cell_size=cell_size)}
            for s in random_seeds: omodels[f'oracle_random_s{s}'] = random_suitability(Ko, mask, s)
            pos = np.searchsorted(oc, codes)
            for name, S in stacks.items():
                if name == 'ctmc_distance': continue
                So = np.zeros((Ko, *mask.shape)); So[pos] = S   # same scores; target-only classes get 0
                omodels[f'oracle_{name}'] = So
            for name, S in omodels.items():
                r = allocate(ao, mask, allowed, S, qo)
                status[name] = {'status': r.status, 'hard_flow': r.metadata.get('hard_flow'), 'rf_flow': r.metadata.get('rf_flow')}
                base = name[len('oracle_'):]
                if base in supports and r.map is not None:
                    so = np.zeros((Ko, *mask.shape), bool); so[pos] = supports[base]
                    status[name].update(_backstop_count(ao, r.map, so, mask))
                if r.map is not None:
                    dec[name] = np.where(mask, oc[r.map.clip(0)], -1).astype(np.int32)
                    if tie_seeds and not 'random' in name:
                        for sd, alt in tie_probe(ao, mask, allowed, S, qo, tie_seeds).items():
                            if alt is not None: dec[f'{name}__tie{sd}'] = np.where(mask, oc[alt.clip(0)], -1).astype(np.int32)
            tidx = np.where(mask, np.searchsorted(oc, np.where(mask, tgt, oc[0])), -1)
            row['location_skill'] = {name: location_skill(ao, tidx, _to_oracle(S, pos, Ko, mask), mask)
                                     for name, S in stacks.items()}
            row['location_skill']['random_reference'] = location_skill(ao, tidx, random_suitability(Ko, mask, 99), mask)
        row['metrics'] = {k: compare_maps(tr[-1], v, tgt, mask, regions=regions, block_sizes=block_sizes) for k, v in dec.items()}
        row['access_log'] = log; row['seconds'] = time.monotonic() - t0
        if log.index('freeze') > log.index(f'target:{f.target}'): raise AssertionError('Target read before freeze')
        res['folds'].append(row)
        (out / 'hindcast_results.json').write_text(json.dumps(res, indent=1))
    res['summary'] = summarize(res)
    (out / 'hindcast_results.json').write_text(json.dumps(res, indent=1))
    return res


def _mean(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def summarize(res):
    """Per fold: model families with seeds averaged; skill against persistence."""
    out = []
    for f in res['folds']:
        fam = {}; ties = {}
        for k, v in f['metrics'].items():
            if '__tie' in k:
                base = k.split('__tie')[0]; ref = f['metrics'][base]
                ties.setdefault(base, {'FoM_values': [ref['FoM']]})['FoM_values'].append(v['FoM'])
                continue
            fam.setdefault(k.split('_s')[0] if '_random_s' in k else k, []).append(v)
        rows = {}
        for k, vs in fam.items():
            rows[k] = {'predicted_changes': _mean(vs, 'predicted_changes'), 'FoM': _mean(vs, 'FoM'),
                       'quantity_disagreement': _mean(vs, 'quantity_disagreement'), 'OA': _mean(vs, 'OA'),
                       'class_fraction_error_by_block_cells': {b: float(np.mean([v['class_fraction_error_by_block_cells'][b] for v in vs])) for b in vs[0]['class_fraction_error_by_block_cells']}}
        pers = rows['persistence']['class_fraction_error_by_block_cells']
        for k, r in rows.items():
            r['beats_persistence_blocks'] = [b for b, e in r['class_fraction_error_by_block_cells'].items() if e < pers[b]]
        q = f.get('ctmc_quota_changes'); obs = rows['persistence']['predicted_changes']
        observed = f['metrics']['persistence']['observed_changes']
        for base, t in ties.items():
            vals = [x for x in t['FoM_values'] if x is not None]
            t['FoM_min'] = min(vals) if vals else None; t['FoM_max'] = max(vals) if vals else None
        out.append({'fold': f['fold']['id'], 'role': f['fold']['role'], 'observed_changes': observed, 'ctmc_quota_changes': q,
                    'tie_sensitivity': ties, 'location_skill': {k: {'change_auc': v['change_auc_weighted'], 'transition_auc': v['transition_auc_weighted'], 'distinct_stay_scores_share': v['distinct_stay_scores_share']} for k, v in f.get('location_skill', {}).items()},
                    'quantity_ratio_ctmc_to_observed': (q / observed) if (q is not None and observed) else None, 'models': rows})
    return out
