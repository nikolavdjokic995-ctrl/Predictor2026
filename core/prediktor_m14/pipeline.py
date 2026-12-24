"""Predictor2026 M1.4: CTMC (quantities) + Core conditional random forest (location) + endpoint LP allocation,
with a built-in rolling-origin check on the user's history and an empirical uncertainty band for quantities.
The numerical Core (prediktor_core) is used unchanged.

Modes:
  check   - rolling-origin check on the user's history (K1-K4, null models, band coverage)
  project - projection for the project's target years with per-class uncertainty bands
"""
import json, time, math, hashlib, itertools, dataclasses
from pathlib import Path
import numpy as np
import rasterio
from prediktor_core.execution.admission import load_execution_project
from prediktor_core.inputs.verification import verify_phase
from prediktor_core.common.types import ClassRegistry
from prediktor_core.random_forest import conditional
from prediktor_core.random_forest.training import RFParameters
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.flus.endpoint_lp import quotas_from_generator, allocate
from prediktor_core.flus.contracts import hard_allowed
from prediktor_core.ctmc.projection import project as ctmc_project
from prediktor_diagnostics.hindcast import Fold, run_hindcast, distance_suitability, fit_generator
from prediktor_diagnostics.policy import backstop_suitability
from .legend import legend, qml_classes, qml_ramp
from .covariate_ctmc import CovariateCTMC, design
from prediktor_core.ctmc.projection import largest_remainder
from prediktor_core.flus.endpoint import fixed_round

import sys
VERSION = '1.5.0'
def log(msg):
    print(f'M14 {time.strftime("%H:%M:%S")} {msg}', file=sys.stderr, flush=True)
PROTOCOL = 'm14-pipeline-v5'
RARE_MIN_MEAN = 20
K4_TOL = 0.30
PLAN_RF = RFParameters(n_estimators=100, max_depth=10, alpha=1.0, min_samples_split=10, min_samples_leaf=5)
RF_CAP = 1250
ENVELOPE = json.loads((Path(__file__).parent / 'envelope_v1.json').read_text(encoding='utf-8'))


# ------------------------------------------------------------------ podaci
def load(project_path):
    c = load_execution_project(Path(project_path))
    v = verify_phase(c, 'final', strict_holdout=True)
    return c, v


def history(v):
    """Years, maps in source codes (-128 outside valid data), common mask (simulation domain ∩ valid in all years)."""
    years = [y for y, _ in v.historical]
    M = np.asarray(v.domains.simulation_mask) & np.asarray(v.domains.calibration_mask)
    L = {}
    for y, r in v.historical:
        vals = np.asarray(r.values).astype(np.int64); ok = np.asarray(r.valid)
        M = M & ok; L[y] = np.where(ok, vals, -128)
    return years, L, M


def cell_size(v):
    return float(v.domains.grid.cell_size_m)


# ------------------------------------------------------------------ izbor kalibracione konfiguracije (generalizacija VER49 D2'')
def is_regular(years):
    return len(years) < 3 or len(set(np.diff(years).tolist())) == 1


def eval_horizon(years):
    """Regular series: check horizon h = smallest multiple of the step that is >= 6 years.
    Irregular series (unequal gaps): h = None, checks use consecutive map pairs."""
    d = int(min(np.diff(years)))
    if not is_regular(years): return d, None
    return d, d * math.ceil(6 / d)


def calib_years(years, o, s, W):
    if s is None:  # irregular series: all maps up to the origin, optionally only the last W maps
        ys = [y for y in years if y <= o]; return ys if W is None else ys[-W:]
    lo = years[0] if W is None else max(years[0], o - W)
    ys = [o - k * s for k in range(0, 1000) if o - k * s >= lo]
    return sorted(y for y in ys if y in years)


def dev_folds(years, origin, h, d, n=4):
    if h is None:  # irregular series: consecutive pairs whose origin has at least one earlier map
        return [(years[i - 1], years[i]) for i in range(2, len(years)) if years[i] <= origin][-n:]
    step = max(2, d); out = []
    o = origin - h
    while o - d >= years[0] and len(out) < n:
        if o in years and o + h in years: out.append((o, o + h))
        o -= step
    return sorted(out)


def domain_prohibitions(c):
    """User transition rules whose restriction area covers the whole domain (scope 'domain'); they apply to the quantities too.
    Returns P(codes) -> boolean K x K matrix of prohibited off-diagonal transitions (P.pairs: the rules; P.raster_rules: area-only rules)."""
    d = c.to_dict().get('constraints') or {}; areas = {a['id']: a for a in d.get('restriction_areas', [])}
    pairs = [(r['from'], r['to']) for r in d.get('transition_rules', []) if areas.get(r['area_id'], {}).get('scope') == 'domain']
    raster_rules = [r for r in d.get('transition_rules', []) if areas.get(r['area_id'], {}).get('scope') != 'domain']
    def P(codes):
        codes = [int(x) for x in codes]; K = len(codes); Mx = np.zeros((K, K), bool)
        for f, t in pairs:
            fi = range(K) if f == 'all' else [codes.index(x) for x in f if x in codes]
            ti = range(K) if t == 'all' else [codes.index(x) for x in t if x in codes]
            for i in fi:
                for j in ti:
                    if i != j: Mx[i, j] = True
        return Mx
    P.pairs, P.raster_rules = pairs, raster_rules
    return P


def apply_prohibitions(Q, Mx):
    """Structural zeros: prohibited rates set to 0, diagonal re-balanced (rows keep summing to 0)."""
    if Q is None or Mx is None or not np.any(Mx): return Q
    Q = np.array(Q, float); Q[Mx] = 0.0; np.fill_diagonal(Q, 0.0); np.fill_diagonal(Q, -Q.sum(1)); return Q


def _quota_score(L, M, ys, o, t, prohib=None):
    tr = [L[y] for y in ys]; codes = np.unique(np.concatenate([x[M] for x in tr]))
    fq = fit_generator(tr, ys, M, codes, unexposed_policy='censor_absorbing', rare_min_mean=RARE_MIN_MEAN)
    if not fq['fit'].valid: return {'status': fq['fit'].status}
    a = np.where(M, np.searchsorted(codes, np.where(M, L[o], codes[0])), -1)
    Qp = apply_prohibitions(fq['Q'], prohib(codes) if prohib else None)
    _, q = quotas_from_generator(Qp, a, M, ClassRegistry(tuple(int(c) for c in codes)), t - o)
    N = int(M.sum()); u = np.unique(np.concatenate([codes, L[t][M]])); pred = np.zeros(len(u)); pred[np.searchsorted(u, codes)] = q.sum(0)
    obs = np.array([(L[t][M] == c).sum() for c in u]); qc = int(N - np.trace(q)); oc = int((L[o][M] != L[t][M]).sum())
    qd = float(abs(pred - obs).sum() / (2 * N)); ce = abs(qc - oc) / N
    return {'status': fq['fit'].status, 'qd': qd, 'ce': ce, 'score': qd + ce, 'quota_changes': qc, 'observed_changes': oc}


MIN_STEP_FRACTION = 0.5  # MDR-VER59 (adopted 22.12.2026): candidate CTMC steps s >= h * 0.5; annual maps -> steps 3 and 6


def select_configuration(years, L, M, origin, dh=None, min_step_fraction=None, prohib=None):
    """Choose the CTMC calibration configuration on development folds that end at or before `origin`.
    `dh` fixes (step, horizon) so that nested selections inside the check use the same fold design."""
    d, h = dh if dh is not None else eval_horizon(years)
    if h is None: combos = [(None, None), (None, 4), (None, 3)]; default = ('Mall', (None, None))
    else:
        frac = MIN_STEP_FRACTION if min_step_fraction is None else min_step_fraction
        steps = sorted({s for s in (d, 3 * d, 6 * d) if s <= h and (not frac or s >= h * frac)}) or [d]
        combos = list(itertools.product(steps, (None, 2 * h, h))); default = (f's{steps[0]}_Wall', (steps[0], None))
    folds = dev_folds(years, origin, h, d)
    grid = {}
    if not folds:
        return {'native_step': d, 'eval_horizon': h, 'spacing': 'regular' if h else 'irregular', 'dev_folds': [], 'grid': {}, 'ranking': [default[0]],
                'configs': {default[0]: default[1]}, 'warning': 'NO_DEV_FOLDS: history too short for configuration selection; all intervals are used'}
    for s, W in combos:
        key = (f's{s}_W{"all" if W is None else W}' if s is not None else ('Mall' if W is None else f'M{W}')); rows = []
        for o, t in folds:
            ys = calib_years(years, o, s, W)
            if len(ys) < 2: r = {'status': 'TOO_FEW_MAPS'}
            else:
                try: r = _quota_score(L, M, ys, o, t, prohib)
                except Exception as e: r = {'status': 'CORE_ERROR', 'error': f'{type(e).__name__}: {e}'}
            rows.append({'fold': [o, t], 'years': ys, **r})
        ok = all('score' in r for r in rows)
        grid[key] = {'s': s, 'W': W, 'folds': rows, 'mean_score': float(np.mean([r['score'] for r in rows])) if ok else None}
    cand = [(g['mean_score'], -(g['s'] or 0), -(g['W'] or 10 ** 6), k) for k, g in grid.items() if g['mean_score'] is not None]
    ranking = [c[3] for c in sorted(cand, key=lambda x: (round(x[0], 12), x[1], x[2]))]
    if not ranking: ranking = [default[0]]; grid.setdefault(default[0], {'s': default[1][0], 'W': default[1][1]})
    return {'native_step': d, 'eval_horizon': h, 'spacing': 'regular' if h else 'irregular', 'dev_folds': folds, 'grid': grid, 'ranking': ranking,
            'configs': {k: (grid[k]['s'], grid[k]['W']) for k in ranking}}


def config_for(sel, years, L, M, origin):
    tried = []
    for k in sel['ranking']:
        s, W = sel['configs'][k]; ys = calib_years(years, origin, s, W)
        ok = False
        if len(ys) >= 2:
            tr = [L[y] for y in ys]; codes = np.unique(np.concatenate([x[M] for x in tr]))
            ok = bool(fit_generator(tr, ys, M, codes, unexposed_policy='censor_absorbing', rare_min_mean=RARE_MIN_MEAN)['fit'].valid)
        tried.append({'config': k, 'years': ys, 'valid_fit': ok})
        if ok: return k, ys, tried
    return None, None, tried


# ------------------------------------------------------------------ lokacija: Core uslovni RF preko VerifiedPhase podskupa
def rf_years(years, origin, h):
    if h is None: return [y for y in years if y <= origin]  # irregular: all consecutive pairs up to the origin
    return sorted(y for y in (origin - k * h for k in range(0, 100)) if y >= years[0] and y in years)


def sub_phase(v, rf_ys, origin, target, mask):
    """VerifiedPhase za RF: trening na parovima rf_ys (poslednja = origin), predikcija za target."""
    hist = tuple((y, r) for y, r in v.historical if y in rf_ys)
    hp = tuple((y, i, r) for y, i, r in v.history_predictors if y in rf_ys)
    if target in v.targets: fp = tuple(x for x in v.future_predictors if x[0] == target)
    else:  # model check: covariates of the ORIGIN year (known at the origin; training also uses start-of-interval covariates)
        fp = tuple((target, i, r) for y, i, r in v.history_predictors if y == origin)
    rfm = tuple((y, np.asarray(m) & mask) for y, m in v.rf_masks if y in rf_ys)
    r0 = dict(v.historical)[origin]
    init = v.classes.encode(np.asarray(r0.values), mask)
    init = np.where(mask, init, -1).astype(np.int64)
    dom = dataclasses.replace(v.domains, simulation_mask=mask, calibration_mask=mask)
    meta = {**v.metadata, 'phase_input_digest': hashlib.sha256((v.metadata.get('phase_input_digest', '') + f'|m14|{rf_ys}|{origin}|{target}').encode()).hexdigest()}
    return dataclasses.replace(v, origin=origin, targets=(target,), historical=hist, history_predictors=hp, future_predictors=fp,
                               rf_masks=rfm, initial_lulc=init, domains=dom, metadata=meta)


def rf_suitability(c, v, rf_ys, origin, target, mask, plan, journal=None):
    vs = sub_phase(v, rf_ys, origin, target, mask)
    params = None if plan.get('tpe') else RFParameters(**plan.get('rf_parameters', dataclasses.asdict(PLAN_RF)))
    prof = REFERENCE_PROFILE if not plan.get('tpe_trials') else dataclasses.replace(REFERENCE_PROFILE, tpe_trials=int(plan['tpe_trials']))
    model, rep = conditional.fit_phase(vs, c, cap=int(plan.get('rf_cap', RF_CAP)), parameters=params, profile=prof,
                                       workers=int(plan.get('workers', 1)), journal=journal)
    P, prep = conditional.predict_phase(model, vs, c, target)
    P = np.nan_to_num(P, nan=0.0)
    return P, {'brier_cv': rep['brier_cv'], 'parameters': rep['parameters'], 'intervals': rep['intervals'], 'predict': prep}


# ------------------------------------------------------------------ opseg neizvesnosti
def envelope(E, origin_counts, level='0.90'):
    """E: K×K expected transitions (CTMC). Returns p, g, lower/upper bound per class."""
    E = np.asarray(E, float); p = E.sum(0)
    g = np.maximum((E.sum(0) - np.diag(E)) + (E.sum(1) - np.diag(E)), 1.0)
    lo_z, hi_z = ENVELOPE['class_z'][level]
    return p, g, np.maximum(p + g * lo_z, 0.0), p + g * hi_z


def total_envelope(Tp, level='0.90'):
    lo, hi = ENVELOPE['total_change_rel'][level]
    return max(Tp * (1 + lo), 0.0), Tp * (1 + hi)


# ------------------------------------------------------------------ input summary
def verify_inputs(project_path, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    log('loading and verifying inputs'); c, v = load(project_path); years, L, M = history(v)
    d, h = eval_horizon(years); folds = dev_folds(years, years[-1], h, d)
    warn = []
    if len(years) < 3: warn.append('Fewer than 3 historical maps: the model check is not possible and calibration uses a single interval.')
    if not folds: warn.append(f'History too short for a model check with a {h}-year horizon.')
    lim = 2 * (h or 6); far = [t for t in v.targets if t - years[-1] > lim]
    if far: warn.append(f'Targets {far} are more than {lim} years beyond the last map; quantity bands are extrapolated.')
    if h is None: warn.append('Maps have unequal time gaps: CTMC uses the actual intervals; the model check uses consecutive map pairs.')
    if int(M.sum()) < int(np.asarray(v.domains.simulation_mask).sum()): warn.append('Some domain cells are missing in at least one map and are excluded.')
    rep = {'status': 'VALID', 'years': years, 'classes': [int(x) for x in v.classes.codes], 'domain_cells': int(M.sum()), 'cell_size_m': cell_size(v),
           'predictors': [x['id'] for x in c.to_dict()['predictors']], 'targets': list(v.targets), 'native_step': d, 'eval_horizon': h,
           'spacing': 'regular' if h else 'irregular', 'check_folds': len(folds), 'warnings': warn}
    val, src, vw = resolve_validation(years, project_path, {})
    if vw: warn.append(vw)
    rep['validation'] = {'origin': val[0] if val else None, 'target': val[1] if val else None, 'source': src, 'suggested': list(suggested_validation(years) or [])}
    (out / 'M14_inputs.json').write_text(json.dumps(rep, indent=1)); log('finished'); return rep


# ------------------------------------------------------------------ quantities: CTMC with covariates (MDR-VER61, adopted)
QUANTITY_MODEL = 'covariate'  # 'baseline' = CTMC without covariates (plugin <= 1.3)


def predictor_fields(c, v):
    """Continuous user predictors (categorical ones are used only by the random forest).
    Returns (ids, dynamic?, at(year, future=False) -> list of 2-D arrays with NaN outside valid cells)."""
    preds = c.to_dict()['predictors']; ids = [p['id'] for p in preds if p['kind'] == 'continuous']
    dyn_ids = [p['id'] for p in preds if p['id'] in ids and p['temporal'] != 'static']; dyn = bool(dyn_ids)
    def fields(src):
        return {(y, i): np.where(np.asarray(r.valid), np.asarray(r.values, float), np.nan) for y, i, r in src if i in ids}
    hp, fp = fields(v.history_predictors), fields(v.future_predictors)
    def at(year, future=False):
        d = fp if future else hp
        return [d[(year, i)] for i in ids if (year, i) in d]
    at.ids, at.dyn_ids = ids, dyn_ids
    return ids, dyn, at


CLAMP_DYNAMIC = False  # user decision 22.12.2026: no clamping by default (option for sensitivity analysis)
INTENSITY_LINK = 'softplus'  # MDR-VER64: non-inferior to exp on 105 independent folds -> default


def out_of_range(at, ys, target, M):
    """Share of domain cells whose target-year value of each dynamic predictor lies outside the range of the calibration starts."""
    out = {}
    for j, i in enumerate(at.ids):
        if i not in at.dyn_ids: continue
        hist = np.concatenate([at(y)[j][M] for y in ys[:-1]]); fut = at(target, True)
        if len(fut) != len(at.ids): continue
        v = fut[j][M]; lo, hi = np.nanmin(hist), np.nanmax(hist)
        out[i] = {'below': float(np.mean(v < lo)), 'above': float(np.mean(v > hi))}
    return out


def covariate_quotas(Q, codes, L, M, ys, origin, H, at, future_target=None, clamp=None, link=None):
    """Expected endpoint counts and integer quotas from the CTMC with covariates.
    Covariates of calibration interval starts y: LULC start state of y + predictors of y. Projection: LULC state and predictors of the
    origin; with dynamic predictor projections for the target, the second half of the horizon uses the target-year predictors."""
    codes = np.asarray(codes); reg = ClassRegistry(tuple(int(x) for x in codes))
    pairs = [(design(y0, L, M, at(y0)), L[y0][M], L[y1][M], y1 - y0) for y0, y1 in zip(ys[:-1], ys[1:])]
    model = CovariateCTMC(Q, codes, link or INTENSITY_LINK).fit(pairs)
    if (CLAMP_DYNAMIC if clamp is None else clamp) and getattr(at, 'dyn_ids', None):
        model.clamp_cols = tuple(2 + at.ids.index(i) for i in at.dyn_ids)
    a = np.searchsorted(codes, L[origin][M]); Z0 = design(origin, L, M, at(origin))
    segs = [(H, Z0)] if future_target is None else [(H / 2, Z0), (H / 2, design(origin, L, M, at(future_target, True)))]
    E = model.expected(a, segs); E = np.clip(E, 0, None)
    f = E.sum(0) / E.sum(); f = f / f.sum(); rows_ = np.bincount(a, minlength=len(codes))
    q = fixed_round(E, rows_, largest_remainder(f, int(M.sum()), reg))
    if q is None: raise RuntimeError('QUOTA_CONSTRUCTION_FAILURE')
    return E, np.asarray(q), model.info


# ------------------------------------------------------------------ validation period
def settings_path(project_path):
    """Predictor2026 settings that the Core project schema does not hold (e.g. the chosen validation period):
    stored next to the project file as <project>.m14.json."""
    p = Path(project_path); return p.with_name(p.stem + '.m14.json')


def project_settings(project_path):
    try: return json.loads(settings_path(project_path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError): return {}


def suggested_validation(years):
    """Default validation: the check fold that ends at the newest map (same fold design as the model check)."""
    if len(years) < 3: return None
    d, h = eval_horizon(years); o = years[-1]
    f = dev_folds(years, o, h, d) + ([(o - h, o)] if h is not None and (o - h) in years and (o - h) - d >= years[0] else [])
    f = sorted(set(f)); last = [x for x in f if x[1] == years[-1]]
    return (last or f or [None])[-1]


def validation_options(years):
    """All admissible (origin, target) pairs: the origin needs at least one earlier map, the target is a later map."""
    return [(o, t) for i, o in enumerate(years) if i >= 1 for t in years if t > o]


def resolve_validation(years, project_path, plan):
    sug = suggested_validation(years)
    v = (plan or {}).get('validation') or project_settings(project_path).get('validation')
    if not v: return sug, 'suggested', None
    try: o, t = (int(v['origin']), int(v['target'])) if isinstance(v, dict) else (int(v[0]), int(v[1]))
    except (KeyError, TypeError, ValueError, IndexError): return sug, 'suggested', 'The chosen validation period could not be read; the suggested period is used.'
    if (o, t) not in validation_options(years):
        return sug, 'suggested', f'Validation {o} → {t} is not possible with these maps (the origin needs an earlier map and the target must be a later map); the suggested period is used.'
    return (o, t), 'user', None


# ------------------------------------------------------------------ CHECK mode
def run_check(project_path, out_dir, plan=None):
    plan = dict(plan or {}); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    log('loading and verifying inputs'); c, v = load(project_path); years, L, M = history(v); CS = cell_size(v)
    origin = years[-1]
    PRO = domain_prohibitions(c)
    log('selecting CTMC calibration configuration'); sel = select_configuration(years, L, M, origin, prohib=PRO)
    dom0 = np.asarray(v.domains.simulation_mask) & np.asarray(v.domains.calibration_mask)
    mask_note = None
    if int(M.sum()) < int(dom0.sum()):
        mask_note = (f'{int(dom0.sum()) - int(M.sum()):,} domain cells are missing (NoData) in at least one map and are excluded from every fold, '
                     'including folds that end before that map.')
    d, h = sel['native_step'], sel['eval_horizon']
    folds_y = dev_folds(years, origin, h, d) + ([(origin - h, origin)] if h is not None and (origin - h) in years and (origin - h) - d >= years[0] else [])
    val, val_src, val_warn = resolve_validation(years, project_path, plan)
    if val is not None: folds_y = sorted(set(folds_y) | {tuple(val)})
    folds_y = sorted(set(folds_y))
    rep = {'protocol': PROTOCOL, 'version': VERSION, 'mode': 'check', 'project': str(project_path), 'years': years, 'domain_cells': int(M.sum()),
           'native_step': d, 'eval_horizon': h, 'selection': {k: v_ for k, v_ in sel.items() if k != 'configs'}, 'selection_mode': 'nested',
           'validation': {'origin': val[0] if val else None, 'target': val[1] if val else None, 'source': val_src,
                          'suggested': list(suggested_validation(years) or []), 'warning': val_warn},
           'mask_note': mask_note, 'plan': plan, 'folds': []}
    if not folds_y:
        rep['verdict'] = 'NOT_CHECKABLE'; rep['warning'] = 'History too short for a check (at least 3 maps spanning the check horizon are required).'
        (out / 'M14_check_report.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False)); return rep
    folds, used, nested = [], {}, {}
    for o, t in folds_y:
        # nested selection: the configuration for a check fold is chosen only on folds that end at or before its origin,
        # so no map after the origin influences the quantities predicted for that fold
        if o not in nested:
            log(f'selecting CTMC configuration for origin {o} (maps after {o} hidden)')
            nested[o] = select_configuration(years, L, M, o, dh=(d, h), prohib=PRO)
        so = nested[o]
        k, ys, tried = config_for(so, years, L, M, o)
        if k is None: used[f'{o}_{t}'] = {'config': None, 'tried': tried}; continue
        role = 'validation' if val is not None and (o, t) == tuple(val) else 'development'
        fid = f'{role[0].upper()}_{o}_{t}'
        used[fid] = {'config': k, 'tried': tried, 'selected_on': [list(f) for f in so['dev_folds']],
                     'selection_warning': so.get('warning')}
        folds.append(Fold(fid, tuple(ys), t, role))
    qmode = plan.get('quantity_model', QUANTITY_MODEL); rep['quantity_model'] = qmode
    _, _, pat = predictor_fields(c, v); Efold, qinfo = {}, {}
    rep['transition_rules_in_quantities'] = [list(x) for x in PRO.pairs]
    def quota_model(f, Q, codes_f, a_f, mask):  # fold predictors: origin year only (no information after the origin)
        Q = apply_prohibitions(Q, PRO(codes_f))
        if qmode == 'covariate':
            E_, q_, inf_ = covariate_quotas(Q, codes_f, L, M, list(f.train), f.origin, f.target - f.origin, pat, link=plan.get('intensity_link', INTENSITY_LINK))
        else:
            pr, q_ = quotas_from_generator(Q, a_f, mask, ClassRegistry(tuple(int(x) for x in codes_f)), f.target - f.origin)
            E_, inf_ = np.asarray(pr.expected_endpoint_counts), None
        Efold[f.id] = E_; qinfo[f.id] = inf_; return E_, q_
    rflog = {}
    def rf_model(a, codes, mask, fold):
        log(f'fold {fold.id}: random forest training and prediction')
        P, info = rf_suitability(c, v, rf_years(years, fold.origin, h), fold.origin, fold.target, mask, plan)
        reg = list(v.classes.codes); K = len(codes); S = np.zeros((K, *mask.shape))
        for j, code in enumerate(reg):
            if int(code) in [int(x) for x in codes]: S[[int(x) for x in codes].index(int(code))] += P[j]
        tot = S.sum(0); zero = mask & (tot <= 0)
        S = np.where(tot > 0, S / np.where(tot > 0, tot, 1), 0.0)
        for i in range(K): S[i][zero & (a == i)] = 1.0
        rflog[fold.id] = info
        return backstop_suitability(S, distance_suitability(a, K, mask, cell_size=CS), mask)
    res = run_hindcast(lambda y: L[y], M, folds, out / 'hindcast', cell_size=CS, random_seeds=(1, 2, 3),
                       suitability_models={'core_rf': rf_model}, unexposed_policy='censor_absorbing', rare_min_mean=RARE_MIN_MEAN,
                       quota_model=quota_model if (qmode == 'covariate' or PRO.pairs) else None)
    cov = []
    for f, fr in zip(res['summary'], res['folds']):
        m = f['models']; ls = f['location_skill']
        row = {'fold': f['fold'], 'role': f['role'], 'calib_years': fr['fold']['train'], 'config': used[f['fold']]['config'],
               'config_selected_on': used[f['fold']]['selected_on'], 'fit_status': fr['fit_status'],
               'rare': fr.get('rare'), 'unexposed': fr.get('unexposed'), 'observed_changes': f['observed_changes']}
        if 'ctmc_distance' in m and 'core_rf' in m:
            qd, pq = m['ctmc_distance']['quantity_disagreement'], m['persistence']['quantity_disagreement']
            auc = ls.get('core_rf', {}).get('change_auc'); fom = m['core_rf']['FoM']
            row.update({'K1_auc': auc, 'K1_pass': auc is not None and auc >= 0.70, 'K2_FoM': fom, 'K2_FoM_random': m['ctmc_random']['FoM'],
                        'K2_pass': fom > m['ctmc_random']['FoM'], 'K3_qd': qd, 'K3_qd_persistence': pq, 'K3_pass': qd <= 1.5 * pq,
                        'K4_ratio': f['ctmc_quota_changes'] / f['observed_changes'] if f['observed_changes'] else None,
                        'K4_pass': bool(f['observed_changes']) and abs(f['ctmc_quota_changes'] / f['observed_changes'] - 1) <= K4_TOL,
                        'quota_changes': f['ctmc_quota_changes'], 'rf': rflog.get(f['fold'])})
            # pokrivenost opsega na istoriji korisnika
            o, t = int(f['fold'].split('_')[1]), int(f['fold'].split('_')[2]); ys = fr['fold']['train']
            tr = [L[y] for y in ys]; codes = np.unique(np.concatenate([x[M] for x in tr]))
            fq = fit_generator(tr, ys, M, codes, unexposed_policy='censor_absorbing', rare_min_mean=RARE_MIN_MEAN)
            if fq['fit'].valid:
                a = np.searchsorted(codes, np.where(M, L[o], codes[0]))[M]
                E = Efold[f['fold']] if f['fold'] in Efold else np.asarray(ctmc_project(fq['Q'], np.bincount(a, minlength=len(codes)), t - o).expected_endpoint_counts)
                row['quantity_model_classes'] = qinfo.get(f['fold'])
                p, g, lo, hi = envelope(E, None)
                for kk, code in enumerate(codes):
                    ob = int((L[t][M] == code).sum())
                    if ob >= ENVELOPE['calibration']['min_class_cells']:
                        cov.append({'fold': f['fold'], 'code': int(code), 'obs': ob, 'p': float(p[kk]), 'lo': float(lo[kk]), 'hi': float(hi[kk]), 'covered': bool(lo[kk] <= ob <= hi[kk])})
        else:
            row['note'] = 'CTMC calibration or random forest failed in this fold'
        rep['folds'].append(row)
    ok = [r for r in rep['folds'] if 'K1_pass' in r]
    rep['summary'] = {'folds': len(rep['folds']), 'evaluated': len(ok),
                      'location_pass_all': all(r['K1_pass'] and r['K2_pass'] for r in ok) if ok else None,
                      'quantity_pass_all': all(r['K3_pass'] and r['K4_pass'] for r in ok) if ok else None,
                      'median_FoM': float(np.median([r['K2_FoM'] for r in ok])) if ok else None,
                      'median_FoM_random': float(np.median([r['K2_FoM_random'] for r in ok])) if ok else None,
                      'median_auc': float(np.median([r['K1_auc'] for r in ok if r['K1_auc'] is not None])) if ok else None,
                      'envelope_coverage_90': float(np.mean([x['covered'] for x in cov])) if cov else None, 'envelope_checks': len(cov)}
    rep['envelope_checks'] = cov; rep['envelope'] = {k: ENVELOPE[k] for k in ('version', 'calibration', 'limits')}
    rep['seconds'] = time.monotonic() - t0; log('finished')
    (out / 'M14_check_report.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    from .report import html_check
    (out / 'M14_check_report.html').write_text(html_check(rep), encoding='utf-8')
    return rep


# ------------------------------------------------------------------ PROJECT mode
def _write(path, arr, grid, dtype, nodata):
    with rasterio.open(path, 'w', driver='GTiff', height=grid.rows, width=grid.cols, count=1, dtype=dtype, crs=grid.crs_wkt,
                       transform=rasterio.Affine.from_gdal(*grid.geotransform), compress='deflate', nodata=nodata) as ds:
        ds.write(arr.astype(dtype), 1)


def run_project(project_path, out_dir, plan=None):
    plan = dict(plan or {}); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    log('loading and verifying inputs'); c, v = load(project_path); years, L, M = history(v); CS = cell_size(v); grid = v.domains.grid
    origin = years[-1]; reg = v.classes; codes = np.asarray(reg.codes); K = len(codes)
    PRO = domain_prohibitions(c)
    sel = select_configuration(years, L, M, origin, prohib=PRO)
    k, ys, tried = config_for(sel, years, L, M, origin)
    rep = {'protocol': PROTOCOL, 'version': VERSION, 'mode': 'project', 'transition_rules_in_quantities': [list(x) for x in PRO.pairs], 'project': str(project_path), 'origin': origin, 'targets': list(v.targets),
           'years': years, 'domain_cells': int(M.sum()), 'selection': {k_: v_ for k_, v_ in sel.items() if k_ != 'configs'}, 'config': k, 'calib_years': ys,
           'config_tried': tried, 'plan': plan, 'warnings': [], 'targets_out': []}
    if k is None:
        rep['status'] = 'CTMC_CALIBRATION_FAILURE'; (out / 'M14_project_report.json').write_text(json.dumps(rep, indent=1)); return rep
    tr = [L[y] for y in ys]
    fq = fit_generator(tr, ys, M, codes, unexposed_policy='censor_absorbing', rare_min_mean=RARE_MIN_MEAN)
    rep['rare'] = fq['rare']; rep['unexposed'] = fq['unexposed']
    fq['Q'] = apply_prohibitions(fq['Q'], PRO(codes))
    if PRO.raster_rules: rep['warnings'].append('TRANSITION_RULES_AREA_ONLY: rules limited to restriction rasters affect allocation only, not the quantities')
    a = np.where(M, reg.encode(np.where(M, L[origin], codes[0]), M), -1).astype(np.int64)
    allowed = hard_allowed(a, M, K, np.asarray(v.no_change) & M, tuple((j, np.asarray(m) & M) for j, m in v.destination_masks), v.transition_allowed)
    rows0 = np.bincount(a[M], minlength=K)
    h = sel['eval_horizon']
    LEG, rep['legend_source'] = legend(codes, project_path); rep['cell_area_km2'] = CS * CS / 1e6
    rep['legend'] = {int(k_): {'name': v_[0], 'rgb': list(v_[1])} for k_, v_ in LEG.items()}
    qmode = plan.get('quantity_model', QUANTITY_MODEL); rep['quantity_model'] = {'method': qmode}
    _, pdyn, pat = predictor_fields(c, v)
    for target in v.targets:
        H = target - origin; log(f'target {target}: quantities, random forest, allocation')
        if qmode == 'covariate':
            fut = target if pdyn and pat(target, True) else None
            clamp = plan.get('clamp_dynamic', CLAMP_DYNAMIC); rep['quantity_model']['clamp_dynamic'] = bool(clamp)
            link = plan.get('intensity_link', INTENSITY_LINK); rep['quantity_model']['link'] = link
            E_cov, q, qinf = covariate_quotas(fq['Q'], codes, L, M, ys, origin, H, pat, fut, clamp, link); rep['quantity_model']['classes'] = qinf
            if fut is not None: rep['quantity_model'].setdefault('out_of_range', {})[str(target)] = out_of_range(pat, ys, target, M)
            proj = None
        else:
            proj, q = quotas_from_generator(fq['Q'], a, M, reg, H)
        P, info = rf_suitability(c, v, rf_years(years, origin, h), origin, target, M, plan, journal=out / f'tpe_{target}.json' if plan.get('tpe') else None)
        S = np.where(M[None], P, 0.0); tot = S.sum(0); zero = M & (tot <= 0)
        S = np.where(tot > 0, S / np.where(tot > 0, tot, 1), 0.0)
        for i in range(K): S[i][zero & (a == i)] = 1.0
        Sb = backstop_suitability(S, distance_suitability(a, K, M, cell_size=CS), M)
        r = allocate(a, M, allowed, Sb['S'], q)
        if r.map is None:
            rep['targets_out'].append({'target': target, 'status': r.status}); rep['warnings'].append(f'LP_{r.status}_{target}'); continue
        alloc = np.asarray(r.map)
        pred = np.full(M.shape, -128, np.int64); pred[M] = codes[alloc[M]]
        E = E_cov if proj is None else np.asarray(proj.expected_endpoint_counts); p, g, lo, hi = envelope(E, rows0)
        lo50, hi50 = envelope(E, rows0, '0.50')[2:]
        Tp = float(M.sum() - np.trace(E)); Tlo, Thi = total_envelope(Tp)
        pchange = 1.0 - np.take_along_axis(Sb['S'], np.clip(a, 0, K - 1)[None], 0)[0]
        _write(out / f'M14_projection_{target}.tif', pred, grid, 'int16', -128)
        _write(out / f'M14_change_suitability_{target}.tif', np.where(M, pchange, np.nan), grid, 'float32', np.nan)
        qml_classes(out / f'M14_projection_{target}.qml', LEG); qml_ramp(out / f'M14_change_suitability_{target}.qml', 0.0, 1.0, 'relative change suitability')
        cls = []
        for i, code in enumerate(codes):
            cls.append({'code': int(code), 'name': LEG[int(code)][0], 'origin_cells': int(rows0[i]), 'expected': float(p[i]), 'quota': int(q.sum(0)[i]), 'allocated': int((pred[M] == code).sum()),
                        'turnover': float(g[i]), 'low90': float(lo[i]), 'high90': float(hi[i]), 'low50': float(lo50[i]), 'high50': float(hi50[i]),
                        'narrow_warning': bool(g[i] < 10), 'rare_persistent': int(code) in fq['rare']['codes']})
        with open(out / f'M14_quantities_{target}.csv', 'w', encoding='utf-8') as fcsv:
            fcsv.write('code,name,origin_cells,expected,quota,allocated,low90,high90,low50,high50,turnover,narrow_warning,rare_persistent\n')
            for x in cls: fcsv.write(f"{x['code']},\"{x['name']}\",{x['origin_cells']},{x['expected']:.1f},{x['quota']},{x['allocated']},{x['low90']:.1f},{x['high90']:.1f},{x['low50']:.1f},{x['high50']:.1f},{x['turnover']:.1f},{int(x['narrow_warning'])},{int(x['rare_persistent'])}\n")
        warn = []
        if abs(H - ENVELOPE['calibration']['horizon_years']) > 0:
            warn.append(f'HORIZON_EXTRAPOLATION: horizon {H} years; the uncertainty band is calibrated for {ENVELOPE["calibration"]["horizon_years"]} years')
        if info['predict'].get('dynamic_predictor_warning'): warn.append('DYNAMIC_PREDICTORS: dynamic predictors for the target year change the suitability distribution')
        rep['targets_out'].append({'target': target, 'horizon': H, 'quota_changes': int(M.sum() - np.trace(q)), 'expected_changes': Tp,
                                   'total_change_90': [Tlo, Thi], 'classes': cls, 'rf': info, 'lp_status': str(getattr(r, 'status', '')),
                                   'backstop_cells': int(np.sum(M & ~np.asarray(Sb['primary_support']).any(0))) if 'primary_support' in Sb else None, 'warnings': warn})
    rep['envelope'] = {k_: ENVELOPE[k_] for k_ in ('version', 'calibration', 'limits')}
    failed = [t['target'] for t in rep['targets_out'] if 'classes' not in t]
    rep['failed_targets'] = failed
    rep['seconds'] = time.monotonic() - t0
    rep['status'] = 'COMPLETED' if not failed else ('PARTIAL' if len(failed) < len(rep['targets_out']) else 'FAILED')
    (out / 'M14_project_report.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    from .report import html_project
    (out / 'M14_project_report.html').write_text(html_project(rep), encoding='utf-8')
    return rep


