"""Optional sensitivity analysis for M1.4 projections.
Families:
  predictors  - leave-one-predictor-out (LOPO): random forest refitted without each predictor, same quantities
  calibration - leave-one-calibration-map-out (LOIO): CTMC refitted without each calibration map, same suitability
Outputs per target: agreement map (share of variants with the nominal class), change-frequency map
(share of all runs, nominal included, that predict change), tables and an HTML report."""
import json, time
from pathlib import Path
import numpy as np
from prediktor_core.common.types import ClassRegistry
from prediktor_core.flus.endpoint_lp import quotas_from_generator, allocate
from prediktor_core.flus.contracts import hard_allowed
from prediktor_diagnostics.hindcast import distance_suitability, fit_generator
from prediktor_diagnostics.policy import backstop_suitability
from . import pipeline as P
from .legend import legend, qml_ramp


class _Without:
    """Project configuration view without one predictor (only to_dict is used by the Core random forest)."""
    def __init__(self, c, drop): self._c, self._drop = c, drop
    def to_dict(self):
        d = dict(self._c.to_dict()); d['predictors'] = [x for x in d['predictors'] if x['id'] != self._drop]; return d
    def __getattr__(self, k): return getattr(self._c, k)


def _suit(P_, a, M, K, CS):
    S = np.where(M[None], P_, 0.0); tot = S.sum(0); zero = M & (tot <= 0)
    S = np.where(tot > 0, S / np.where(tot > 0, tot, 1), 0.0)
    for i in range(K): S[i][zero & (a == i)] = 1.0
    return backstop_suitability(S, distance_suitability(a, K, M, cell_size=CS), M)['S']


def run_sensitivity(project_path, out_dir, plan=None, families=('predictors', 'calibration')):
    plan = dict(plan or {}); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    P.log('loading and verifying inputs'); c, v = P.load(project_path); years, L, M = P.history(v); CS = P.cell_size(v); grid = v.domains.grid
    origin = years[-1]; reg = v.classes; codes = np.asarray(reg.codes); K = len(codes)
    PRO = P.domain_prohibitions(c)
    P.log('selecting CTMC calibration configuration'); sel = P.select_configuration(years, L, M, origin, prohib=PRO)
    k, ys, _ = P.config_for(sel, years, L, M, origin)
    if k is None: raise RuntimeError('CTMC calibration failed for every configuration')
    a = np.where(M, reg.encode(np.where(M, L[origin], codes[0]), M), -1).astype(np.int64)
    allowed = hard_allowed(a, M, K, np.asarray(v.no_change) & M, tuple((j, np.asarray(m) & M) for j, m in v.destination_masks), v.transition_allowed)
    h = sel['eval_horizon']; rfy = P.rf_years(years, origin, h)
    preds = [x['id'] for x in c.to_dict()['predictors']]
    qmode = plan.get('quantity_model', P.QUANTITY_MODEL); _, pdyn, pat = P.predictor_fields(c, v)
    def quotas(cal_years, H, target=None):
        fq = fit_generator([L[y] for y in cal_years], cal_years, M, codes, unexposed_policy='censor_absorbing', rare_min_mean=P.RARE_MIN_MEAN)
        if not fq['fit'].valid: return None
        fq['Q'] = P.apply_prohibitions(fq['Q'], PRO(codes))
        if qmode == 'covariate':
            fut = target if (target is not None and pdyn and pat(target, True)) else None
            return P.covariate_quotas(fq['Q'], codes, L, M, list(cal_years), origin, H, pat, fut, plan.get('clamp_dynamic'), plan.get('intensity_link'))[1]
        return quotas_from_generator(fq['Q'], a, M, reg, H)[1]
    def alloc(S, q):
        r = allocate(a, M, allowed, S, q)
        if r.map is None: return None
        m = np.full(M.shape, -128, np.int64); m[M] = codes[np.asarray(r.map)[M]]; return m
    LEG, _ = legend(codes, project_path)
    rep = {'protocol': P.PROTOCOL, 'version': P.VERSION, 'mode': 'sensitivity', 'project': str(project_path), 'origin': origin, 'config': k, 'calib_years': ys,
           'families': list(families), 'predictors': preds, 'targets_out': [], 'plan': plan}
    for target in v.targets:
        H = target - origin; P.log(f'target {target}: nominal run')
        q0 = quotas(ys, H, target); P0, info0 = P.rf_suitability(c, v, rfy, origin, target, M, plan); S0 = _suit(P0, a, M, K, CS); m0 = alloc(S0, q0)
        ch0 = M & (m0 != L[origin]); n0 = int(ch0.sum()); variants = []; maps = []
        def record(fam, name, m, q, extra):
            if m is None: variants.append({'family': fam, 'left_out': name, 'status': 'ALLOCATION_FAILED'}); return
            ch = M & (m != L[origin]); same = int((ch0 & (m == m0)).sum())
            variants.append({'family': fam, 'left_out': name, 'changed_cells': int(ch.sum()), 'quota_changes': int(M.sum() - np.trace(q)),
                             'nominal_changes_reproduced': same / n0 if n0 else None, 'cells_different_from_nominal': int((M & (m != m0)).sum()),
                             'class_cells': {int(cc): int((m[M] == cc).sum()) for cc in codes}, **extra}); maps.append(m)
        if 'predictors' in families and len(preds) >= 2:
            for pid in preds:
                P.log(f'target {target}: without predictor {pid}')
                Pp, ip = P.rf_suitability(_Without(c, pid), v, rfy, origin, target, M, plan)
                record('predictors', pid, alloc(_suit(Pp, a, M, K, CS), q0), q0, {'brier_cv': ip['brier_cv'], 'delta_brier_cv': ip['brier_cv'] - info0['brier_cv']})
        if 'calibration' in families:
            for y in [y for y in ys if y != origin]:
                yy = [x for x in ys if x != y]
                if len(yy) < 2: continue
                P.log(f'target {target}: without calibration map {y}')
                q = quotas(yy, H, target)
                if q is None: variants.append({'family': 'calibration', 'left_out': y, 'status': 'CTMC_CALIBRATION_FAILED'}); continue
                record('calibration', y, alloc(S0, q), q, {})
        if maps:
            agree = np.mean([m == m0 for m in maps], 0); freq = np.mean([M & (m != L[origin]) for m in maps + [m0]], 0)
            P._write(out / f'M14_agreement_{target}.tif', np.where(M, agree, np.nan), grid, 'float32', np.nan)
            P._write(out / f'M14_change_frequency_{target}.tif', np.where(M, freq, np.nan), grid, 'float32', np.nan)
            qml_ramp(out / f'M14_agreement_{target}.qml', 0.0, 1.0, 'agreement', ('#d7191c', '#ffffbf', '#1a9641'))
            qml_ramp(out / f'M14_change_frequency_{target}.qml', 0.0, 1.0, 'change frequency')
            robust = float((ch0 & (agree >= 0.999)).sum() / n0) if n0 else None
        else: robust = None
        rep['targets_out'].append({'target': target, 'horizon': H, 'nominal_changes': n0, 'nominal_brier_cv': info0['brier_cv'],
                                   'nominal_class_cells': {int(cc): int((m0[M] == cc).sum()) for cc in codes},
                                   'robust_change_share': robust, 'variants': variants})
    rep['legend'] = {int(k_): {'name': v_[0]} for k_, v_ in LEG.items()}
    rep['seconds'] = time.monotonic() - t0; rep['status'] = 'COMPLETED'; P.log('finished')
    (out / 'M14_sensitivity_report.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    with open(out / 'M14_sensitivity_variants.csv', 'w', encoding='utf-8') as f:
        f.write('target,family,left_out,changed_cells,quota_changes,nominal_changes_reproduced,cells_different_from_nominal,delta_brier_cv,status\n')
        for t in rep['targets_out']:
            for x in t['variants']:
                f.write(f"{t['target']},{x['family']},{x['left_out']},{x.get('changed_cells', '')},{x.get('quota_changes', '')},{'' if x.get('nominal_changes_reproduced') is None else round(x['nominal_changes_reproduced'], 4)},{x.get('cells_different_from_nominal', '')},{'' if 'delta_brier_cv' not in x else round(x['delta_brier_cv'], 6)},{x.get('status', 'OK')}\n")
    from .report import html_sensitivity
    (out / 'M14_sensitivity_report.html').write_text(html_sensitivity(rep), encoding='utf-8')
    return rep
