"""M1.1 CTMC leave-one-interval-out, on the unchanged phase domain.

Deterministic point projections only. No RF/FLUS, bootstrap or interval
selection based on the holdout. Durable alternatives are independent tasks;
standard workflow dispatch and project CSV assembly are reserved for R4D.
"""
from dataclasses import asdict
from itertools import combinations
import numpy as np
import scipy
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.exceptions import IntegrityError, NumericalError
from prediktor_core.ctmc.generator import validate_history
from prediktor_core.ctmc.optimization import fit_ctmc, _monotone_absorbing_case
from prediktor_core.ctmc.projection import project, largest_remainder
from prediktor_core.ctmc.report import phase_ctmc_inputs, plain
from prediktor_core.execution import TaskId, cache_key, Outcome, SafeInterruption
from prediktor_core.execution.cross_run import environment_identity
from prediktor_core.execution.durable import array_identity
from prediktor_core.inputs.identity import configuration_digest

PROFILE = 'ctmc_loio_v1'


def temporal_alternatives(years):
    intervals = list(zip(years[:-1], years[1:]))
    if len(intervals) < 2:
        return []
    return [{'id': f'LOIO_{i+1:04d}', 'omit_interval': list(iv),
             'retain_intervals': [list(x) for j, x in enumerate(intervals) if j != i]}
            for i, iv in enumerate(intervals)]


def _comparison(fractions, observed, classes):
    if observed is None or not observed['comparable'] or fractions is None:
        return None
    a = np.zeros(len(observed['classes']))
    a[np.searchsorted(observed['classes'], classes.codes)] = fractions
    d = a - np.asarray(observed['fractions'])
    return {'class_codes': observed['classes'], 'fractions': a.tolist(),
            'signed_error': d.tolist(), 'absolute_error': abs(d).tolist(),
            'QD': float(abs(d).sum()/2)}


def _range(values):
    return None if not values else {'min': min(values), 'max': max(values)}


def _fit_diagnostics(fit, origin, horizons, profile):
    starts = [s for s in fit.starts if s.status == 'VALID']
    pairs = list(combinations(starts, 2))
    def max_diff(arrays):
        return max((float(np.max(np.abs(x-y))) for x, y in combinations(arrays, 2)), default=None)
    projection_spread = []
    for h in horizons:
        valid, errors = [], []
        for s in starts:
            try:
                valid.append(project(s.generator, origin, h, profile=profile).fractions)
            except NumericalError as exc:
                errors.append({'start': s.start, 'reason': str(exc)})
        projection_spread.append({'horizon': h, 'n_valid_starts': len(valid),
                                  'max_abs_fraction_difference': max_diff(valid), 'errors': errors})
    return {'valid_start_count': len(starts), 'valid_start_pairs': len(pairs),
            'log_likelihood_range': _range([s.log_likelihood for s in starts]),
            'max_abs_log_likelihood_difference': max((abs(a.log_likelihood-b.log_likelihood) for a,b in pairs), default=None),
            'max_abs_rate_difference': max_diff([s.generator for s in starts]),
            'projection_spread': projection_spread}


def _alternative(v, C, durations, origin, years, index, base, observed, profile):
    keep = np.arange(len(C)) != index
    counts, times = validate_history(C[keep], durations[keep])
    exposure = counts.sum(axis=(0, 2), dtype=np.int64)
    # Count-time exposure is descriptive; the eligibility criterion is initial counts.
    count_time = (counts.sum(axis=2)*times[:, None]).sum(axis=0)
    alt = temporal_alternatives(years)[index]
    row = {**alt, 'omitted_index': index, 'omitted_duration': float(durations[index]),
           'retained_durations': times.tolist(), 'retained_counts': counts.tolist(),
           'initial_exposure_counts': exposure.tolist(), 'initial_count_years': count_time.tolist(),
           'normalization_years': float(np.median(times)), 'fit': None, 'diagnostics': None,
           'generator_delta_per_year': None, 'projections': [], 'reason': None}
    if np.any(exposure == 0):
        row.update(status='INSUFFICIENT_EXPOSURE', reason='Absent initial exposure',
                   absent_initial_classes=[c for c,n in zip(v.classes.codes,exposure) if n==0])
        return row
    witness = _monotone_absorbing_case(counts)
    try:
        fit = fit_ctmc(counts, times, profile)
    except NumericalError as exc:
        row.update(status='FIT_FAILED', reason=str(exc)); return row
    row['fit'] = plain(asdict(fit))
    row['diagnostics'] = _fit_diagnostics(fit, origin, [y-v.origin for y in v.targets], profile)
    if witness:
        row.update(status='NONATTAINED_SUPREMUM_WITNESS', reason='Deterministic source-to-sink witness; no finite maximum'); return row
    if not fit.valid:
        row.update(status='FIT_FAILED', reason='No valid numerical CTMC fit'); return row
    row['status'] = 'ZERO_GENERATOR_WARNING' if not counts[:, ~np.eye(v.classes.size,dtype=bool)].any() else 'NUMERICAL_FIT_WITH_CAVEAT'
    row['generator_delta_per_year'] = (fit.generator - np.asarray(base['generator'])).tolist()
    n = v.domains.n_sim; area = v.domains.grid.cell_area_m2/10000
    for year in v.targets:
        ref = next(p for p in base['projections'] if p['year']==year)
        out = {'year': year, 'horizon': year-v.origin, 'projection_status': 'VALID_PROJECTION',
               'quota_status': 'NOT_COMPUTED', 'comparison_status': 'REFERENCE_UNAVAILABLE',
               'reason': None, 'quota_reason': None, 'projection': None, 'target_quotas': None,
               'reference_projection': ref, 'delta_fraction': None, 'delta_area_ha': None,
               'alternative_area_ha': None, 'reference_area_ha': None, 'relative_delta_percent': None,
               'delta_transition_probabilities': None, 'half_l1_fraction': None,
               'delta_target_counts': None, 'validation': None}
        try:
            p = project(fit.generator, origin, year-v.origin, profile=profile)
        except NumericalError as exc:
            out.update(projection_status='PROJECTION_FAILED', reason=str(exc)); row['projections'].append(out); continue
        out['projection'] = plain(asdict(p)); out['alternative_area_ha'] = (p.fractions*n*area).tolist()
        try:
            q = largest_remainder(p.fractions,n,v.classes)
            out.update(target_quotas=q.tolist(),quota_status='VALID_QUOTA')
            if ref['quotas'] is not None:
                out['delta_target_counts'] = (q-np.asarray(ref['quotas'],dtype=np.int64)).tolist()
        except NumericalError as exc:
            out.update(quota_status='QUOTA_FAILED',quota_reason=str(exc))
        if ref['fractions'] is not None:
            f = np.asarray(ref['fractions']); d = p.fractions-f
            if abs(d.sum()) > 2*profile.probability_sum_tol:
                raise IntegrityError('LOIO fraction difference does not conserve quantity')
            out.update(comparison_status='AVAILABLE',delta_fraction=d.tolist(),
                       delta_area_ha=(d*n*area).tolist(),reference_area_ha=(f*n*area).tolist(),
                       relative_delta_percent=[None if a==0 else float(100*b/a) for a,b in zip(f,d)],
                       delta_transition_probabilities=(p.transition_probabilities-np.asarray(ref['transition_probabilities'])).tolist(),
                       half_l1_fraction=float(abs(d).sum()/2))
        if observed is not None:
            alt_eval = _comparison(p.fractions,observed,v.classes)
            ref_eval = _comparison(ref['fractions'],observed,v.classes)
            out['validation'] = {'coverage':observed['coverage'],'reason':observed['reason'],
                'alternative':alt_eval,'reference':ref_eval,'delta_QD':None if alt_eval is None or ref_eval is None else alt_eval['QD']-ref_eval['QD']}
        row['projections'].append(out)
    return row


def _observed(config,v):
    if v.phase != 'validation': return None
    from prediktor_core.inputs.verification import evaluation_inputs
    raster,mask,union = evaluation_inputs(config,v)
    n=int(mask.sum()); full=n==v.domains.n_sim
    return {'identity':raster.metadata(), 'n_v':n,'coverage':n/v.domains.n_sim,
            'comparable':full,'classes':list(union.codes),
            'fractions':(np.bincount(union.encode(raster.values,mask)[mask],minlength=union.size)/n).tolist() if full else None,
            'reason':None if full else ('EMPTY_EVALUATION_DOMAIN' if not n else 'PARTIAL_EVALUATION_DOMAIN')}


def _summary(rows, v):
    result=[]
    for y in v.targets:
        available=[(r['id'],p) for r in rows for p in r['projections'] if p['year']==y and p['comparison_status']=='AVAILABLE']
        result.append({'year':y,'n_available':len(available),'alternative_ids':[a for a,p in available],
            'half_l1_fraction_range':_range([p['half_l1_fraction'] for a,p in available]),
            'classes':[{'class_code':k,'delta_area_ha_range':_range([p['delta_area_ha'][i] for a,p in available]),
                        'delta_fraction_range':_range([p['delta_fraction'][i] for a,p in available])} for i,k in enumerate(v.classes.codes)]})
    return result


def run_temporal_batch(config,v,*,lifecycle,profile=REFERENCE_PROFILE,should_stop=None,parents=()):
    """Caller owns active lifecycle and confirmed nominal base_ctmc task.

    One task per omitted original interval; safe pause/replay between fits.
    An interrupted fit can restart; confirmed alternatives are not refit.
    """
    l=lifecycle.ledger
    def boundary():
        if lifecycle.should_stop() or (should_stop is not None and should_stop()):
            raise SafeInterruption('Temporal batch boundary')
    boundary()
    C,t,origin,years=phase_ctmc_inputs(v); alternatives=temporal_alternatives(years)
    bt=TaskId(l.run,v.phase,'base_ctmc'); confirmed=l.confirmed(bt)
    if confirmed is None: raise IntegrityError('Confirmed nominal CTMC reference required')
    base=confirmed.metadata
    expected=cache_key('base_ctmc',inputs={'phase':v.metadata['phase_input_digest']},parameters=profile.to_dict(),
                       versions={'core':NUMERICAL_VERSION,'numpy':np.__version__,'scipy':scipy.__version__})
    if (l.task(bt)['cache_key']!=expected or base['phase']!=v.phase or base['phase_input_digest']!=v.metadata['phase_input_digest'] or
        base['class_codes']!=list(v.classes.codes) or base['years']!=years or base['counts']!=C.tolist() or
        base['durations']!=t.tolist() or base['origin_counts']!=origin.tolist() or base['n_cal']!=v.domains.n_cal or base['n_sim']!=v.domains.n_sim):
        raise IntegrityError('Nominal CTMC reference does not match phase/profile')
    reference_available=base['generator'] is not None and any(p['fractions'] is not None for p in base['projections'])
    if base['generator'] is not None and [p['year'] for p in base['projections']]!=list(v.targets):
        raise IntegrityError('Nominal CTMC horizon mismatch')
    observed=_observed(config,v) if alternatives and reference_available else None
    plan={'profile':PROFILE,'config':config.digest,'phase':v.phase,'phase_input_digest':v.metadata['phase_input_digest'],
          'reference_version_digest':confirmed.digest,'reference_profile':profile.to_dict(),'years':years,'origin':v.origin,
          'targets':list(v.targets),'classes':list(v.classes.codes),'counts':C.tolist(),'durations':t.tolist(),
          'origin_counts':origin.tolist(),'calibration_mask':array_identity(v.domains.calibration_mask),
          'simulation_mask':array_identity(v.domains.simulation_mask),'observed':observed,'alternatives':alternatives}
    env=environment_identity(); digest=configuration_digest(plan)
    pt=TaskId(l.run,v.phase,'temporal_batch_plan',scenario=PROFILE)
    l.register(pt,cache_key('temporal_batch_plan',inputs=plan,parameters={},versions=env),parents=tuple(dict.fromkeys((bt,)+tuple(parents))))
    lifecycle.run_task(pt,lambda *_:Outcome('PLAN',True,plan,{}))
    status='NOT_APPLICABLE' if not alternatives else ('REFERENCE_UNAVAILABLE' if not reference_available else None)
    rows=[]; tasks=[]
    if status is None:
        for i,alt in enumerate(alternatives):
            boundary(); task=TaskId(l.run,v.phase,'temporal_alternative',scenario=alt['id'])
            l.register(task,cache_key('temporal_alternative',inputs={'plan':digest,'alternative':alt},parameters={},versions=env),parents=(pt,))
            def work(*_):
                r=_alternative(v,C,t,origin,years,i,base,observed,profile)
                valid=r['fit'] is not None and r['fit']['generator'] is not None and any(p['projection'] is not None for p in r['projections'])
                # Even a successful numerical fit does not prove identifiability.
                return Outcome(r['status'],bool(valid),r,{})
            rows.append(lifecycle.run_task(task,work).metadata);tasks.append(task)
        status='COMPLETED_WITH_WARNINGS' if any(r['status']!='NUMERICAL_FIT_WITH_CAVEAT' or any(p['projection_status']!='VALID_PROJECTION' or p['quota_status']!='VALID_QUOTA' or p['comparison_status']!='AVAILABLE' for p in r['projections']) for r in rows) else 'COMPLETED'
        if observed is not None and not observed['comparable']:status='COMPLETED_WITH_WARNINGS'
        if not any(p['comparison_status']=='AVAILABLE' for r in rows for p in r['projections']):
            status='FAILED'
    boundary()
    if observed is not None and configuration_digest(_observed(config,v))!=configuration_digest(observed):
        raise IntegrityError('Holdout changed during LOIO evaluation')
    report={'analysis':'temporal','profile':PROFILE,'phase':v.phase,'origin':v.origin,'status':status,'plan_digest':digest,
            'reference_status':base['status'],'reference_generator':base['generator'],'reference_projections':base['projections'],
            'class_codes':list(v.classes.codes),'n_cal':v.domains.n_cal,'n_sim':v.domains.n_sim,
            'cell_area_ha':v.domains.grid.cell_area_m2/10000,'observed':observed,'rows':rows,'summary':_summary(rows,v),
            'reason':'At least two calibration intervals required' if status=='NOT_APPLICABLE' else ('No valid nominal reference projection' if status=='REFERENCE_UNAVAILABLE' else ('No comparable alternative projection' if status=='FAILED' else None)),
            'bootstrap_intervals':None,'note':'Nominal point CTMC sensitivity only; range across alternatives is not an uncertainty interval. No RF/FLUS or holdout-based model selection.'}
    st=TaskId(l.run,v.phase,'temporal_batch_summary',scenario=PROFILE)
    l.register(st,cache_key('temporal_batch_summary',inputs={'plan':digest,'rows':rows},parameters={},versions=env),parents=(pt,*tasks))
    return lifecycle.run_task(st,lambda *_:Outcome('COMPLETED_WITH_WARNINGS' if status in ('COMPLETED_WITH_WARNINGS','REFERENCE_UNAVAILABLE') else status,status not in ('REFERENCE_UNAVAILABLE','FAILED'),report,{})).metadata
