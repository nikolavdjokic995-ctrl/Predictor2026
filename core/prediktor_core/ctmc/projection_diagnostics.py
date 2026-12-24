"""M1.3 diagnostic evidence for a fitted candidate, not an acceptance rule.

No rate/quantity change. Bounds concern expected class fractions when only
unreachable rows vary with the reachable subgenerator fixed.
"""
from dataclasses import asdict
import numpy as np
from .reachability_diagnostic import diagnose_reachability
from prediktor_core.common.exceptions import IntegrityError

PROTOCOL = 'm13-reachability-report-v1'


def projection_support_report(counts, fit, origin, codes):
    codes = list(map(int, codes))
    a = np.asarray(origin)
    if a.shape != (len(codes),) or a.dtype.kind not in 'iu' or np.any(a < 0) or not np.any(a > 0) or len(set(codes)) != len(codes):
        raise IntegrityError('Invalid projection diagnostic class axis')
    N = sum(map(int, a))
    if not fit.valid:
        return {'protocol': PROTOCOL, 'status': 'NO_VALID_GENERATOR', 'projection_cells': N, 'max_abs_expected_fraction_difference': None}
    try:
        d = diagnose_reachability(counts, fit.generator, a)
    except ValueError as exc:
        # Do not silently convert a failed diagnostic into NO_WITNESS.
        return {'protocol': PROTOCOL, 'status': 'DIAGNOSTIC_UNAVAILABLE', 'message': str(exc), 'projection_cells': N, 'max_abs_expected_fraction_difference': None}
    status = ('FLAT_ROWS_WITH_PROJECTION_MASS' if d.projection_mass_unreachable else
              'FLAT_ROWS_WITHOUT_PROJECTION_MASS' if d.unreachable else 'NO_WITNESS')
    out = asdict(d)
    for key in ('observed_origins','reachable','unreachable','unobserved_origins_but_reachable'):
        out[key] = [codes[i] for i in out[key]]
    return dict(out, protocol=PROTOCOL, status=status, projection_cells=N,
                max_abs_expected_fraction_difference=d.projection_mass_unreachable/N,
                scope='candidate-specific exact flat-row witness; only varying unreachable rows with reachable subgenerator fixed; expected global class fractions, not quotas/maps/CN; NO_WITNESS is not proof of identifiability')


def summarize_projection_support(records, ids, *, eligible=(), selected=()):
    """Every attempted ID is retained; report omissions explicitly.

    No conditioning on feasible or selected IDs in the main denominator.
    Separate counts for feasible and selected IDs are descriptive only.
    """
    ids = tuple(ids)
    if len(set(ids)) != len(ids) or not set(records) <= set(ids) or not set(selected) <= set(eligible) <= set(ids):
        raise IntegrityError('Invalid diagnostic ID axis')
    groups = {s: [] for s in ('FLAT_ROWS_WITH_PROJECTION_MASS','FLAT_ROWS_WITHOUT_PROJECTION_MASS','NO_WITNESS','NO_VALID_GENERATOR','NOT_RECORDED','DIAGNOSTIC_UNAVAILABLE')}
    bounds = []
    for b in ids:
        row = records.get(b, {}).get('projection_support')
        if row is None:
            status = 'NOT_RECORDED' if b not in records else 'DIAGNOSTIC_UNAVAILABLE'
        else:
            status = row['status']
            if status not in groups or row.get('protocol') != PROTOCOL:
                raise IntegrityError('Unknown projection support diagnostic')
            x = row.get('max_abs_expected_fraction_difference')
            if x is not None:
                if not np.isfinite(x) or not 0 <= x <= 1: raise IntegrityError('Invalid support bound')
                bounds.append(float(x))
        groups[status].append(b)
    affected = set(groups['FLAT_ROWS_WITH_PROJECTION_MASS'])
    return {'protocol':PROTOCOL,'attempted':len(ids),'confirmed':len(records),
            'status_counts':{s:len(v) for s,v in groups.items()},'ids_by_status':groups,
            'eligible_affected_ids':sorted(affected.intersection(eligible)),
            'selected_affected_ids':sorted(affected.intersection(selected)),
            'max_observed_bound':max(bounds) if bounds else None,
            'scope':'descriptive counts, not probabilities or a certificate; no exclusion or imputation; no witness does not imply identifiability'}
