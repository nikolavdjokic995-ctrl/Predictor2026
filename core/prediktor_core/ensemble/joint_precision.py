"""VER16 research-only coordinated numerical precision gate.
Quantity: IID attempted draws; maps/features/regions: frozen finite feasible pool.
The caller must freeze plans, dimensions, same spatial ID order and bounds before
sampling. This adapter is not an identity/ledger verifier or predictive coverage.
"""
from dataclasses import replace
import numpy as np
from .adaptive import PrecisionPlan, SpatialCounter, quantity_precision
from .regional_precision import regional_mean_precision
from prediktor_core.common.exceptions import IntegrityError


def joint_precision(quantity_values, quantity_plan, counters, spatial_plan,
                    *, spatial_n, population, regional=None, regional_tolerance=.03):
    """Coordinate mandatory families without substituting regional for local.

    counters: horizon -> SpatialCounter, same prefix of spatial IDs in all.
    spatial_n: attempted prefix size, including failed maps; incomplete counters
    return UNRESOLVED_DRAWS, not a filtered estimate. Regional tuple (L,U,ids,X)
    must describe same prefix, across all predeclared regional columns/horizons.
    Plans have same overall alpha; split equally across 2 or 3 families. No
    independence between families is needed for union bound. Spatial bounds
    concern only conditional finite feasible pool, not IID population precision.
    """
    if not isinstance(quantity_plan,PrecisionPlan) or not isinstance(spatial_plan,PrecisionPlan) or quantity_plan.alpha!=spatial_plan.alpha:
        raise IntegrityError('Expected common overall alpha and fixed plans')
    if type(population)!=int or type(spatial_n)!=int or spatial_n not in spatial_plan.looks or not spatial_n<=population or spatial_plan.looks[-1]>population:
        raise IntegrityError('Invalid frozen spatial look or pool')
    if not counters or any(not isinstance(c,SpatialCounter) for c in counters.values()):
        raise IntegrityError('Missing horizon counters')
    alpha=quantity_plan.alpha/(3 if regional is not None else 2)
    q=quantity_precision(quantity_values,replace(quantity_plan,alpha=alpha))
    result=dict(scope='numerical only; IID quantity draws and conditional finite spatial pool are different targets',alpha_total=quantity_plan.alpha,alpha_per_family=alpha,quantity=q,spatial_n=spatial_n,population=population)
    if any(c.n>spatial_n for c in counters.values()):raise IntegrityError('Counter beyond planned look')
    if any(c.n!=spatial_n for c in counters.values()):
        return dict(result,status='UNRESOLVED_DRAWS',passed=False,spatial=None,regional=None)
    dims=sum((c.k+1)*len(c.origin) for c in counters.values()); features=sum(2*len(c.features) for c in counters.values()); looks=len(spatial_plan.looks)
    ma=alpha/(looks*dims*(2 if features else 1));fa=alpha/(2*looks*features) if features else None
    sp={str(y):c.report(population,ma,spatial_plan,fa) for y,c in counters.items()}
    s_ok=all(r['passed'] for r in sp.values());result.update(spatial=sp,alpha_per_map=ma,alpha_per_feature=fa)
    r=None
    if regional is not None:
        L,U,ids,X=regional
        if len(L)!=population or len(ids)!=spatial_n:raise IntegrityError('Regional prefix/pool mismatch')
        r=regional_mean_precision(L,U,ids,X,alpha=alpha,looks=spatial_plan.looks,tolerance=regional_tolerance)
        # Keep the ordinary sample mean as estimator; the midpoint may have
        # smaller certified radius but need not have smaller realized error.
        if 'sample_mean_max_error' in r:
            passed=r['sample_mean_max_error']<=regional_tolerance
            r=dict(r,midpoint_passed=r['passed'],passed=passed,status='PRECISION_MET' if passed else 'BUDGET_EXHAUSTED' if spatial_n==spatial_plan.looks[-1] else 'CONTINUE')
    result['regional']=r
    passed=q['passed'] and s_ok and (r is None or r['passed'])
    unresolved=q['status'].startswith('UNRESOLVED') or (r is not None and r['status'].startswith('UNRESOLVED'))
    exhausted=q['status']=='BUDGET_EXHAUSTED' or (not s_ok and spatial_n==spatial_plan.looks[-1]) or (r is not None and r['status']=='BUDGET_EXHAUSTED')
    return dict(result,passed=passed,status='UNRESOLVED_DRAWS' if unresolved else 'PRECISION_MET' if passed else 'BUDGET_EXHAUSTED' if exhausted else 'CONTINUE')
