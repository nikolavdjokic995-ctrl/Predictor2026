"""Two- or three-family numerical gate on actual terminal ledger decisions.
No new tolerance defaults; regional means are optional and finite-pool only.
"""
from prediktor_core.common.exceptions import IntegrityError


def coordinated_report(quantity, spatial, plan, columns):
    if not plan.coordinated_precision:
        raise IntegrityError('Coordinated precision not enabled')
    q = quantity['precision']['status']; s = spatial['status']
    if q not in ('PRECISION_MET','CONTINUE','BUDGET_EXHAUSTED','UNRESOLVED_DRAWS') or s not in ('PRECISION_MET','BUDGET_EXHAUSTED','NO_ELIGIBLE'):
        raise IntegrityError('Unexpected terminal precision status')
    # Quantity may be numerically precise but not have enough common-feasible
    # members for the requested spatial cap. Preserve the durable decision.
    if q == 'UNRESOLVED_DRAWS' or s == 'NO_ELIGIBLE': status = 'UNRESOLVED_DRAWS'
    elif quantity['decision'] == 'PRECISION_MET' and q == s == 'PRECISION_MET': status = 'PRECISION_MET'
    else: status = 'BUDGET_EXHAUSTED'
    regional=getattr(plan,'regional',None)
    rs=spatial.get('regional',{}).get('status','NO_ELIGIBLE' if s=='NO_ELIGIBLE' else 'NOT_INCLUDED')
    if regional is not None:
        if rs not in ('PRECISION_MET','BUDGET_EXHAUSTED','UNRESOLVED_DRAWS','UNRESOLVED_INTERVAL','NO_ELIGIBLE'):raise IntegrityError('Missing or invalid terminal regional decision')
        if rs.startswith('UNRESOLVED'):status='UNRESOLVED_DRAWS'
        if status=='PRECISION_MET' and rs!='PRECISION_MET':raise IntegrityError('Regional precision not met')
    qp,sp=plan.precision_plans()
    return {'status':status,'passed':status=='PRECISION_MET',
            'alpha_total':plan.quantity_precision.alpha,'alpha_quantity':qp.alpha,'alpha_spatial':sp.alpha,
            'quantity_columns':columns,'quantity_precision_method':plan.quantity_precision_method,'quantity_status':q,'quantity_decision':quantity['decision'],
            'spatial_status':s,'spatial_n':spatial['n'],'spatial_population':spatial['pool'],
            'regional_status':rs if regional is not None else 'NOT_INCLUDED',
            'alpha_regional':sp.alpha if regional is not None else None,
            'regional_columns':spatial.get('regional_columns'),
            'scope':'simultaneous numerical criteria for IID attempted quantity draws and conditional finite feasible spatial pool; not predictive or parameter confidence coverage; regional finite-pool means only when enabled; no rare-row conditional probability precision claim'}
