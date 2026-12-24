from dataclasses import asdict
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.exceptions import NumericalError
from .generator import transition_counts,probability_matrix
from .optimization import fit_ctmc
from .projection import project,largest_remainder


def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x


def phase_ctmc_inputs(verified):
    m=verified.domains.calibration_mask;K=verified.classes.size
    years=[y for y,_ in verified.historical];maps=[verified.classes.encode(r.values,m) for _,r in verified.historical]
    C=transition_counts(maps,m,K);t=np.diff(years);origin=np.bincount(verified.initial_lulc[verified.domains.simulation_mask],minlength=K)
    return C,t,origin,years


def phase_ctmc_report(verified,profile=REFERENCE_PROFILE,*,fit=None):
    C,t,origin,years=phase_ctmc_inputs(verified)
    if fit is None:fit=fit_ctmc(C,t,profile)
    report={**plain(asdict(fit)),'phase':verified.phase,'phase_input_digest':verified.metadata['phase_input_digest'],'class_codes':list(verified.classes.codes),'years':years,'durations':t.tolist(),'counts':C.tolist(),'n_cal':verified.domains.n_cal,'n_sim':verified.domains.n_sim,'origin_counts':origin.tolist(),'historical_fit':[],'projections':[],'time_unit':'year'}
    report['start_differences']=[]
    if not fit.valid:return report
    # Base generator validity, projection validity and integer quota validity
    # are separate. A failure at one horizon must not discard the other years.
    base={}
    for year in verified.targets:
        row={'year':year,'horizon':float(year-verified.origin),'transition_probabilities':None,'fractions':None,'expected_endpoint_counts':None,'quotas':None}
        try:
            p=project(fit.generator,origin,year-verified.origin,profile=profile);base[year]=p
            row.update(plain(asdict(p)),status='VALID_PROJECTION',message='')
        except NumericalError as exc:
            row.update(status='CTMC_PROJECTION_FAILURE',message=str(exc))
        if year in base:
            try:row['quotas']=largest_remainder(p.fractions,verified.domains.n_sim,verified.classes).tolist()
            except NumericalError as exc:row.update(status='QUOTA_CONSTRUCTION_FAILURE',message=str(exc))
        report['projections'].append(row)
    for start in fit.starts:
        if start.status!='VALID':continue
        diffs=[]
        for year in verified.targets:
            if year not in base:
                diffs.append({'year':year,'status':'BASE_PROJECTION_UNAVAILABLE','max_abs_fraction_difference':None});continue
            try:
                a=project(start.generator,origin,year-verified.origin,profile=profile).fractions
                diffs.append({'year':year,'status':'AVAILABLE','max_abs_fraction_difference':float(np.max(np.abs(a-base[year].fractions)))})
            except NumericalError as exc:
                diffs.append({'year':year,'status':'START_PROJECTION_FAILURE','max_abs_fraction_difference':None,'message':str(exc)})
        report['start_differences'].append({'start':start.start,'max_abs_rate_difference':float(np.max(np.abs(start.generator-fit.generator))),'projection_differences':diffs})
    for dt,c in zip(t,C):
        P=probability_matrix(fit.generator,dt,correct=True,profile=profile);expected=c.sum(axis=1)[:,None]*P
        report['historical_fit'].append(dict(P=P.tolist(),expected=expected.tolist(),error=float(abs(expected-c).sum()/(2*verified.domains.n_cal))))
    return report
