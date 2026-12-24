"""Opt-in M1.3 integration candidate; not a statistical acceptance certificate.
Same unregularized likelihood, no resampling or rate bounds. Legacy solvers unchanged.
"""
from dataclasses import replace
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.types import immutable_array
from prediktor_core.common.exceptions import NumericalError
from .generator import validate_history, initial_rates, generator_from_rates, probability_matrix
from .optimization import Objective, CTMCFitResult, StartResult, projected_gradient, _monotone_absorbing_case
from .weighted import validate_weighted, WeightedObjective, weighted_initial
from .two_state_diagnostic import diagnose_two_state
from .limit_diagnostic import diagnose_idempotent_limit
from .newton import fit_start

SOLVER = 'newton_staged_v14'
LOOSE = 1e-6
STRICT = 1e-8
# Allow only a tiny *normalized* objective difference due to floating point.
LL_TOL = 1e-12


def fit_staged(counts, durations, profile=REFERENCE_PROFILE, *, weighted=False):
    C,t = (validate_weighted if weighted else validate_history)(counts,durations)
    K=C.shape[1]; off=~np.eye(K,dtype=bool)
    warnings=['Opt-in staged Newton v14: numerical acceptance only; existence and global optimality not generally established; identifiability not certified']
    if weighted: warnings.append('Experimental weighted likelihood; conditional parameter uncertainty only')
    if np.any(C.sum(axis=(0,2))==0): warnings.append('At least one class has no observed initial exposure')
    records=[]
    def failure(msg):
        return CTMCFitResult(None,None,None,tuple(records),'CTMC_CALIBRATION_FAILURE',tuple(warnings+[msg]))
    def result(Q,ll,index=None):
        return CTMCFitResult(immutable_array(Q),float(ll),index,tuple(records),'VALID_GENERATOR',tuple(warnings))
    if not C[:,off].any():
        warnings.append('Zero generator is a global maximum; uniqueness not established')
        return result(np.zeros((K,K)),0.)
    diag=diagnose_two_state(C,t,weighted=weighted)
    if diag.status in ('NONATTAINED_SUPREMUM','NEAR_SATURATION_WEIGHTED','FINITE_MLE_NUMERIC_RANGE'):
        return failure('Two-state diagnostic: '+diag.status)
    if diag.status=='FINITE_MLE':
        Q=np.array(diag.generator); ll=0.
        try:
            for c,dt in zip(C,t):
                P=probability_matrix(Q,dt,profile=profile); m=c>0
                if np.any(P[m]<=0): raise NumericalError('Nonpositive observed probability')
                ll+=float(np.sum(c[m]*np.log(P[m])))
            if not np.isfinite(ll) or abs(ll-diag.log_likelihood_supremum)/float(C.sum())>LL_TOL:
                raise NumericalError('Analytic likelihood reconstruction mismatch')
        except (NumericalError,ValueError,OverflowError,FloatingPointError) as e:
            return failure('Analytic solution not numerically representable: '+str(e))
        warnings.append('Analytic two-state finite maximum for represented counts; not a statistical certificate')
        return result(Q,ll)
    if _monotone_absorbing_case(C): return failure('Known nonattained likelihood supremum: source to sink')
    witness=diagnose_idempotent_limit(C,t,weighted=weighted)
    if witness.status=='NONATTAINED_SUPREMUM': return failure('Known nonattained likelihood supremum: idempotent limit')
    warnings.append('Nonattainment diagnostics: '+diag.status+' / '+witness.status+'; not a proof of existence')
    try:
        initials=(weighted_initial if weighted else initial_rates)(C,t)
        exposure=np.einsum('ri,r->i',C.sum(axis=2),t)
        if not np.isfinite(exposure).all(): raise NumericalError('Nonfinite exposure')
        cls=WeightedObjective if weighted else Objective
        loose=cls(C,t,replace(profile,ctmc_projected_gradient_limit=LOOSE))
        strict=cls(C,t,replace(profile,ctmc_projected_gradient_limit=STRICT))
    except (NumericalError,ValueError,OverflowError,FloatingPointError) as e: return failure(str(e))
    def attempt(obj,q,stage):
        obj.invalid_evaluations=0; idx=len(records)+1; Q=ll=pg=None; ok=False; nit=ev=0
        try:
            z,success,nit,ev,msg=fit_start(obj,q*obj.t_ref,exposure)
            f,g=obj.evaluate(z); pg=float(np.max(np.abs(projected_gradient(z,g))))
            Q=immutable_array(generator_from_rates(z/obj.t_ref,K)); ll=-f*obj.M
            if not np.isfinite(ll) or not np.isfinite(pg):
                raise NumericalError("Nonfinite fitted likelihood/gradient")
            ok=bool(success and pg<=obj.profile.ctmc_projected_gradient_limit)
            status=('PRELIMINARY' if stage=='loose' else 'VALID') if ok else 'INVALID'
        except (NumericalError,ValueError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as e:
            success=False; msg=str(e); status='INVALID'
            if ll is not None and not np.isfinite(ll): ll=None
            if pg is not None and not np.isfinite(pg): pg=None
        rec=StartResult(idx,immutable_array(q),Q,ll,pg,bool(success),status,int(nit),int(ev),obj.invalid_evaluations,stage+': '+str(msg))
        records.append(rec); return rec
    prelim=[attempt(loose,q,'loose') for q in initials]
    candidates=[s for s in prelim if s.status=='PRELIMINARY']
    best=max(candidates,key=lambda s:s.log_likelihood) if candidates else None
    def acceptable(s):
        return s.status=='VALID' and (best is None or (best.log_likelihood-s.log_likelihood)/strict.M<=LL_TOL)
    if best is not None:
        warm=attempt(strict,best.generator[off],'warm')
        if acceptable(warm):
            warnings.append('Strict warm fit accepted; other preliminary starts retained; no independent strict-start agreement claimed')
            return result(warm.generator,warm.log_likelihood,warm.start)
    warnings.append('Strict cold fallback invoked')
    cold=[attempt(strict,q,'strict_cold') for q in initials]
    eligible=[s for s in cold if acceptable(s)]
    if not eligible: return failure('No strict candidate preserving best preliminary likelihood')
    chosen=max(eligible,key=lambda s:s.log_likelihood)
    return result(chosen.generator,chosen.log_likelihood,chosen.start)
