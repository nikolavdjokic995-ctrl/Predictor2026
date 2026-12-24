"""M1.3 experimental real-weight CTMC likelihood. No change to legacy solver.
Weighted counts are not rounded. All fits use reference likelihood/gradient and
three starts; convergence is not proof of identifiability or global optimum.
"""
import numpy as np
from scipy.optimize import minimize
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.types import immutable_array
from prediktor_core.common.exceptions import NumericalError, InvariantViolationError
from .generator import generator_from_rates
from .optimization import Objective, CTMCFitResult, StartResult, projected_gradient, _monotone_absorbing_case

PROTOCOL = 'm13-weighted-ctmc-v1'

def validate_weighted(counts, durations):
    raw=np.asarray(counts)
    if raw.dtype.kind not in "iuf": raise InvariantViolationError("Expected real numeric weighted counts")
    C=raw.astype(np.float64,copy=False); t=np.asarray(durations,dtype=np.float64)
    if C.ndim!=3 or not C.shape[0] or not C.shape[1] or C.shape[1]!=C.shape[2] or not np.isfinite(C).all() or np.any(C<0):
        raise InvariantViolationError('Expected finite nonnegative R x K x K weighted counts')
    if t.shape!=(len(C),) or not np.isfinite(t).all() or np.any(t<=0):
        raise InvariantViolationError('Invalid durations')
    totals=C.sum(axis=(1,2))
    if not np.isfinite(C.sum()) or np.any(totals<=0) or not np.allclose(totals,totals[0],rtol=1e-12,atol=0):
        raise InvariantViolationError('Expected common positive weighted domain')
    return C,t

class WeightedObjective(Objective):
    def __init__(self, counts, durations, profile=REFERENCE_PROFILE):
        C,t=validate_weighted(counts,durations)
        self.K=C.shape[1]; self.profile=profile
        ts=np.sort(t); lo,hi=ts[(len(ts)-1)//2],ts[len(ts)//2]; self.t_ref=float(lo+(hi-lo)/2)
        self.M=float(C.sum()); self.off=~np.eye(self.K,dtype=bool)
        self.groups=tuple((float(d),immutable_array(C[t==d].sum(axis=0))) for d in np.unique(t))
        self._observed=tuple((dt,immutable_array(a>0),immutable_array(a[a>0])) for dt,a in self.groups)
        self.invalid_evaluations=0

def weighted_initial(C,t):
    total=C.sum(axis=0); off=~np.eye(len(total),dtype=bool)
    E=np.einsum('ri,r->i',C.sum(axis=2),t)
    denom=(len(total)-1)*E.sum()
    if not np.isfinite(E).all() or not np.isfinite(denom) or denom<=0:
        raise NumericalError('Invalid weighted exposure')
    q=np.divide(total,E[:,None],out=np.zeros_like(total),where=E[:,None]>0)[off]
    ref=total[off].sum()/denom
    starts=(q,.5*q+.05*ref,2*q+.05*ref)
    if not all(np.isfinite(x).all() for x in starts): raise NumericalError('Invalid weighted starts')
    return starts

def fit_weighted_ctmc(counts,durations,profile=REFERENCE_PROFILE,*,solver="reference"):
    if solver == "newton_staged_v14":
        from .solver_v14 import fit_staged
        return fit_staged(counts,durations,profile,weighted=True)
    if solver not in ("reference","newton_experimental"): raise ValueError("Unknown weighted CTMC solver")
    C,t=validate_weighted(counts,durations); K=C.shape[1]; off=~np.eye(K,dtype=bool)
    warnings=['Experimental weighted likelihood; conditional parameter uncertainty only']
    if not C[:,off].any():
        return CTMCFitResult(immutable_array(np.zeros((K,K))),0.,None,(),'VALID_GENERATOR',tuple(warnings)+('Zero generator; uniqueness not established',))
    if _monotone_absorbing_case(C):
        return CTMCFitResult(None,None,None,(),'CTMC_CALIBRATION_FAILURE',tuple(warnings)+('Known nonattained likelihood supremum',))
    if np.any(C.sum(axis=(0,2))==0): warnings.append('At least one class has no observed initial exposure')
    try: initial=weighted_initial(C,t)
    except NumericalError as exc: return CTMCFitResult(None,None,None,(),'CTMC_CALIBRATION_FAILURE',tuple(warnings)+(str(exc),))
    obj=WeightedObjective(C,t,profile); starts=[]
    if solver=="newton_experimental":
        from .newton import fit_start
        from types import SimpleNamespace
        exposure=np.einsum("ri,r->i",C.sum(axis=2),t)
        warnings.append("Experimental forward/centered Newton solver")
    for i,q in enumerate(initial,1):
        obj.invalid_evaluations=0
        try:
            z=q*obj.t_ref
            if solver=='reference':
                r=minimize(obj,z,method='L-BFGS-B',jac=True,bounds=[(0,None)]*len(z),options={'maxiter':profile.ctmc_maxiter,'maxfun':profile.ctmc_maxfun,'maxls':profile.ctmc_maxls,'maxcor':profile.ctmc_maxcor,'ftol':profile.ctmc_ftol,'gtol':profile.ctmc_gtol})
            else:
                x,success,nit,nfev,message=fit_start(obj,z,exposure)
                r=SimpleNamespace(x=x,success=success,nit=nit,nfev=nfev,message=message)
            try:
                f,g=obj.evaluate(r.x); pg=float(np.max(np.abs(projected_gradient(r.x,g)))); Q=immutable_array(generator_from_rates(r.x/obj.t_ref,K)); ll=-f*obj.M
                ok=bool(r.success and pg<=profile.ctmc_projected_gradient_limit)
            except (NumericalError,ValueError,OverflowError,FloatingPointError): Q=ll=pg=None; ok=False
            starts.append(StartResult(i,immutable_array(q),Q,ll,pg,bool(r.success),'VALID' if ok else 'INVALID',int(r.nit),int(r.nfev),obj.invalid_evaluations,str(r.message)))
        except (NumericalError,ValueError,OverflowError,FloatingPointError) as exc:
            starts.append(StartResult(i,immutable_array(q),None,None,None,False,'INVALID',0,0,obj.invalid_evaluations,str(exc)))
    valid=[s for s in starts if s.status=='VALID']; warnings.append('Convergence does not establish global optimum or identifiability')
    if not valid: return CTMCFitResult(None,None,None,tuple(starts),'CTMC_CALIBRATION_FAILURE',tuple(warnings))
    best=max(valid,key=lambda s:s.log_likelihood)
    return CTMCFitResult(best.generator,best.log_likelihood,best.start,tuple(starts),'VALID_GENERATOR',tuple(warnings))
