"""Unregularized normalized likelihood with analytic Fréchet gradient."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm_frechet
from scipy.optimize import minimize
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.types import immutable_array
from prediktor_core.common.exceptions import NumericalError
from .generator import validate_history,generator_from_rates,validate_generator,_probability_matrix_validated,initial_rates


class Objective:
    def __init__(self,counts,durations,profile=REFERENCE_PROFILE):
        C,t=validate_history(counts,durations);self.K=C.shape[1];self.profile=profile
        ts=np.sort(t);lo,hi=ts[(len(ts)-1)//2],ts[len(ts)//2]
        self.t_ref=float(lo+(hi-lo)/2)  # median without overflowing lo+hi
        self.M=int(C.sum());self.off=~np.eye(self.K,dtype=bool)
        self.groups=tuple((float(d),immutable_array(C[t==d].sum(axis=0,dtype=np.int64))) for d in np.unique(t))
        # The likelihood support and observed counts are fixed for an entire
        # optimization start. Preserve the original boolean indexing order.
        self._observed=tuple((dt,immutable_array(C>0),immutable_array(C[C>0])) for dt,C in self.groups)
        self.invalid_evaluations=0
    def evaluate(self,z):
        with np.errstate(over="ignore",invalid="ignore",divide="ignore",under="ignore"):
            Q=generator_from_rates(np.asarray(z,dtype=float)/self.t_ref,self.K)
        Q=validate_generator(Q)
        ll=0.;grad=np.zeros_like(Q)
        for dt,positive,observed in self._observed:
            P=_probability_matrix_validated(Q,dt,profile=self.profile);p=P[positive]
            if np.any(p<=0):raise NumericalError('Positive observation has nonpositive probability')
            ll+=float(np.sum(observed*np.log(p)))
            G=np.zeros_like(P)
            with np.errstate(over="ignore",invalid="ignore",divide="ignore",under="ignore"):
                G[positive]=observed/p
                if not np.isfinite(G).all():raise NumericalError('Nonfinite likelihood derivative input')
                try:H=expm_frechet((Q*dt).T,G,compute_expm=False)
                except (np.linalg.LinAlgError,ValueError,OverflowError,FloatingPointError) as exc:
                    raise NumericalError('Frechet derivative failed') from exc
                grad+=dt*(H-H.diagonal()[:,None])
        with np.errstate(over="ignore",invalid="ignore",divide="ignore",under="ignore"):
            f=-ll/self.M;g=-(grad[self.off]/self.M)/self.t_ref
        if not np.isfinite(f) or not np.isfinite(g).all():raise NumericalError('Nonfinite likelihood/gradient')
        return f,g
    def __call__(self,z):
        try:return self.evaluate(z)
        except (NumericalError,ValueError,OverflowError,FloatingPointError):
            self.invalid_evaluations+=1
            # Reject invalid trial point, do not regularize probability or invent a finite objective.
            return np.inf,np.full_like(z,np.nan,dtype=float)


def projected_gradient(z,g):
    z=np.asarray(z);g=np.asarray(g)
    return np.where((z==0)&(g>0),0,g)


@dataclass(frozen=True,eq=False)
class StartResult:
    start:int
    initial_rates:np.ndarray|None
    generator:np.ndarray|None
    log_likelihood:float|None
    projected_gradient:float|None
    optimizer_success:bool
    status:str
    iterations:int
    evaluations:int
    invalid_evaluations:int
    message:str


@dataclass(frozen=True,eq=False)
class CTMCFitResult:
    generator:np.ndarray|None
    log_likelihood:float|None
    selected_start:int|None
    starts:tuple[StartResult,...]
    status:str
    warnings:tuple[str,...]
    @property
    def valid(self):return self.generator is not None


def _monotone_absorbing_case(C):
    """Sufficient witness of nonattained supremum zero, not a general test.

    Each observed changing row goes exclusively to one distinct sink, with
    no self counts; sinks are not changing rows. Other observed rows are
    diagonal. A generator with only source-to-sink rates tending to infinity
    yields likelihood tending to zero for every positive duration. No finite
    generator can attain zero since every source retains positive self mass.
    """
    total=C.sum(axis=0);off=total.copy();np.fill_diagonal(off,0)
    sources=set(map(int,np.flatnonzero(off.any(axis=1))))
    if not sources:return False
    for i in sources:
        js=np.flatnonzero(off[i])
        if len(js)!=1 or total[i,i]!=0 or int(js[0]) in sources:return False
    return True


def fit_ctmc(counts,durations,profile=REFERENCE_PROFILE,*,solver="reference"):
    if solver == "newton_staged_v14":
        from .solver_v14 import fit_staged
        return fit_staged(counts,durations,profile,weighted=False)
    if solver not in ("reference","newton_experimental"):
        raise ValueError("Unknown CTMC solver")
    C,t=validate_history(counts,durations);K=C.shape[1];starts=[];warnings=[]
    off=~np.eye(K,dtype=bool)
    if K==1 or not C[:,off].any():return CTMCFitResult(immutable_array(np.zeros((K,K))),0.,None,(),'VALID_GENERATOR',('Zero generator is a global maximum; uniqueness not established',))
    witness=_monotone_absorbing_case(C)
    if witness:
        # Still run all starts for diagnostics; do not accept a finite optimizer
        # convergence as evidence of a finite maximum in the proven case.
        warnings.append('Known nonattained likelihood supremum (deterministic source-to-sink transitions)')
    if np.any(C.sum(axis=(0,2))==0):warnings.append('At least one class has no observed initial exposure')
    try:initial=initial_rates(C,t)
    except NumericalError as exc:
        starts=tuple(StartResult(i,None,None,None,None,False,'INVALID',0,0,0,str(exc)) for i in (1,2,3))
        return CTMCFitResult(None,None,None,starts,'CTMC_CALIBRATION_FAILURE',tuple(warnings)+(str(exc),))
    objective=Objective(C,t,profile)
    if solver=="newton_experimental":
        from .newton import fit_start
        exposure=np.einsum("ri,r->i",C.sum(axis=2),t)
        warnings.append("Experimental numerical solver: forward Newton with centered restart")
    for i,q in enumerate(initial,1):
        objective.invalid_evaluations=0
        try:
            with np.errstate(over="ignore",invalid="ignore"):
                z=q*objective.t_ref
            if not np.isfinite(z).all():raise NumericalError('Nonfinite scaled initial rates')
            if solver=="reference":
                r=minimize(objective,z,method='L-BFGS-B',jac=True,bounds=[(0,None)]*len(z),options={'maxiter':profile.ctmc_maxiter,'maxfun':profile.ctmc_maxfun,'maxls':profile.ctmc_maxls,'maxcor':profile.ctmc_maxcor,'ftol':profile.ctmc_ftol,'gtol':profile.ctmc_gtol})
            else:
                from types import SimpleNamespace
                x,success,nit,nfev,message=fit_start(objective,z,exposure)
                r=SimpleNamespace(x=x,success=success,nit=nit,nfev=nfev,message=message)
            try:
                f,g=objective.evaluate(r.x);pg=float(np.max(np.abs(projected_gradient(r.x,g))));Q=immutable_array(generator_from_rates(r.x/objective.t_ref,K));ll=-f*objective.M
                ok=bool(r.success and pg<=profile.ctmc_projected_gradient_limit)
            except (NumericalError,ValueError,OverflowError):Q=ll=pg=None;ok=False
            starts.append(StartResult(i,immutable_array(q),Q,ll,pg,bool(r.success),'VALID' if ok else 'INVALID',int(r.nit),int(r.nfev),objective.invalid_evaluations,str(r.message)))
        except (NumericalError,ValueError,OverflowError,FloatingPointError) as e:
            starts.append(StartResult(i,immutable_array(q),None,None,None,False,'INVALID',0,0,objective.invalid_evaluations,str(e)))
    candidates=[s for s in starts if s.status=='VALID']
    if not candidates or witness:return CTMCFitResult(None,None,None,tuple(starts),'CTMC_CALIBRATION_FAILURE',tuple(warnings))
    best=max(candidates,key=lambda s:s.log_likelihood)
    warnings.append('Numerical convergence does not establish global optimality or identifiability')
    return CTMCFitResult(best.generator,best.log_likelihood,best.start,tuple(starts),'VALID_GENERATOR',tuple(warnings))
