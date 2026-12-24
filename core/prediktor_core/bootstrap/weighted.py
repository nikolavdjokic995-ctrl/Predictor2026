"""Experimental exponential block weights, separate deterministic namespace.
Same weight per location through all historical intervals. No NPI or default
change. Fit failures are retained by ID, not replaced by new random draws.
"""
from dataclasses import dataclass
import hashlib, struct
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE, MASTER_SEED
from prediktor_core.common.types import immutable_array, integer
from prediktor_core.common.exceptions import InvariantViolationError, NumericalError
from prediktor_core.rng.streams import Phase
from prediktor_core.ctmc.weighted import fit_weighted_ctmc, validate_weighted
from prediktor_core.ctmc import project
from .refit import HorizonResult

PROTOCOL='m13-exp-block-v1'
NBB_PROTOCOL='m13-nbb-block-v1'
@dataclass(frozen=True,eq=False)
class WeightedSample:
    weights: np.ndarray
    counts: np.ndarray
    weighted_cells: float
    distinct: int

@dataclass(frozen=True,eq=False)
class WeightedResult:
    realization: int
    phase: Phase
    experiment: int
    table_digest: str
    sample: WeightedSample
    fit: object
    horizons: tuple
    solver: str
    protocol: str=PROTOCOL

def draw_weights(table,phase,b,*,experiment=0):
    b=integer(b,'realization'); experiment=integer(experiment,'experiment')
    if not isinstance(phase,Phase) or not 1<=b<2**64 or not 0<=experiment<2**64 or table.M<2:
        raise InvariantViolationError('Invalid weighted bootstrap stream')
    payload=f'{PROTOCOL}|{int(phase)}|{b}|{experiment}|{table.digest}'.encode()
    key=struct.unpack('<8I',hashlib.sha256(payload).digest())
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(MASTER_SEED,spawn_key=key)))
    w=rng.exponential(size=table.M)
    if np.any(w<=0): raise NumericalError('Nonpositive exponential draw; retain failed ID')
    return immutable_array(w/w.mean())

def sample_history(table,weights):
    raw=np.asarray(weights)
    if raw.dtype.kind not in "iuf": raise InvariantViolationError("Expected real numeric weights")
    w=raw.astype(np.float64,copy=False)
    if w.shape!=(table.M,) or not np.isfinite(w).all() or np.any(w<=0) or not np.isclose(w.sum(),table.M,rtol=1e-12,atol=0):
        raise InvariantViolationError('Expected normalized strictly positive weights')
    # Bound temporary float conversion; avoid a second full float block table.
    C=np.zeros(table.counts.shape[1:],dtype=np.float64)
    support=np.zeros(C.shape,dtype=bool)
    for lo in range(0,table.M,256):
        hi=min(lo+256,table.M); block=table.counts[lo:hi]
        C+=np.einsum('g,grij->rij',w[lo:hi],block,dtype=np.float64)
        support |= np.any(block>0,axis=0)
    N=float(w@table.cell_counts)
    validate_weighted(C,table.durations)
    if not np.allclose(C.sum((1,2)),N,rtol=1e-12,atol=0): raise NumericalError('Weighted conservation failed')
    # Positive weights cannot create or remove empirical support.
    if not np.array_equal(C>0,support): raise NumericalError('Weighted support changed')
    return WeightedSample(immutable_array(w.copy()),immutable_array(C),N,table.M)

class WeightedRunner:
    def __init__(self,table,origin_counts,phase,*,profile=REFERENCE_PROFILE,solver="reference",bootstrap_method="weighted"):
        a=np.asarray(origin_counts)
        if a.shape!=(table.K,) or a.dtype.kind not in 'iu' or np.any(a<0) or not 0<sum(map(int,a))<=np.iinfo(np.int64).max or not isinstance(phase,Phase):
            raise InvariantViolationError('Invalid origins/phase')
        if bootstrap_method not in ("weighted","nbb"): raise ValueError("Unknown bootstrap method")
        self.bootstrap_method=bootstrap_method; self.protocol=PROTOCOL if bootstrap_method=="weighted" else NBB_PROTOCOL
        self.table=table; self.origin_counts=immutable_array(a.astype(np.int64)); self.phase=phase; self.profile=profile; self.solver=solver
        if solver not in ("reference","newton_experimental","newton_staged_v14"): raise ValueError("Unknown weighted CTMC solver")
    def weights(self,b,*,experiment=0):
        if self.bootstrap_method=='nbb':
            from .sampling import draw_weights as nbb_weights
            return nbb_weights(self.table,self.phase,b,experiment=experiment)
        return draw_weights(self.table,self.phase,b,experiment=experiment)
    def realization(self,b,horizons,*,experiment=0):
        w=self.weights(b,experiment=experiment)
        if self.bootstrap_method=='nbb':
            from .sampling import sample_history as nbb_sample
            from prediktor_core.ctmc import fit_ctmc
            s=nbb_sample(self.table,w)
            fit=fit_ctmc(s.counts,self.table.durations,self.profile,solver=self.solver)
        else:
            s=sample_history(self.table,w)
            fit=fit_weighted_ctmc(s.counts,self.table.durations,self.profile,solver=self.solver)
        hs=[]
        for t in horizons:
            if not fit.valid: hs.append(HorizonResult(float(t),None,'CTMC_CALIBRATION_FAILURE')); continue
            try: hs.append(HorizonResult(float(t),project(fit.generator,self.origin_counts,t,profile=self.profile),'VALID_PROJECTION'))
            except NumericalError as exc: hs.append(HorizonResult(float(t),None,'CTMC_PROJECTION_FAILURE',str(exc)))
        return WeightedResult(b,self.phase,experiment,self.table.digest,s,fit,tuple(hs),self.solver,self.protocol)
