from dataclasses import dataclass,asdict
from collections import OrderedDict
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.exceptions import NumericalError,InvariantViolationError
from prediktor_core.common.types import immutable_array,I64,integer
from prediktor_core.ctmc import fit_ctmc,project
from prediktor_core.ctmc.report import plain
from .sampling import draw_weights,sample_history

@dataclass(frozen=True,eq=False)
class HorizonResult:
    horizon:float
    projection:object
    status:str
    message:str=''

@dataclass(frozen=True,eq=False)
class BootstrapResult:
    realization:int
    phase:object
    side:int
    pilot:bool
    experiment:int
    sample:object
    fit:object
    horizons:tuple
    cache_hit:bool
    def diagnostics(self, *, compact_weights=False):
        if compact_weights:
            from .weight_storage import encode_weights
            weights = encode_weights(self.sample.weights)
        else:
            weights = self.sample.weights.tolist()
        return {'realization':self.realization,'side':self.side,'pilot':self.pilot,'experiment':self.experiment,'weights':weights,'n_b':self.sample.n_b,'distinct':self.sample.distinct,'absent_transitions':(self.sample.counts==0).tolist(),'absent_classes':(~np.any(self.sample.counts,axis=(0,1)) & ~np.any(self.sample.counts,axis=(0,2))).tolist(),'fit':plain(asdict(self.fit)),'horizons':plain([asdict(h) for h in self.horizons]),'cache_hit':self.cache_hit}

class BootstrapRunner:
    def __init__(self,table,origin_counts,phase,*,profile=REFERENCE_PROFILE,cache_entries=64,aggregation_backend="numpy"):
        a=np.asarray(origin_counts);cache_entries=integer(cache_entries,'cache entries')
        if a.shape!=(table.K,) or a.dtype.kind not in 'iu' or np.any(a<0) or not 0<sum(map(int,a))<=I64.max or cache_entries<0:raise InvariantViolationError('Invalid bootstrap origin/cache')
        if aggregation_backend not in ("numpy","numba"):raise InvariantViolationError("Unknown bootstrap aggregation backend")
        self.aggregation_backend=aggregation_backend
        self.table=table;self.origin_counts=immutable_array(a.astype(np.int64));self.phase=phase;self.profile=profile;self.cache_entries=cache_entries;self.cache=OrderedDict()
    def sample(self,b,*,pilot=False,experiment=0):
        return sample_history(self.table,draw_weights(self.table,self.phase,b,pilot=pilot,experiment=experiment),aggregation_backend=self.aggregation_backend)
    def realization(self,b,horizons,*,pilot=False,experiment=0):
        sample=self.sample(b,pilot=pilot,experiment=experiment);key=sample.counts.tobytes();hit=key in self.cache
        if hit:fit=self.cache[key];self.cache.move_to_end(key)
        else:
            fit=fit_ctmc(sample.counts,self.table.durations,self.profile)
            if self.cache_entries>0:
                self.cache[key]=fit
                while len(self.cache)>self.cache_entries:self.cache.popitem(last=False)
        return self.from_fit(b,horizons,sample,fit,hit,pilot=pilot,experiment=experiment)

    def from_fit(self,b,horizons,sample,fit,hit,*,pilot=False,experiment=0):
        """Project an already confirmed fit; statistical membership stays per ID."""
        hs=[]
        for t in horizons:
            if not fit.valid:hs.append(HorizonResult(float(t),None,'CTMC_CALIBRATION_FAILURE'));continue
            try:hs.append(HorizonResult(float(t),project(fit.generator,self.origin_counts,t,profile=self.profile),'VALID_PROJECTION'))
            except NumericalError as exc:hs.append(HorizonResult(float(t),None,'CTMC_PROJECTION_FAILURE',str(exc)))
        return BootstrapResult(b,self.phase,self.table.side,pilot,experiment,sample,fit,tuple(hs),hit)
