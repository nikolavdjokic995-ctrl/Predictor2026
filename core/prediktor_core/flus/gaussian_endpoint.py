"""Experimental Gaussian perturb-and-optimize, not a calibrated posterior sampler.
Independent destination fields on a padded rectangular lattice; holes restrict
allocation, not field covariance. Sigma is in pixels, not variogram range.
"""
from dataclasses import dataclass,asdict
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from prediktor_core.common.constants import MASTER_SEED
from prediktor_core.common.exceptions import InvariantViolationError,ResourceError
from .endpoint_lp import allocate as lp_allocate, Result, validate

PROTOCOL='m13-gaussian-endpoint-v1'
@dataclass(frozen=True)
class FieldSpec:
    sigma_row:float=2.
    sigma_col:float=2.
    amplitude:float=1.
    coupling:str='independent-horizons'
    seed:int=MASTER_SEED
    def __post_init__(self):
        for name in ('sigma_row','sigma_col','amplitude'):
            x=getattr(self,name)
            if isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,float,np.integer,np.floating)) or not math.isfinite(x) or x<0:raise InvariantViolationError('Invalid field parameter')
            object.__setattr__(self,name,float(x))
        if self.coupling not in ('independent-horizons','shared-field') or type(self.seed)!=int or not 0<=self.seed<2**64:raise InvariantViolationError('Invalid field seed/coupling')
    def to_dict(self):return asdict(self)

def _kernel(sigma):
    r=int(4*sigma+.5)
    if r==0:return 0,1.
    x=np.arange(-r,r+1,dtype=float);w=np.exp(-.5*(x/sigma)**2);w/=w.sum()
    return r,float(np.linalg.norm(w))

def gaussian_offsets(shape,codes,spec,*,phase,realization,year,experiment=0,should_stop=None,max_bytes=512*1024**2):
    """Return log-utility offsets with unit theoretical marginal SD times amplitude.
    Explicit separate namespace, class-code-addressed PCG64 streams. Padding
    avoids boundary variance artifacts. Shared-field is a sensitivity assumption,
    not a temporally simulated trajectory. Returns None only on interruption.
    """
    if not isinstance(spec,FieldSpec) or len(shape)!=2 or any(type(v)!=int or v<1 for v in shape) or not codes or len(set(codes))!=len(codes):raise InvariantViolationError('Invalid field domain')
    if phase not in ('validation','final','development','shared') or any(type(v)!=int or not 0<=v<2**64 for v in (realization,year,experiment)):raise InvariantViolationError('Invalid field identity')
    if type(max_bytes)!=int or max_bytes<=0:raise InvariantViolationError('Invalid memory budget')
    if any(isinstance(c,(bool,np.bool_)) or not isinstance(c,(int,np.integer)) or not -2**63<=int(c)<2**63 for c in codes):raise InvariantViolationError('Invalid class code')
    h,w=shape
    # Reject enormous kernels before constructing any arrays.
    if spec.amplitude==0:
        if should_stop and should_stop():return None
        if 8*len(codes)*h*w>max_bytes:raise ResourceError('Gaussian field arrays exceed configured budget')
        return np.zeros((len(codes),h,w),dtype=np.float64)
    if max(spec.sigma_row,spec.sigma_col)>max_bytes/64:raise ResourceError('Gaussian kernel exceeds memory budget')
    pr=int(4*spec.sigma_row+.5);pc=int(4*spec.sigma_col+.5)
    estimate=8*(len(codes)*h*w+3*(h+2*pr)*(w+2*pc)+6*(pr+pc+1))
    if estimate>max_bytes:raise ResourceError('Gaussian field arrays exceed configured budget')
    _,nr=_kernel(spec.sigma_row);_,nc=_kernel(spec.sigma_col)
    out=np.empty((len(codes),h,w),float)
    def words(v):return (v&0xffffffff,(v>>32)&0xffffffff)
    p=('validation','final','development','shared').index(phase)+1
    y=year if spec.coupling=='independent-horizons' else 0
    for i,c in enumerate(codes):
        if should_stop and should_stop():return None
        ss=np.random.SeedSequence(spec.seed,spawn_key=(0x4D313305,p,*words(realization),*words(y),*words(experiment),*words(int(c))))
        rng=np.random.Generator(np.random.PCG64(ss));z=rng.standard_normal((h+2*pr,w+2*pc))
        if pr or pc:z=gaussian_filter(z,(spec.sigma_row,spec.sigma_col),mode='constant',cval=0.,radius=(pr,pc))
        out[i]=z[pr:pr+h,pc:pc+w]*(spec.amplitude/(nr*nc))
    if not np.isfinite(out).all():raise InvariantViolationError('Nonfinite field')
    return None if should_stop and should_stop() else out

def allocate(initial,mask,allowed,suitability,quotas,registry,spec,*,phase,realization,year,experiment=0,should_stop=None,max_bytes=512*1024**2,**lp_options):
    a,m,H,S,q=validate(initial,mask,allowed,suitability,quotas)
    if registry.size!=len(q):raise InvariantViolationError('Registry mismatch')
    if not isinstance(spec,FieldSpec):raise InvariantViolationError('Invalid field specification')
    meta={'protocol':PROTOCOL,'field':spec.to_dict(),'phase':phase,'realization':realization,'year':year,'experiment':experiment,'interpretation':'experimental conditional perturb-and-optimize; not calibrated joint predictive law'}
    z=gaussian_offsets(m.shape,registry.codes,spec,phase=phase,realization=realization,year=year,experiment=experiment,should_stop=should_stop,max_bytes=max_bytes)
    if z is None:return Result('TECHNICAL_INTERRUPTION',None,dict(meta,status='TECHNICAL_INTERRUPTION'))
    r=lp_allocate(a,m,H,S,q,score_offset=z if spec.amplitude else None,should_stop=should_stop,**lp_options)
    return Result(r.status,r.map,dict(r.metadata,**meta))
