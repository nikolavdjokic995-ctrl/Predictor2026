"""Read-only regional precision scope; positive integer IDs, 0/NoData unassigned.
One nonoverlapping label raster. Scores are destination-class constants, not CN.
"""
from dataclasses import dataclass
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.inputs.raster_io import read_raster
from prediktor_core.ensemble.adaptive import _prob
from prediktor_core.ensemble.regional_diagnostics import regional_class_bounds,regional_score_bounds
from prediktor_core.flus.contracts import require_map
from .durable import array_identity
from prediktor_core.ctmc.report import plain

@dataclass(frozen=True)
class RegionalPlan:
    raster:str
    tolerance:float
    scores:tuple=()
    def __post_init__(self):
        if type(self.raster)!=str or not self.raster.strip():raise IntegrityError('Explicit regional raster required')
        _prob(self.tolerance,'regional tolerance')
        if type(self.scores)!=tuple or any(type(p)!=tuple or len(p)!=2 or type(p[0])!=int or isinstance(p[1],bool) or not isinstance(p[1],(int,float)) or not 0<=p[1]<=1 for p in self.scores) or len({p[0] for p in self.scores})!=len(self.scores):raise IntegrityError('Invalid regional class scores')

class RegionalScope:
    def __init__(self,plan,config,v):
        r=read_raster(config.resolve_path(plan.raster),reference=v.domains.grid,categorical=True)
        self.mask=v.domains.simulation_mask;self.k=v.classes.size;self.codes=tuple(map(int,v.classes.codes));self.plan=plan
        if np.any(r.values[r.valid]<0):raise IntegrityError('Region IDs must be positive or zero (unassigned)')
        labels=np.where(r.valid,r.values,0).astype(np.int64); labels[~self.mask]=0
        ids=np.unique(labels[labels>0]);self.ids=tuple(map(int,ids))
        if not self.ids:raise IntegrityError('No regional cells inside simulation domain')
        self.selected=labels[self.mask]>0
        self.index=np.searchsorted(ids,labels[self.mask][self.selected]);self.index.flags.writeable=False
        self.counts=np.bincount(self.index*self.k+v.initial_lulc[self.mask][self.selected],minlength=len(ids)*self.k).reshape(len(ids),self.k)
        self.sizes=self.counts.sum(1);self.scores=None
        if plan.scores:
            w=dict(plan.scores)
            if set(w)!=set(self.codes):raise IntegrityError('Class scores must match phase class registry exactly')
            self.scores=np.array([w[c] for c in self.codes],float)
        self.metadata=plain({'raster':r.metadata(),'effective_labels':array_identity(labels),'region_ids':self.ids,'region_cells':self.sizes,'origin_counts':self.counts,'unassigned_simulation_cells':int(self.mask.sum()-self.sizes.sum()),'score_kind':None if self.scores is None else 'fixed_destination_class_score_not_CN','scores':plan.scores,'tolerance':plan.tolerance})
    def columns(self,years):
        cols=[]
        for y in years:
            cols.extend({'year':y,'region':r,'kind':'class_fraction','destination':c} for r in self.ids for c in self.codes)
            if self.scores is not None:cols.extend({'year':y,'region':r,'kind':'fixed_class_score'} for r in self.ids)
        return cols
    def bounds(self,q):
        lo,hi,_=regional_class_bounds(q,self.counts)
        a=(lo/self.sizes[:,None]).ravel();b=(hi/self.sizes[:,None]).ravel()
        if self.scores is not None:
            l,u,_=regional_score_bounds(q,self.counts,self.scores);a=np.r_[a,l];b=np.r_[b,u]
        # Conservative float rounding, bounds used only for diagnostics.
        return np.maximum(0,a-1e-12),np.minimum(1,b+1e-12)
    def values(self,m):
        m=require_map(m,self.mask,self.k,preserve_storage=True)
        counts=np.bincount(self.index*self.k+m[self.mask][self.selected],minlength=len(self.ids)*self.k).reshape(len(self.ids),self.k)
        f=counts/self.sizes[:,None];return f.ravel() if self.scores is None else np.r_[f.ravel(),f@self.scores]
