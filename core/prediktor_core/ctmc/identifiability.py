"""Research-only constrained local likelihood diagnostics (not confidence sets).
The full profile is a supremum over nuisance rates. This routine produces
feasible local candidates, hence lower bounds on that supremum, not a proof
of global optimality, identifiability, or coverage under spatial dependence.
"""
import numpy as np
from .generator import validate_generator,generator_from_rates,validate_history,probability_matrix
from .optimization import Objective,projected_gradient
from .newton import fit_start

class _FixedRateObjective:
    def __init__(self,obj,index,fixed):
        self.obj=obj;self.off=obj.off;self.profile=obj.profile;self.index=index;self.fixed=fixed
    def expand(self,z):
        a=np.asarray(z,dtype=float).copy();a[self.index]=self.fixed;return a
    def evaluate(self,z):
        f,g=self.obj.evaluate(self.expand(z));g=g.copy();g[self.index]=0.;return f,g
    def __call__(self,z):
        f,g=self.obj(self.expand(z));g=g.copy();g[self.index]=0.;return f,g

def local_rate_profile(counts,durations,baseline,source,target,rates,horizons,origin):
    """Keep q[source,target] fixed, refine all other off-diagonals from baseline.
    Input integer counts only. Includes feasible unoptimized slice even when
    local refinement fails, explicitly labelled. No model defaults changed.
    """
    C,t=validate_history(counts,durations);Q=validate_generator(baseline);K=len(Q)
    if C.shape[1]!=K or not (0<=source<K and 0<=target<K and source!=target):raise ValueError('Invalid class/rate')
    grid=np.asarray(rates,dtype=float);h=np.asarray(horizons,dtype=float);a=np.asarray(origin,dtype=float)
    if grid.ndim!=1 or not len(grid) or not np.isfinite(grid).all() or (grid<0).any() or h.ndim!=1 or not len(h) or not np.isfinite(h).all() or (h<0).any() or a.shape!=(K,) or not np.isfinite(a).all() or (a<0).any() or a.sum()<=0:raise ValueError('Invalid grid/horizons/origin')
    obj=Objective(C,t);z=Q[obj.off]*obj.t_ref;index=int(np.flatnonzero(np.flatnonzero(obj.off.ravel())==source*K+target)[0]);f0,_=obj.evaluate(z);exposure=np.einsum('ri,r->i',C.sum(axis=2),t);rows=[]
    def record(q,f):
        ps=[probability_matrix(q,v) for v in h];return {'ll':-float(f)*obj.M,'loss_relative_baseline':float((f-f0)*obj.M),'source_self':[float(p[source,source]) for p in ps],'source_target':[float(p[source,target]) for p in ps],'fractions':[(a@p/a.sum()).tolist() for p in ps],'change':[float(1-a@p.diagonal()/a.sum()) for p in ps],'generator':q.tolist()}
    for rate in grid:
        wrapper=_FixedRateObjective(obj,index,float(rate)*obj.t_ref);start=z.copy();start[index]=0.;f,g=wrapper(start);row={'rate':float(rate),'slice':None,'candidate':None,'status':'INVALID_SLICE'}
        if np.isfinite(f):
            row['slice']=record(generator_from_rates(wrapper.expand(start)/obj.t_ref,K),f);row['status']='SLICE_ONLY'
            x,ok,nit,nev,msg=fit_start(wrapper,start,exposure);row.update(iterations=nit,evaluations=nev,message=msg)
            ff,gg=wrapper(x);pg=float(np.max(np.abs(projected_gradient(x,gg)))) if len(x) else 0.
            row['projected_gradient']=pg if np.isfinite(pg) else None
            if ok and np.isfinite(ff) and ff<=f+1e-12:
                row['candidate']=record(generator_from_rates(wrapper.expand(x)/obj.t_ref,K),ff);row['status']='LOCAL_STATIONARY'
        rows.append(row)
    return {'source':int(source),'target':int(target),'baseline_rate':float(Q[source,target]),'baseline':record(Q,f0),'horizons':h.tolist(),'rows':rows,'scope':'local constrained candidates; no likelihood confidence threshold or global guarantee'}
