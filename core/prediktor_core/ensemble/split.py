"""Experimental fixed-budget split ensemble. Same draw across horizons.
Feasibility on the full allowed graph; no rejection/replacement of temporal draws.
"""
from collections import Counter
import numpy as np
from scipy.sparse import coo_matrix
from prediktor_core.common.exceptions import IntegrityError, NumericalError
from prediktor_core.flus.contracts import require_mask, require_map, require_suitability
from prediktor_core.flus.endpoint_lp import support_mask
from prediktor_core.flus.flow import _solve
from prediktor_core.flus.endpoint import fixed_round
from prediktor_core.ctmc.projection import largest_remainder
from prediktor_core.ensemble.selection import cdf_distance

PROTOCOL = 'm13-split-v1'

class GroupFlow:
    """Precompute support groups once; only destination capacities change."""
    def __init__(self, support):
        k,n = support.shape
        self.k,self.n=k,n
        keys,counts=np.unique(np.packbits(support.T,axis=1),axis=0,return_counts=True)
        g=len(counts); self.sink=g+k+1
        i,j=np.nonzero(np.unpackbits(keys,axis=1,count=k))
        self.rows=np.r_[np.zeros(g,int),i+1,np.arange(g+1,g+1+k)]
        self.cols=np.r_[np.arange(1,g+1),j+g+1,np.full(k,self.sink)]
        self.cap=np.r_[counts,counts[i]].astype(np.int64)
    def value(self,demand):
        if not self.n:return 0
        cap=coo_matrix((np.r_[self.cap,demand],(self.rows,self.cols)),shape=(self.sink+1,)*2)
        return _solve(cap,0,self.sink)[0]

class HorizonDomain:
    def __init__(self, initial, mask, allowed, suitability, registry):
        self.registry=registry; k=registry.size
        self.mask=require_mask(mask).copy(); self.initial=require_map(initial,self.mask,k).copy()
        self.suitability=require_suitability(suitability,self.mask,k).copy(); self.allowed=np.asarray(allowed).copy()
        if self.allowed.dtype!=bool or self.allowed.shape!=self.suitability.shape:raise IntegrityError('Invalid support')
        self.rows=np.bincount(self.initial[self.mask],minlength=k); self.n=int(self.mask.sum())
        rf=support_mask(self.initial,self.mask,self.allowed,self.suitability)
        self.graphs=tuple(tuple(GroupFlow(s[:,self.mask & (self.initial==i)]) if self.rows[i] else None for i in range(k)) for s in (self.allowed,rf))
        for a in (self.mask,self.initial,self.suitability,self.allowed,self.rows):a.flags.writeable=False
    def assess(self,p,stop=lambda:False):
        M=np.asarray(p.expected_endpoint_counts); k=len(self.rows)
        if M.shape!=(k,k) or not np.isfinite(M).all() or np.any(M<0) or not np.allclose(M.sum(1),self.rows,atol=1e-6,rtol=0) or not np.allclose(M.sum(0)/self.n,p.fractions,atol=1e-12,rtol=0):raise IntegrityError('Projection/domain mismatch')
        out={'expected':M.tolist(),'status':'QUOTA_CONSTRUCTION_FAILURE','quotas':None}
        cols=largest_remainder(p.fractions,self.n,self.registry)
        q=fixed_round(M,self.rows,cols)
        if q is None:return out
        flows=[]
        for graphs in self.graphs:
            v=[]
            for i,g in enumerate(graphs):
                if stop():
                    from prediktor_core.execution.lifecycle import SafeInterruption
                    raise SafeInterruption('Split feasibility interrupted')
                v.append(g.value(q[i]) if g is not None else 0)
            flows.append(v)
        h,r=map(np.asarray,flows)
        if np.any(r>h) or np.any(h>self.rows):raise IntegrityError('Split flow invariant')
        status='HARD_CONSTRAINT_INFEASIBILITY' if h.sum()<self.n else 'RF_SUPPORT_INFEASIBILITY' if r.sum()<self.n else 'FEASIBLE'
        return dict(out,status=status,quotas=q.tolist(),hard_flow=h.tolist(),rf_flow=r.tolist())

def summarize(records,ids,years):
    """Empirical percentiles of expected and rounded quantities, not predictive PI."""
    ids=tuple(ids); years=tuple(years)
    if len(set(ids))!=len(ids) or not set(records)<=set(ids):raise IntegrityError('Invalid member axis')
    def dist(a):
        if not len(a):return None
        a=np.asarray(a,float)
        return {'mean':a.mean(0).tolist(),'q025':np.quantile(a,.025,axis=0,method='inverted_cdf').tolist(),'q975':np.quantile(a,.975,axis=0,method='inverted_cdf').tolist()}
    report={}; common=set(ids)
    for y in years:
        rows={b:records[b]['horizons'][str(y)] for b in records}
        valid=[b for b in ids if b in rows and rows[b].get('expected') is not None]
        feasible=[b for b in ids if b in rows and rows[b]['status']=='FEASIBLE']
        common &= set(feasible)
        a=[np.asarray(rows[b]['expected']).sum(0) for b in valid]; f=[np.asarray(rows[b]['expected']).sum(0) for b in feasible]; q=[np.asarray(rows[b]['quotas']).sum(0) for b in feasible]
        complete=len(records)==len(ids)
        # Projection failures are known missing values; rounding failures leave feasibility unresolved.
        unknown=sum(rows[b]['status']=='QUOTA_CONSTRUCTION_FAILURE' for b in rows)
        report[str(y)]={'status_counts':dict(Counter(r['status'] for r in rows.values())), 'planned':len(ids),'confirmed':len(rows),'valid_projection_ids':valid,'feasible_ids':feasible,'unresolved_feasibility':unknown,'feasibility_complete_for_valid_projections':complete and unknown==0,'expected_unconstrained':dist(a),'expected_given_feasible':dist(f),'integer_given_feasible':dist(q),'expected_cdf_shift':None if not a or not f else [cdf_distance(np.array(a)[:,j],np.array(f)[:,j]) for j in range(len(a[0]))]}
    for y in years:
        rows=[records[b]['horizons'][str(y)] for b in sorted(common)]
        report[str(y)]['expected_given_common_feasible']=dist([np.asarray(r['expected']).sum(0) for r in rows])
        report[str(y)]['integer_given_common_feasible']=dist([np.asarray(r['quotas']).sum(0) for r in rows])
    return {'protocol':PROTOCOL,'complete':len(records)==len(ids),'years':report,'common_feasible_ids':sorted(common),'interval_kind':'empirical quantiles, conditional on indicated IDs; not prediction intervals'}
