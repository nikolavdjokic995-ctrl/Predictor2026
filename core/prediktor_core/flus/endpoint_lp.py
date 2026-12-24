"""M1.3 I1 research route: exact additive endpoint assignment, not FLUS.
All axes are internal registry indices; mask is 2D, -1 outside. No quota repair.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from prediktor_core.common.exceptions import InvariantViolationError, NumericalError, IntegrityError
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.ctmc.projection import project, largest_remainder
from .contracts import require_map, require_mask, require_suitability
from .endpoint import fixed_round, actual
from .flow import grouped_certificate

PROTOCOL = 'm13-endpoint-lp-v1'
EPS = 1e-8

@dataclass(frozen=True)
class Result:
    status: str
    map: np.ndarray | None
    metadata: dict


def quotas_from_generator(generator, initial, mask, registry, horizon, *, profile=REFERENCE_PROFILE):
    """Reuse CTMC and fixed-margin rounding. Return expectation AND integer quotas."""
    m = require_mask(mask)
    a = require_map(initial, m, registry.size)
    rows = np.bincount(a[m], minlength=registry.size)
    p = project(generator, rows, horizon, profile=profile)
    cols = largest_remainder(p.fractions, int(m.sum()), registry)
    q = fixed_round(p.expected_endpoint_counts, rows, cols)
    if q is None:
        raise NumericalError('QUOTA_CONSTRUCTION_FAILURE: incompatible fixed margins')
    return p, q


def validate(initial, mask, allowed, suitability, quotas):
    m = require_mask(mask)
    q = np.asarray(quotas)
    if q.ndim != 2 or q.shape[0] != q.shape[1] or not len(q) or q.dtype.kind not in 'iu' or np.any(q < 0) or np.any(q > int(m.sum())):
        raise InvariantViolationError('Invalid integer transition quotas')
    k = len(q)
    a = require_map(initial, m, k)
    q = q.astype(np.int64, copy=False)
    if not np.array_equal(q.sum(1), np.bincount(a[m], minlength=k)):
        raise InvariantViolationError('Transition quota rows differ from origin counts')
    s = require_suitability(suitability, m, k)
    hard = np.asarray(allowed)
    if hard.dtype != bool or hard.shape != s.shape:
        raise InvariantViolationError('Invalid hard support')
    return a, m, hard, s, q


def support_mask(a, m, hard, s):
    rf = np.ascontiguousarray(hard & (s > 0))
    ids = np.flatnonzero(m)
    rf.reshape(len(s), -1)[a[m], ids] = hard.reshape(len(s), -1)[a[m], ids]
    return rf


def feasibility(a, m, hard, rf, q, should_stop=None):
    """Full graph certificates, per origin. Technical interruption is not infeasibility."""
    h = np.zeros(len(q), dtype=np.int64); r = h.copy()
    for i in range(len(q)):
        if should_stop and should_stop():
            return None
        sub = m & (a == i)
        if not sub.any():
            continue
        h[i] = grouped_certificate(hard, None, sub, q[i], packed_groups=True)[0]
        r[i] = grouped_certificate(rf, None, sub, q[i], packed_groups=True)[0]
    if np.any(r > h) or np.any(h > q.sum(1)):
        raise IntegrityError('Invalid endpoint feasibility certificate')
    return h, r


def _assign(scores, support, demand, incumbent, *, reduce=True, time_limit=None):
    """Transport LP, explicit assignment including stay. Optional exact reduction.
    With stay supported everywhere, s non-stay slots: each destination needs
    only its top s supported cells. Any selected edge outside that set can be
    replaced by an unused top-s cell currently staying, without objective loss.
    Stay has zero utility. All cells outside the union can therefore stay.
    If any stay is prohibited, solve the full supported graph instead.
    """
    n, k = scores.shape
    active = np.flatnonzero(demand)
    s = n - int(demand[incumbent]); total_edges = int(support[:, active].sum())
    if len(active) == 1:
        j = int(active[0])
        if not support[:,j].all():
            raise IntegrityError('Single-destination certificate mismatch')
        return np.full(n,j,np.int64), total_edges, 0, float(scores[:,j].sum())
    if support[:,incumbent].all():
        # Eliminate stay variables exactly, even without candidate reduction.
        dests=np.flatnonzero((demand>0)&(np.arange(k)!=incumbent))
        cells=[]; dest=[]; vals=[]
        for j in dests:
            ids=np.flatnonzero(support[:,j])
            if reduce:ids=ids[np.argsort(-scores[ids,j],kind='stable')[:s]]
            cells.append(ids);dest.append(np.full(len(ids),j));vals.append(scores[ids,j])
        cells=np.concatenate(cells);dest=np.concatenate(dest);v=np.concatenate(vals)
        unique,inv=np.unique(cells,return_inverse=True);e=len(cells);edge=np.arange(e)
        A=coo_matrix((np.ones(e),(inv,edge)),shape=(len(unique),e)).tocsc()
        B=coo_matrix((np.ones(e),(np.searchsorted(dests,dest),edge)),shape=(len(dests),e)).tocsc()
        b=np.ones(len(unique));d=demand[dests]
        opts={} if time_limit is None else {'time_limit':float(time_limit)}
        res=linprog(-v,A_ub=A,b_ub=b,A_eq=B,b_eq=d,bounds=(0,1),method='highs-ipm',options=opts)
        if not res.success:raise NumericalError(f'Endpoint LP solver did not complete: {res.status}: {res.message}')
        x=np.rint(res.x)
        if np.max(abs(x-res.x),initial=0)>1e-7 or np.any((x!=0)&(x!=1)) or not np.array_equal(B@x,d) or np.any(A@x>1):raise IntegrityError('Nonintegral reduced LP result')
        y=res.ineqlin.marginals;z=res.eqlin.marginals;w=res.upper.marginals
        rc=-v-A.T@y-B.T@z-w;obj=float(v@x)
        if not np.isfinite(np.r_[y,z,w,rc]).all() or np.max(y,initial=0)>1e-6 or np.max(w,initial=0)>1e-6 or np.min(rc,initial=0)<-1e-6 or abs(-obj-(b@y+d@z+w.sum()))>1e-6*max(1,s):raise NumericalError('Reduced LP dual certificate outside tolerance')
        out=np.full(n,incumbent,np.int64);used=x==1;out[cells[used]]=dest[used]
        if not np.array_equal(np.bincount(out,minlength=k),demand) or not support[np.arange(n),out].all():raise IntegrityError('Endpoint output violates full graph')
        return out,total_edges,e,obj
    keep=np.arange(n);graph=support[:,active].copy();d=demand[active].copy()
    row,col = np.nonzero(graph); e = len(row); edge = np.arange(e)
    v = scores[keep[row],active[col]]
    # Equality incidence matrix; integrality by bipartite transport structure.
    A = coo_matrix((np.ones(2*e),(np.r_[row,len(keep)+col],np.r_[edge,edge])),shape=(len(keep)+len(active),e)).tocsc()
    b = np.r_[np.ones(len(keep)),d]
    opts = {} if time_limit is None else {'time_limit':float(time_limit)}
    res = linprog(-v,A_eq=A,b_eq=b,bounds=(0,None),method='highs-ipm',options=opts)
    if not res.success:
        raise NumericalError(f'Endpoint LP solver did not complete: {res.status}: {res.message}')
    x = np.rint(res.x)
    if np.max(np.abs(x-res.x),initial=0)>1e-7 or np.any((x!=0)&(x!=1)) or not np.array_equal(A@x,b):
        raise IntegrityError('Nonintegral or invalid LP result')
    dual = res.eqlin.marginals
    rc = -v - A.T@dual
    obj = float(v@x); gap = abs(-obj - float(b@dual))
    if not np.isfinite(dual).all() or np.min(rc,initial=0)<-1e-6 or gap>1e-6*max(1,len(keep)):
        raise NumericalError('LP dual certificate outside tolerance')
    out = np.full(n,incumbent,np.int64); used=x==1
    out[keep[row[used]]] = active[col[used]]
    if not np.array_equal(np.bincount(out,minlength=k),demand) or not support[np.arange(n),out].all():
        raise IntegrityError('Endpoint output violates full graph')
    return out,total_edges,e,obj


def allocate(initial, mask, allowed, suitability, quotas, *, epsilon=EPS, reduce=True, time_limit=None, should_stop=None, score_offset=None):
    if not np.isfinite(epsilon) or not 0<epsilon<1 or (time_limit is not None and (not np.isfinite(time_limit) or time_limit<=0)):
        raise InvariantViolationError('Invalid LP numerical options')
    a,m,hard,s,q=validate(initial,mask,allowed,suitability,quotas)
    k=len(q); n=int(m.sum()); rf=support_mask(a,m,hard,s)
    if score_offset is not None:
        offset=np.asarray(score_offset)
        if offset.shape!=s.shape or offset.dtype.kind not in 'iuf' or not np.isfinite(offset[:,m]).all():
            raise InvariantViolationError('Invalid LP score offsets')
        offset=offset.reshape(k,-1)
    meta=dict(protocol=PROTOCOL,transition_quotas=q.tolist(),quotas=q.sum(0).tolist(),epsilon=float(epsilon),reduction=bool(reduce),domain_cells=n)
    def result(status, out=None):
        return Result(status,out,dict(meta,status=status))
    cert=feasibility(a,m,hard,rf,q,should_stop)
    if cert is None:return result('TECHNICAL_INTERRUPTION')
    h,r=cert; meta.update(hard_flow=int(h.sum()),rf_flow=int(r.sum()),hard_flow_by_origin=h.tolist(),rf_flow_by_origin=r.tolist())
    if h.sum()<n:return result('HARD_CONSTRAINT_INFEASIBILITY')
    if r.sum()<n:return result('RF_SUPPORT_INFEASIBILITY')
    out=a.copy(order='C'); af=a.ravel(); sf=s.reshape(k,-1); rf=rf.reshape(k,-1)
    total=edges=zero_stay=0; objective=0.
    for i in range(k):
        if should_stop and should_stop():return result('TECHNICAL_INTERRUPTION')
        ids=np.flatnonzero(af==i)
        if not len(ids):continue
        p=sf[:,ids].T
        score=np.log(np.maximum(p,epsilon))-np.log(np.maximum(p[:,i],epsilon))[:,None]
        if score_offset is not None:
            z=offset[:,ids].T.astype(np.float64,copy=False)
            score+=z-z[:,i,None]
            if not np.isfinite(score).all():raise NumericalError('Nonfinite perturbed score')
        selected,full,used,obj=_assign(score,rf[:,ids].T,q[i],i,reduce=reduce,time_limit=time_limit)
        out.ravel()[ids]=selected;total+=full;edges+=used;objective+=obj
        zero_stay+=int(np.sum((selected==i)&(p[:,i]==0)))
    if should_stop and should_stop():return result('TECHNICAL_INTERRUPTION')
    if not np.array_equal(actual(a,out,k,m),q) or not rf[out[m],np.flatnonzero(m)].all():raise IntegrityError('Global endpoint invariant')
    meta.update(actual=q.tolist(),target_changes=int(n-np.trace(q)),actual_changes=int(n-np.trace(q)),objective=objective,full_edges=total,lp_edges=edges,zero_score_stays=zero_stay)
    return result('EXACT_CONVERGENCE',out)
