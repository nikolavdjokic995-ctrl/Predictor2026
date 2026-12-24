"""Per-realization class aggregation and within-phase paired horizon contrasts.
Not cell trajectories, nor differences of marginal quantiles.
"""
import numpy as np
from prediktor_core.ensemble.stability import matching_horizon
from prediktor_core.ensemble.products import distribution
from prediktor_core.ensemble.quantities import fractions,covariance
from prediktor_core.flus import require_map,require_mask
from prediktor_core.flus.contracts import require_quotas
from prediktor_core.common.types import integer
from prediktor_core.common.exceptions import IntegrityError


def class_groups(v,groups=None):
    codes=v.classes.codes
    if groups is None:groups={str(c):(c,) for c in codes}
    if not isinstance(groups,dict) or not groups:raise IntegrityError('At least one class group required')
    out={}
    for name,group in groups.items():
        if not isinstance(name,str) or not name.strip():raise IntegrityError('Nonempty group name required')
        if not isinstance(group,(list,tuple)):raise IntegrityError('Group codes must be a list')
        g=tuple(integer(c,'class code') for c in group)
        if not g or len(set(g))!=len(g) or not set(g)<=set(codes):raise IntegrityError('Unknown, empty or duplicate class group')
        out[name]=tuple(codes.index(c) for c in g)
    return out


def _rows(result,v,year,kind,mask=None):
    rows=matching_horizon(result,v,year);m=require_mask(v.domains.simulation_mask);K=v.classes.size;N=int(m.sum());area=v.domains.grid.cell_area_m2/10000
    if kind not in ('ctmc','target','flus'):raise IntegrityError('Unknown quantity kind')
    if mask is not None:
        mask=np.asarray(mask)
        if kind!='flus' or mask.dtype!=bool or mask.shape!=m.shape or np.any(mask&~m):raise IntegrityError('Zones require FLUS and a subset of the simulation domain')
    else:mask=m
    out={}
    for r in rows:
        if kind=='ctmc' and r.fractions is not None:out[r.realization]=fractions(r.fractions,K)*N
        elif kind=='target' and r.quotas is not None:
            q=require_quotas(r.quotas,N)
            if q.shape!=(K,):raise IntegrityError('Invalid quota class axis')
            out[r.realization]=q
        elif kind=='flus' and r.status.valid_map:
            a=require_map(r.map,m,K)
            if mask.any():out[r.realization]=np.bincount(a[mask],minlength=K)
    return out,int(mask.sum()),area


def group_metadata(v,groups):
    g=class_groups(v,groups)
    counts={i:sum(i in ix for ix in g.values()) for i in range(v.classes.size)}
    overlap=[v.classes.codes[i] for i,n in counts.items() if n>1]
    return {'overlapping_codes':overlap,'unassigned_codes':[v.classes.codes[i] for i,n in counts.items() if n==0],
            'warning':'Overlapping groups are not additive; their sum is not domain area.' if overlap else None}


def _group_summary(data,groups,v,N,area,origin=None):
    ids=sorted(data);rows=[]
    for name,idx in groups.items():
        x=np.asarray([float(data[i][list(idx)].sum()) for i in ids]);ha=x*area
        row={'group':name,'codes':[v.classes.codes[k] for k in idx],'ha':distribution(ha),'fraction':distribution(x/N) if N else distribution([]),'per_id':[{'realization':i,'ha':a} for i,a in zip(ids,ha)]}
        if origin is not None:
            n=float(origin[list(idx)].sum());delta=x-n
            row.update(initial_ha=n*area,initial_fraction=n/N if N else None,
                delta_ha=distribution(delta*area),delta_pp=distribution(delta*100/N) if N else distribution([]),
                relative_change_percent=distribution(delta*100/n) if n else None)
        rows.append(row)
    return rows


def _endpoint_membership(result,v,year,g,mask,area):
    """Binary outside/inside transitions, not within-group class changes or paths."""
    m=v.domains.simulation_mask;K=v.classes.size;N=int(mask.sum())
    initial=require_map(v.initial_lulc,m,K)[mask];rows={name:[] for name in g}
    for r in matching_horizon(result,v,year):
        if not r.status.valid_map or not N:continue
        final=require_map(r.map,m,K)[mask]
        # One joint count matrix per realization, then evaluate each group.
        joint=np.bincount(initial*K+final,minlength=K*K).reshape(K,K)
        for name,ix in g.items():
            inside=int(joint[np.ix_(ix,ix)].sum())
            loss=int(joint[list(ix),:].sum())-inside
            gain=int(joint[:,list(ix)].sum())-inside
            outside=N-inside-loss-gain
            if min(inside,loss,gain,outside)<0:raise IntegrityError('Membership conservation failed')
            rows[name].append({'realization':r.realization,'gain_ha':gain*area,'loss_ha':loss*area,
                'persistent_inside_ha':inside*area,'persistent_outside_ha':outside*area,'net_change_ha':(gain-loss)*area})
    return {name:{'per_id':rs,**{k:distribution([r[k] for r in rs]) for k in ('gain_ha','loss_ha','persistent_inside_ha','persistent_outside_ha','net_change_ha')}} for name,rs in rows.items()}


def aggregate_classes(result,v,year,groups=None,*,kind='flus',mask=None):
    g=class_groups(v,groups);data,N,area=_rows(result,v,year,kind,mask)
    m=require_mask(v.domains.simulation_mask);a=require_map(v.initial_lulc,m,v.classes.size)
    origin=np.bincount(a[m if mask is None else mask],minlength=v.classes.size)
    summaries=_group_summary(data,g,v,N,area,origin)
    if kind=='flus':
        endpoints=_endpoint_membership(result,v,year,g,m if mask is None else mask,area)
        for row in summaries:row['endpoint_membership']=endpoints[row['group']]
    return {'year':year,'kind':kind,'domain_cells':N,'ids':sorted(data),'planned':len(result.planned_ids),
            'status':'AVAILABLE' if data else 'UNAVAILABLE','groups':summaries,**group_metadata(v,groups)}


def paired_year_quantities(result,v,year_a,year_b,groups=None,*,kind='flus',mask=None):
    if year_a>=year_b:raise IntegrityError('Expected increasing horizons')
    g=class_groups(v,groups);a,N,area=_rows(result,v,year_a,kind,mask);b,_,_=_rows(result,v,year_b,kind,mask)
    ids=sorted(a.keys()&b.keys());d={i:b[i]-a[i] for i in ids}
    if any(abs(float(x.sum()))>1e-9*max(1,N) for x in d.values()):raise IntegrityError('Paired quantity conservation')
    return {'year_a':year_a,'year_b':year_b,'kind':kind,'domain_cells':N,'B_pair':len(ids),'ids':ids,'only_a':sorted(a.keys()-b.keys()),'only_b':sorted(b.keys()-a.keys()),'status':'AVAILABLE' if ids else 'UNAVAILABLE','groups':_group_summary(d,g,v,N,area),'joint_fraction':covariance([d[i]/N for i in ids],v.classes.size) if N else covariance([],v.classes.size),**group_metadata(v,groups)}
