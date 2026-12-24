import numpy as np
from prediktor_core.ensemble.products import spatial_products,distribution
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.rng.streams import Phase
from prediktor_core.flus import require_mask,require_map
from prediktor_core.ensemble.stability import matching_horizon
from prediktor_core.ensemble.selection import cdf_distance


def crn_statistics(reference,alternative):
    a=np.asarray(reference,dtype=float);b=np.asarray(alternative,dtype=float)
    if a.shape!=b.shape or a.ndim!=1 or not np.isfinite(a).all() or not np.isfinite(b).all():raise IntegrityError('Invalid paired scalars')
    d=b-a;n=len(a);den=float(a.var(ddof=1)+b.var(ddof=1)) if n>1 else None;ratio=float(d.var(ddof=1)/den) if den else None
    return {'difference':distribution(d),'reference':distribution(a),'alternative':distribution(b),'variance_ratio':ratio,'covariance':float(np.cov(a,b,ddof=1)[0,1]) if n>1 else None}


def compare_maps(pairs,initial,mask,K,phase,year):
    pairs=sorted(pairs,key=lambda x:x[0]);ids=[i for i,_,_ in pairs];n=len(ids);m=require_mask(mask);initial=require_map(initial,m,K);N=int(m.sum());pairs=[(i,require_map(a,m,K,preserve_storage=True),require_map(b,m,K,preserve_storage=True)) for i,a,b in pairs]
    if not n:return {'B_pair':0,'status':'NO_VALID_PAIRS'}
    r=spatial_products([(i,a) for i,a,b in pairs],initial,m,K,phase,year);a=spatial_products([(i,b) for i,a,b in pairs],initial,m,K,phase,year);delta=(a['counts'].astype(np.int64)-r['counts'].astype(np.int64))/n;delta[:,~m]=np.nan;tv=np.full(m.shape,np.nan);tv[m]=abs(delta[:,m]).sum(0)/2;j=np.zeros(m.shape,float);records=[];plus=np.zeros_like(r['counts'],dtype=np.int64);minus=plus.copy();quant=[]
    for i,x,y in pairs:
        j+=m&(x!=y);xc=np.bincount(x[m],minlength=K);yc=np.bincount(y[m],minlength=K);td=float(np.mean(x[m]!=y[m]));qd=float(abs(xc-yc).sum()/(2*N));records.append(dict(realization=i,TD=td,QD=qd,AD=td-qd));quant.append((xc,yc));records[-1].update(reference_counts=xc.tolist(),alternative_counts=yc.tolist(),delta_counts=(yc-xc).tolist())
        for k in range(K):plus[k]+=m&(y==k)&(x!=k);minus[k]+=m&(x==k)&(y!=k)
    j/=n;j[~m]=np.nan;dc=a['change_probability']-r['change_probability'];
    if np.any(abs(dc[m])>tv[m]+1e-12) or np.any(tv[m]>j[m]+1e-12):raise IntegrityError('Paired probability bounds failed')
    mc=None
    if n>1:
        mc=np.sqrt((n*(plus+minus)-(plus-minus)**2)/(n*n*(n-1)));mc[:,~m]=np.nan
    union=m&((r['mode']!=initial)|(a['mode']!=initial));modal_diff=m&(a['mode']!=r['mode']);de=a['entropy']-r['entropy']
    if not np.isclose(j[m].mean(),np.mean([x['TD'] for x in records]),rtol=0,atol=1e-12):raise IntegrityError('Paired disagreement identity')
    return {'modal_disagreement_global':float(modal_diff.sum()/N),'modal_disagreement_change_union':float(modal_diff[union].mean()) if union.any() else None,'change_union_cells':int(union.sum()),'mean_delta_entropy':float(de[m].mean()),'mean_absolute_delta_entropy':float(abs(de[m]).mean()),'B_pair':n,'ids':ids,'reference':r,'alternative':a,'delta_probability':delta,'TV':tv,'paired_disagreement':j,'delta_change':dc,'delta_entropy':a['entropy']-r['entropy'],'modal_disagreement':np.where(m,a['mode']!=r['mode'],np.nan),'class_mcse':mc,'metrics':records,'quantities':[crn_statistics([x[k] for x,y in quant],[y[k] for x,y in quant]) for k in range(K)]}


def summarize_sensitivity(v,ref_rf,alt_rf,reference,alternative,year):
    from .paired import check_pair
    from prediktor_core.ensemble.execution import rf_identity
    check_pair(v,ref_rf,alt_rf,reference)
    if (not alternative.complete or alternative.rf_digest!=rf_identity(alt_rf)
        or alternative.bootstraps is not reference.bootstraps or alternative.profile!=reference.profile
        or alternative.experiment!=reference.experiment or alternative.planned_ids!=reference.planned_ids
        or alternative.years!=reference.years):raise IntegrityError('Incompatible in-memory paired results')
    return _summarize_paired(v,ref_rf,alt_rf,reference,alternative,year,alt_rf.report['sensitivity'])


def _summarize_paired(v,ref_rf,alt_rf,reference,alternative,year,descriptor):
    rr=matching_horizon(reference,v,year);aa=matching_horizon(alternative,v,year)
    for x,y in zip(rr,aa):
        for k in ('fractions','quotas'):
            if not np.array_equal(getattr(x,k),getattr(y,k)):raise IntegrityError('Paired CTMC projection or quota differs')
    a={r.realization:r for r in rr if r.status.valid_map};b={r.realization:r for r in aa if r.status.valid_map};ids=sorted(a.keys()&b.keys());m=v.domains.simulation_mask
    p=compare_maps([(i,a[i].map,b[i].map) for i in ids],v.initial_lulc,m,v.classes.size,Phase[v.phase.upper()],year)
    s,t=ref_rf.suitability[year],alt_rf.suitability[year]
    for z in (s,t):
        if z.shape!=(v.classes.size,*m.shape) or not np.isfinite(z[:,m]).all() or np.any(z[:,m]<-1e-12) or np.any(z[:,m]>1+1e-12) or not np.allclose(z[:,m].sum(0),1,rtol=0,atol=1e-10):raise IntegrityError('Invalid paired suitability')
    tv=np.full(m.shape,np.nan);tv[m]=np.abs(s[:,m]-t[:,m]).sum(0)/2
    p.update(year=year,class_codes=v.classes.codes,planned_ids=reference.planned_ids,reference_only=sorted(a.keys()-b.keys()),alternative_only=sorted(b.keys()-a.keys()),neither=sorted(set(reference.planned_ids)-a.keys()-b.keys()),RF_TV=tv,RF_TV_summary=distribution(tv[m]),alternative_rf=descriptor)
    # Selection: compare shared Q on each valid scenario and intersection, not independent samples.
    q={r.realization:r.fractions for r in rr if r.fractions is not None};Q=sorted(q)
    def selection(selected):
        sel=sorted(selected);missing=sorted(set(Q)-set(sel));f=len(missing)/len(Q) if Q else None
        shift=np.mean([q[i] for i in sel],0)-np.mean([q[i] for i in Q],0) if sel else None
        distances=[cdf_distance([q[i][k] for i in Q],[q[i][k] for i in sel]) for k in range(v.classes.size)]
        D=None if shift is None else float(abs(shift).sum()/2)
        if D is not None and (D>f+1e-12 or any(x>f+1e-12 for x in distances)):raise IntegrityError('Paired selection bound')
        return {'valid_ids':sel,'missing_Q_ids':missing,'missing_fraction':f,'mean_shift':shift,'TV':D,'CDF':distances}
    p['selection']={'reference':selection(a),'alternative':selection(b),'paired':selection(ids)}
    if ids:
        area=v.domains.grid.cell_area_m2/10000
        p['quantities_ha']=[crn_statistics([np.count_nonzero(a[i].map[m]==k)*area for i in ids],[np.count_nonzero(b[i].map[m]==k)*area for i in ids]) for k in range(v.classes.size)]
        p['quantities_fraction']=[crn_statistics([np.count_nonzero(a[i].map[m]==k)/m.sum() for i in ids],[np.count_nonzero(b[i].map[m]==k)/m.sum() for i in ids]) for k in range(v.classes.size)]
        p['metric_summary']={k:distribution([r[k] for r in p['metrics']]) for k in ('TD','QD','AD')}
    return p


def paired_zones(v,reference,alternative,year,path,*,band=1,chunk_cells=65536):
    """Postprocess aligned zones, on the intersection of valid IDs only."""
    from prediktor_core.postprocessing.zonal import summarize_zones
    if (reference.bootstraps is not alternative.bootstraps or reference.planned_ids!=alternative.planned_ids or reference.profile!=alternative.profile or reference.experiment!=alternative.experiment):raise IntegrityError('Incompatible paired zonal ensemble')
    rr=matching_horizon(reference,v,year);aa=matching_horizon(alternative,v,year)
    for x,y in zip(rr,aa):
        if not np.array_equal(x.quotas,y.quotas) or not np.array_equal(x.fractions,y.fractions):raise IntegrityError('Paired zonal quotas differ')
    r=summarize_zones(reference,v,year,path,band=band,chunk_cells=chunk_cells);a=summarize_zones(alternative,v,year,path,band=band,chunk_cells=chunk_cells)
    if r['zone_raster']!=a['zone_raster']:raise IntegrityError('Zone raster changed')
    out=[];area=v.domains.grid.cell_area_m2/10000
    for x,y in zip(r['zones'],a['zones']):
        if x['zone_code']!=y['zone_code'] or x['simulation_cells']!=y['simulation_cells']:raise IntegrityError('Zone axis changed')
        u={i['realization']:i['counts'] for i in x['per_id']};w={i['realization']:i['counts'] for i in y['per_id']};ids=sorted(u.keys()&w.keys())
        out.append({'zone_code':x['zone_code'],'simulation_cells':x['simulation_cells'],'B_pair':len(ids),'ids':ids,'reference_only':sorted(u.keys()-w.keys()),'alternative_only':sorted(w.keys()-u.keys()),'classes':[{'code':c,'ha':crn_statistics([u[i][k]*area for i in ids],[w[i][k]*area for i in ids]),'per_id_delta_ha':[{'realization':i,'value':(w[i][k]-u[i][k])*area} for i in ids]} for k,c in enumerate(v.classes.codes)]})
    return {'year':year,'zone_raster':r['zone_raster'],'zones':out}
