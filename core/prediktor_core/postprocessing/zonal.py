"""Aligned categorical zonal postprocessing; no new scientific fit or simulation."""
import numpy as np
from prediktor_core.inputs.raster_io import read_raster
from prediktor_core.ensemble.products import distribution
from prediktor_core.ensemble.quantities import covariance
from prediktor_core.ensemble.stability import matching_horizon
from prediktor_core.flus import require_map,require_mask
from prediktor_core.common.types import integer
from prediktor_core.common.exceptions import IntegrityError


def summarize_zones(result,v,year,path,*,band=1,zone_codes=None,chunk_cells=65536):
    raster=read_raster(path,band,reference=v.domains.grid,categorical=True)
    return summarize_zone_snapshot(result,v,year,raster,zone_codes=zone_codes,chunk_cells=chunk_cells)


def summarize_zone_snapshot(result,v,year,raster,*,zone_codes=None,chunk_cells=65536):
    """Use the same verified immutable zone snapshot for every horizon of a system.

    Sparse transition triplets use original class codes, from actual origin to
    simulated endpoint. Absent triplets in a valid member have count zero.
    No transition matrix is manufactured for an empty zone or invalid member.
    """
    members=[r for r in matching_horizon(result,v,year) if r.status.valid_map]
    m=require_mask(v.domains.simulation_mask);K=v.classes.size
    chunk=integer(chunk_cells,'chunk_cells')
    if chunk<1:raise IntegrityError('Invalid chunk size')
    all_codes=sorted(map(int,np.unique(raster.values[raster.valid])))
    if zone_codes is None:codes=all_codes
    else:
        codes=sorted(integer(z,'zone code') for z in zone_codes)
        if not codes or len(set(codes))!=len(codes):raise IntegrityError('Invalid selected zone codes')
    Z=len(codes)
    if any(not np.iinfo(np.int64).min<=c<=np.iinfo(np.int64).max for c in codes):raise IntegrityError('Zone code outside signed Int64')
    if Z*K*K>np.iinfo(np.intp).max:raise IntegrityError('Zone/class transition index overflow')
    axis=np.asarray(codes,dtype=np.int64);z=np.full(m.size,-1,dtype=np.int64)
    if Z:
        valid=np.flatnonzero(raster.valid);values=raster.values.ravel()[valid].astype(np.int64);ix=np.searchsorted(axis,values);ok=ix<Z;ok[ok]=axis[ix[ok]]==values[ok];z[valid[ok]]=ix[ok]
    whole=np.bincount(z[z>=0],minlength=Z);valid=m.ravel()&(z>=0);n=np.bincount(z[valid],minlength=Z)
    origin_map=require_map(v.initial_lulc,m,K).ravel()
    initial=np.bincount(z[valid]*K+origin_map[valid],minlength=Z*K).reshape(Z,K)
    if not np.array_equal(initial.sum(1),n):raise IntegrityError('Zonal origin conservation')
    # Aggregate the sparse transitions by chunks. Avoid Z*K*K dense storage.
    def count(a):
        a=require_map(a,m,K).ravel();total=np.zeros(Z*K,dtype=np.int64);joint={}
        for start in range(0,m.size,chunk):
            sl=slice(start,start+chunk);q=valid[sl];zz=z[sl][q];aa=a[sl][q];oo=origin_map[sl][q]
            total+=np.bincount(zz*K+aa,minlength=Z*K)
            keys,counts=np.unique((zz*K+oo)*K+aa,return_counts=True)
            for key,cnt in zip(keys,counts):
                key=int(key);joint[key]=joint.get(key,0)+int(cnt)
        out=total.reshape(Z,K)
        if not np.array_equal(out.sum(1),n):raise IntegrityError('Zonal conservation')
        transitions=[[] for _ in codes];row_counts=np.zeros_like(initial);col_counts=np.zeros_like(out)
        for key,cnt in sorted(joint.items()):
            zz,rem=divmod(key,K*K);i,j=divmod(rem,K)
            transitions[zz].append([v.classes.codes[i],v.classes.codes[j],cnt]);row_counts[zz,i]+=cnt;col_counts[zz,j]+=cnt
        if not np.array_equal(row_counts,initial) or not np.array_equal(col_counts,out):raise IntegrityError('Zonal transition margins differ')
        return out,transitions
    counts=[count(r.map) for r in members];area=v.domains.grid.cell_area_m2/10000;rows=[]
    for j,code in enumerate(codes):
        N=int(n[j]);vals=[a[j] for a,_ in counts] if N else [];origin=initial[j];joint=covariance([a/N for a in vals],K);joint['covariance_ha2']=None if joint['covariance'] is None else (np.asarray(joint['covariance'])*(N*area)**2).tolist()
        rows.append({'zone_code':code,'zone_cells':int(whole[j]),'simulation_cells':N,'coverage':N/int(whole[j]) if whole[j] else None,'initial_counts':origin.tolist(),
                     'status':'AVAILABLE' if vals else 'UNAVAILABLE','reason':None if vals else ('EMPTY_ZONE' if not N else 'NO_VALID_FLUS_MAPS'),
                     'planned':len(result.planned_ids),'B_L':len(vals),'domain_ha':N*area,
                     'per_id':[{'realization':r.realization,'counts':a.tolist(),'transitions':t[j]} for r,a,(_,t) in zip(members,vals,counts)],'joint':joint,
                     'classes':[{'code':k,'initial_ha':int(origin[i])*area if N else None,'initial_fraction':int(origin[i])/N if N else None,'ha':distribution([a[i]*area for a in vals]),'delta_ha':distribution([(int(a[i])-int(origin[i]))*area for a in vals]),'fraction':distribution([a[i]/N for a in vals]),'delta_pp':distribution([(int(a[i])-int(origin[i]))*100/N for a in vals]),'relative_change_percent':distribution([(int(a[i])-int(origin[i]))*100/int(origin[i]) for a in vals]) if origin[i] else None} for i,k in enumerate(v.classes.codes)]})
    domain=int(m.sum());valid_zone=int((raster.valid&m).sum());selected=int(n.sum());missing=domain-valid_zone;omitted=valid_zone-selected
    if min(missing,omitted)<0 or selected+omitted+missing!=domain:raise IntegrityError('Zonal coverage conservation')
    return {'year':year,'kind':'flus','zone_raster':raster.metadata(),'selected_zone_codes':codes,'available_zone_codes':all_codes,
            'covered_simulation_cells':selected,'simulation_cells':domain,'coverage':selected/domain,'valid_zone_cells_in_simulation':valid_zone,
            'nodata_simulation_cells':missing,'unselected_simulation_cells':omitted,'cell_area_ha':area,
            'planned':len(result.planned_ids),'valid_flus_ids':[r.realization for r in members],
            'transition_convention':'Sparse [from original LULC code, to original LULC code, cell count]; origin-to-endpoint, not a temporal trajectory.',
            'zones':rows}
