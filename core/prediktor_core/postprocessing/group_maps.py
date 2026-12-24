"""Binary membership uncertainty, conditional on valid spatial members.
Independent groups are not a partition. Never compute a grouped modal class
by relabeling a multiclass modal map. No new simulation or model fitting.
"""
import numpy as np
from prediktor_core.ensemble.stability import matching_horizon
from prediktor_core.flus import require_map,require_mask
from .paired_quantities import class_groups

METRICS={'Probability':'Probability of membership in group',
         'Entropy':'Binary membership entropy (base 2)',
         'Change_Probability':'Probability of membership change from phase origin',
         'MCSE':'Monte Carlo standard error of membership probability'}


def export_group_maps(stage,result,v,years,groups):
    import rasterio
    m=require_mask(v.domains.simulation_mask);K=v.classes.size;grid=v.domains.grid
    initial=require_map(v.initial_lulc,m,K);out=[];files=[]
    for year in years:
        members=[r for r in matching_horizon(result,v,year) if r.status.valid_map]
        B=len(members)
        for index,(name,ix) in enumerate(class_groups(v,groups).items(),1):
            record={'year':year,'group':name,'codes':[v.classes.codes[i] for i in ix],
                    'B_L':B,'valid_ids':[r.realization for r in members],
                    'status':'AVAILABLE' if B else 'UNAVAILABLE','files':{}}
            out.append(record)
            if not B:continue
            # Work in windows and keep only one group's count array per window.
            # Confirmed maps were validated by restore_reference, not reloaded here.
            from contextlib import ExitStack
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),ExitStack() as stack:
                datasets={}
                for metric,desc in METRICS.items():
                    filename=f'Group_{index:04d}_{year}_{metric}.tif';record['files'][metric]=filename;files.append(filename)
                    ds=stack.enter_context(rasterio.open(stage/filename,'w',driver='GTiff',height=grid.rows,width=grid.cols,count=1,dtype='float32',crs=grid.crs_wkt,transform=rasterio.Affine.from_gdal(*grid.geotransform),compress='deflate',tiled=True,blockxsize=256,blockysize=256,nodata=np.nan))
                    ds.set_band_description(1,desc);ds.update_tags(group=name,class_codes=','.join(map(str,record['codes'])),valid_members=str(B),phase=v.phase,year=str(year));datasets[metric]=ds
                for _,window in datasets['Probability'].block_windows(1):
                    r,c=window.toslices();valid=m[r,c];counts=np.zeros(valid.shape,dtype=np.uint64)
                    for member in members:counts+=np.isin(member.map[r,c],ix)&valid
                    p=counts.astype(np.float64)/B;entropy=np.zeros_like(p);inside=(p>0)&(p<1);q=p[inside];entropy[inside]=-q*np.log2(q)-(1-q)*np.log2(1-q)
                    change=np.where(np.isin(initial[r,c],ix),1-p,p)
                    arrays={'Probability':p,'Entropy':entropy,'Change_Probability':change,'MCSE':np.sqrt(p*(1-p)/B)}
                    for metric,a in arrays.items():
                        a[~valid]=np.nan;ds=datasets[metric];ds.write(a.astype('float32'),1,window=window);ds.write_mask(valid.astype('uint8')*255,window=window)
    return out,files
