"""Durable, row-chunked products of the actual selected spatial prefix.
No IID Monte Carlo SE claim. Class codes remain exact Int64 with explicit masks.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import numpy as np
import rasterio
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.ensemble.products import EnsembleCounter
from prediktor_core.flus.endpoint import actual
from prediktor_core.flus.endpoint_lp import support_mask
from prediktor_core.rng.streams import modal_tie
from .identity import TaskId,cache_key
from .lifecycle import Outcome,SafeInterruption,artifact_path

PROTOCOL='m13-spatial-products-v1'

def _close(a):
    if isinstance(a,np.memmap):a._mmap.close()


def _maps(split,year,ids):
    l=split.life.ledger;d=split.domains[year];rec=split.records();paths=[]
    for b in ids:
        v=l.confirmed(split.spatial_task(b,year))
        if v is None or v.metadata['status']!='EXACT_CONVERGENCE':raise IntegrityError('Product requires exact confirmed member')
        paths.append((b,artifact_path(l,v,'map.npy'),np.asarray(rec[b]['horizons'][str(year)]['quotas'])))
    return paths


def _derive(stage,paths,d,grid,phase,year,stop):
    k=d.registry.size;m=d.mask;a=d.initial;n=d.n;B=len(paths);C=EnsembleCounter(m,k,B,path=stage/'counts.npy');support=support_mask(a,m,d.allowed,d.suitability);flat=np.flatnonzero(m);codes=np.asarray(d.registry.codes,dtype=np.int64)
    def boundary():
        if stop():raise SafeInterruption('Spatial product generation interrupted')
    try:
        for b,path,q in paths:
            boundary();x=np.load(path,mmap_mode='r',allow_pickle=False)
            try:
                C.add(b,x)
                if not np.array_equal(actual(a,x,k,m),q) or not support.reshape(k,-1)[x[m],flat].all():raise IntegrityError('Product member violates quota/support')
            finally:_close(x)
        C.verify();del support,flat
        # Hamming medoid: sum of ensemble class counts at every member cell.
        # Second pass one mmap at a time, not B open descriptors.
        best=-1;medoid=None;ties=0
        for b,path,_ in paths:
            boundary();x=np.load(path,mmap_mode='r',allow_pickle=False);score=0
            try:
                for r in range(0,m.shape[0],128):
                    sl=slice(r,r+128);v=m[sl];z=C.counts[:,sl][:,v];score+=int(z[x[sl][v],np.arange(int(v.sum()))].sum(dtype=np.uint64))
            finally:_close(x)
            if score>best:best=score;medoid=(b,path);ties=1
            elif score==best:ties+=1
        files={'class_probability':('Class_probability.tif','float32',k),'change_probability':('Change_probability.tif','float32',1),'entropy':('Entropy.tif','float32',1),'modal_class':('Modal_class.tif','int64',1),'medoid_class':('Medoid_class.tif','int64',1)}
        modal_sum=0;change_sum=0;entropy_sum=0.;counts=np.zeros(k,np.int64);med=np.load(medoid[1],mmap_mode='r',allow_pickle=False)
        try:
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),ExitStack() as stack:
                ds={}
                for key,(name,dtype,bands) in files.items():
                    ds[key]=stack.enter_context(rasterio.open(stage/name,'w',driver='GTiff',height=grid.rows,width=grid.cols,count=bands,dtype=dtype,crs=grid.crs_wkt,transform=rasterio.Affine.from_gdal(*grid.geotransform),compress='deflate',tiled=True,blockxsize=256,blockysize=256,nodata=np.nan if dtype=='float32' else None))
                    ds[key].update_tags(protocol=PROTOCOL,valid_members=str(B),year=str(year),scope='empirical selected prefix; conditional on feasible quantities')
                for j,code in enumerate(codes,1):ds['class_probability'].set_band_description(j,f'Class {code}');ds['class_probability'].update_tags(j,class_code=str(code))
                for _,window in ds['change_probability'].block_windows(1):
                    boundary();r,c=window.toslices();v=m[r,c];z=C.counts[:,r,c][:,v];p=z.astype(float)/B;idx=np.arange(int(v.sum()));orig=a[r,c][v];mx=z.max(0);win=z.argmax(0).astype(np.int64)
                    loc=np.flatnonzero(v)
                    for i in np.flatnonzero((z==mx).sum(0)>1):
                        row,col=np.unravel_index(loc[i],v.shape);gid=(r.start+row)*m.shape[1]+c.start+col;win[i]=modal_tie(phase,year,int(gid),np.flatnonzero(z[:,i]==mx[i]))
                    ch=B-z[orig,idx];modal_sum+=int(mx.sum(dtype=np.uint64));change_sum+=int(ch.sum(dtype=np.uint64));counts+=np.bincount(win,minlength=k)
                    with np.errstate(divide='ignore',invalid='ignore'):H=-np.where(p>0,p*np.log(p),0).sum(0)
                    if k>1:H/=np.log(k)
                    else:H[:]=0
                    entropy_sum+=float(H.sum());pp=np.full((k,*v.shape),np.nan,np.float32);pp[:,v]=p
                    ds['class_probability'].write(pp,window=window)
                    for key,values in [('change_probability',ch/B),('entropy',H),('modal_class',codes[win]),('medoid_class',codes[med[r,c][v]])]:
                        dtype=files[key][1];x=np.full(v.shape,np.nan if dtype=='float32' else 0,dtype=dtype);x[v]=values;ds[key].write(x,1,window=window)
                    for out in ds.values():out.write_mask(v.astype(np.uint8)*255,window=window)
        finally:_close(med)
        risk=1-best/(B*n);modal_risk=1-modal_sum/(B*n)
        if risk+1e-12<modal_risk:raise IntegrityError('Medoid risk below modal optimum')
        # Retain no scratch count array. Only final maps and report metadata.
        return {'status':'AVAILABLE','B':B,'ids':[b for b,_,_ in paths],'medoid_id':medoid[0],'medoid_ties':ties,'modal_risk':modal_risk,'medoid_risk':risk,'mean_change_probability':change_sum/(B*n),'mean_normalized_entropy':entropy_sum/n,'modal_class_counts':counts.tolist(),'class_codes':codes.tolist(),'scope':'mode is cellwise and need not meet any member quota; medoid is an actual exact member','files':{k:v[0] for k,v in files.items()}},{v[0]:stage/v[0] for v in files.values()}
    finally:_close(C.counts)


def publish_products(split,v,ids,*,decision=None):
    l=split.life.ledger;ids=sorted(ids);out={}
    if len(ids)!=len(set(ids)):raise IntegrityError('Duplicate spatial product ID')
    for year in split.years:
        t=TaskId(l.run,v.phase,'m13_products',year=year,scenario=PROTOCOL);parents=[split.task('split_selection')]
        if decision is not None:
            # Use the actual terminal look task as a direct dependency.
            parents.append(TaskId(l.run,v.phase,'adaptive_look',decision.metadata['n'],scenario='m13-adaptive-precision-v1',variant=f'exp{split.exp}'))
        parents.extend(split.spatial_task(b,year) for b in ids)
        l.register(t,cache_key('m13_products',inputs={'split':split.spec,'ids':ids},parameters={'year':year},versions={'protocol':PROTOCOL,'rasterio':rasterio.__version__}),parents=parents)
        with TemporaryDirectory(dir=l.root,prefix='m13-products-') as tmp:
            def work(cp,pub,stop):
                if not ids:return Outcome('NO_SPATIAL_MEMBERS',False,{'status':'UNAVAILABLE','B':0,'ids':[]},{})
                md,src=_derive(Path(tmp),_maps(split,year,ids),split.domains[year],v.domains.grid,split.runner.phase,year,stop)
                return Outcome('SPATIAL_PRODUCTS_CONFIRMED',True,md,src)
            z=split.life.run_task(t,work)
        out[str(year)]={**z.metadata,'artifacts':{f['name']:f['path'] for f in z.files}}
    return out
