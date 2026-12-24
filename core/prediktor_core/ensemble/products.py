"""Reference uncertainty summaries, conditional on the specified valid IDs."""
import numpy as np
from scipy.stats import binom
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.rng.streams import Phase,modal_tie
from prediktor_core.flus import require_map,require_mask
from prediktor_core.common.types import integer
from .quantities import quantity_products


def distribution(values):
    a=np.asarray(values,dtype=float)
    if a.ndim!=1:raise IntegrityError('Distribution requires one scalar per ID')
    a=np.sort(a);n=len(a)
    if not n:return dict(n=0,mean=None,sd=None,minimum=None,maximum=None,median=None,lower=None,upper=None,mcse_mean=None,width=None,mc_interval_lower=None,mc_interval_upper=None)
    if not np.isfinite(a).all():raise IntegrityError('Nonfinite distribution')
    lo=float(a[(n+39)//40-1]);hi=float(a[(39*n+39)//40-1]);sd=float(a.std(ddof=1)) if n>1 else None
    def mc(u):
        r=int(binom.ppf(.025,n,u));s=int(binom.ppf(.975,n,u))+1
        return {'ranks':[r,s],'bounds':[float(a[r-1]),float(a[s-1])] if r>=1 and s<=n else None}
    return dict(n=n,mean=float(a.mean()),sd=sd,minimum=float(a[0]),maximum=float(a[-1]),median=float(a[(n+1)//2-1]),lower=lo,upper=hi,width=hi-lo,mcse_mean=None if sd is None else sd/np.sqrt(n),mc_interval_lower=mc(.025),mc_interval_upper=mc(.975))


class EnsembleCounter:
    """Disposable exact integer accumulator; confirmed member maps are authority.

    Not a persisted checkpoint. Each valid ID is added exactly once in canonical
    order. A new instance is rebuilt on restart, including memmap scratch files.
    """
    def __init__(self,mask,K,planned,*,path=None,chunk_rows=128):
        self.mask=require_mask(mask);self.K=integer(K,'K');self.planned=integer(planned,'planned count');self.chunk_rows=integer(chunk_rows,'chunk rows');self.ids=[]
        if self.K<1 or self.planned<1 or self.planned>2**63-1 or self.chunk_rows<1:raise IntegrityError('Invalid counter dimensions')
        dtype=np.uint16 if self.planned<=65535 else np.uint32 if self.planned<=2**32-1 else np.uint64
        shape=(self.K,*self.mask.shape)
        if path is None:self.counts=np.zeros(shape,dtype=dtype)
        else:
            from pathlib import Path
            if Path(path).exists():raise IntegrityError('Count file exists')
            self.counts=np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape);self.counts[:]=0
    def add(self,b,a):
        b=integer(b,'realization ID');m=self.mask;K=self.K;a=np.asarray(a)
        if b<1 or (self.ids and b<=self.ids[-1]) or len(self.ids)>=self.planned:raise IntegrityError('Non-increasing, duplicate or excessive ensemble ID')
        if a.shape!=m.shape or a.dtype.kind not in 'iu':raise IntegrityError('Invalid ensemble map')
        # Validate the complete map before changing any counts.
        for r in range(0,m.shape[0],self.chunk_rows):
            sl=slice(r,r+self.chunk_rows);v=m[sl];x=a[sl]
            if np.any(x[v]<0) or np.any(x[v]>=K) or np.any(x[~v]!=-1):raise IntegrityError('Invalid ensemble map')
        for r in range(0,m.shape[0],self.chunk_rows):
            sl=slice(r,r+self.chunk_rows);v=m[sl];x=a[sl]
            for k in range(K):self.counts[k,sl]+=v&(x==k)
        self.ids.append(b)
    def verify(self):
        for r in range(0,self.mask.shape[0],self.chunk_rows):
            sl=slice(r,r+self.chunk_rows);v=self.mask[sl];c=self.counts[:,sl]
            if np.any(c[:,v].sum(0,dtype=np.uint64)!=len(self.ids)) or np.any(c[:,~v]!=0):raise IntegrityError('Ensemble counts fail conservation')
        if isinstance(self.counts,np.memmap):self.counts.flush()


def spatial_products(maps,initial,mask,K,phase,year,*,count_path=None,product_dir=None,chunk_rows=128,snapshot=None,save_snapshot=None,snapshot_every=100):
    m=require_mask(mask);K=integer(K,'K');initial=require_map(initial,m,K);pairs=sorted(maps,key=lambda x:x[0]);ids=[integer(i,'realization ID') for i,_ in pairs];B=len(pairs)
    if any(i<1 for i in ids):raise IntegrityError('Invalid ensemble member ID')
    if len(ids)!=len(set(ids)):raise IntegrityError('Duplicate ensemble member')
    if not B:return None
    if save_snapshot is not None and count_path is None:raise IntegrityError('Snapshot requires disk-backed counts')
    counter=EnsembleCounter(m,K,B,path=count_path,chunk_rows=chunk_rows)
    try:
        if snapshot is not None:
            saved_ids, saved_path=snapshot
            if list(saved_ids)!=ids[:len(saved_ids)] or not saved_ids:raise IntegrityError('Snapshot is not a prefix of matching members')
            old=np.load(saved_path,mmap_mode='r',allow_pickle=False)
            try:
                if old.shape!=counter.counts.shape or old.dtype!=counter.counts.dtype:raise IntegrityError('Snapshot count schema differs')
                for r in range(0,m.shape[0],counter.chunk_rows):counter.counts[:,r:r+counter.chunk_rows]=old[:,r:r+counter.chunk_rows]
                counter.ids=list(saved_ids);counter.verify()
            finally:old._mmap.close()
        if type(snapshot_every) is not int or snapshot_every<1:raise IntegrityError('Invalid snapshot interval')
        for b,a in pairs[len(counter.ids):]:
            counter.add(b,a)
            if save_snapshot is not None and (len(counter.ids)%snapshot_every==0 or len(counter.ids)==B):
                counter.verify();save_snapshot(tuple(counter.ids),count_path)
        counter.verify()
        return _products_from_counts(pairs,initial,m,K,phase,year,counter.counts,product_dir=product_dir,chunk_rows=chunk_rows)
    except BaseException:
        if isinstance(counter.counts,np.memmap):counter.counts._mmap.close()
        raise


def _dense_products_reference(pairs,initial,m,K,phase,year,C):
    """Private derivation from counts built by the exact accumulator."""
    ids=[int(i) for i,_ in pairs];B=len(ids);N=int(m.sum())
    p=C.astype(float)/B;p[:,~m]=np.nan;mode=np.full(m.shape,-1,dtype=np.int64);pf=np.flatnonzero(m);flat=C.reshape(K,-1)
    for i in pf:mode.ravel()[i]=modal_tie(phase,year,int(i),np.flatnonzero(flat[:,i]==flat[:,i].max()))
    modal=np.full(m.shape,np.nan);modal[m]=p[:,m].max(0);entropy=np.full(m.shape,np.nan);probs=p[:,m]
    with np.errstate(divide='ignore',invalid='ignore'):H=-np.where(probs>0,probs*np.log(probs),0).sum(0)
    entropy[m]=H/np.log(K) if K>1 else 0;change=np.full(m.shape,np.nan);change[m]=(B-flat[initial[m],pf].astype(np.float64))/B;margin=np.full(m.shape,np.nan)
    if K>1:
        x=np.sort(flat[:,pf],axis=0).astype(np.float64);margin[m]=(x[-1]-x[-2])/B
    scores=[sum(map(int,flat[a[m],pf])) for _,a in pairs];best=max(scores);medoid=min(i for i,s in zip(ids,scores) if s==best);risk=1-best/(N*B);modal_risk=float(np.mean(1-modal[m]));upper=float(np.mean(1-(probs*probs).sum(0)))
    if modal_risk>risk+1e-12 or risk>upper+1e-12:raise IntegrityError('Medoid risk bounds violated')
    # Expected endpoint transitions from the empirical class counts, not CTMC paths.
    trans=np.stack([C[:,m&(initial==i)].sum(1,dtype=np.uint64) for i in range(K)]).astype(np.float64)/B
    mean_actual=trans.sum(0)/N;mode_counts=np.bincount(mode[m],minlength=K);qd=float(abs(mode_counts/N-mean_actual).sum()/2)
    if qd>modal_risk+1e-12 or not np.allclose(trans.sum(1),np.bincount(initial[m],minlength=K),rtol=0,atol=1e-8):raise IntegrityError('Modal/transition conservation')
    if np.any(change[m]+1e-12<1-modal[m]) or np.any(H+1e-12<-np.log(modal[m])):raise IntegrityError('Uncertainty bounds')
    h=np.zeros_like(H);c=change[m];interior=(c>0)&(c<1);h[interior]=-c[interior]*np.log(c[interior])-(1-c[interior])*np.log1p(-c[interior]);dest=np.maximum(H-h,0)
    if np.any(H-h < -1e-12):raise IntegrityError('Entropy decomposition')
    return dict(expected_transition_counts=trans.tolist(),expected_change_fraction=float(c.mean()),mean_entropy_nats=float(H.mean()),mean_change_entropy_nats=float(h.mean()),mean_weighted_destination_entropy_nats=float(dest.mean()),modal_quantity_disagreement=qd,medoid_minus_modal_risk=risk-modal_risk,ids=ids,B=B,counts=C,probabilities=p,mode=mode,modal_probability=modal,entropy=entropy,change_probability=change,modal_margin=margin,medoid_id=medoid,modal_risk=modal_risk,medoid_risk=risk,medoid_ties=scores.count(best),mcse_max=.5/np.sqrt(B))


def _products_from_counts(pairs,initial,m,K,phase,year,C,*,product_dir=None,chunk_rows=128):
    """Row-segmented exact counts, deterministic ties, bounded Float64 scratch.

    Output rasters optionally backed by .npy files; caller owns their lifetime.
    Summary reductions use canonical row order and may differ from dense by roundoff.
    """
    from pathlib import Path
    import math
    chunk_rows=integer(chunk_rows,'chunk rows')
    if chunk_rows<1:raise IntegrityError('Invalid chunk size')
    ids=[int(i) for i,_ in pairs];B=len(ids);N=int(m.sum());cols=m.shape[1]
    def allocate(name,shape,dtype):
        if product_dir is None:return np.empty(shape,dtype=dtype)
        root=Path(product_dir);root.mkdir(parents=True,exist_ok=True);path=root/(name+'.npy')
        if path.exists():raise IntegrityError('Product file exists')
        return np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
    p=allocate('probabilities',C.shape,np.float64);mode=allocate('mode',m.shape,np.int64)
    modal,entropy,change,margin=[allocate(name,m.shape,np.float64) for name in ('modal_probability','entropy','change_probability','modal_margin')]
    trans=np.zeros((K,K),np.uint64);mode_counts=np.zeros(K,np.int64);origin=np.zeros(K,np.int64)
    scores=[0]*B;reductions=[[] for _ in range(6)]
    for r in range(0,m.shape[0],chunk_rows):
        sl=slice(r,r+chunk_rows);v=m[sl];x=C[:,sl];loc=np.flatnonzero(v);z=x[:,v];a0=initial[sl][v]
        p[:,sl]=np.nan;mode[sl]=-1
        for out in (modal,entropy,change,margin):out[sl]=np.nan
        if not len(loc):continue
        probs=z.astype(np.float64)/B;p[:,sl][:,v]=probs
        maxima=z.max(0);winner=z.argmax(0).astype(np.int64)
        for j in np.flatnonzero((z==maxima).sum(0)>1):winner[j]=modal_tie(phase,year,r*cols+int(loc[j]),np.flatnonzero(z[:,j]==maxima[j]))
        mode[sl][v]=winner;mp=maxima.astype(np.float64)/B;modal[sl][v]=mp
        with np.errstate(divide='ignore',invalid='ignore'):H=-np.where(probs>0,probs*np.log(probs),0).sum(0)
        entropy[sl][v]=H/np.log(K) if K>1 else 0
        c=(B-z[a0,np.arange(len(loc))].astype(np.float64))/B;change[sl][v]=c
        if K>1:
            top=np.partition(z,K-2,axis=0)[-2:].astype(np.float64);margin[sl][v]=(top[1]-top[0])/B
        h=np.zeros_like(H);inner=(c>0)&(c<1);h[inner]=-c[inner]*np.log(c[inner])-(1-c[inner])*np.log1p(-c[inner]);dest=np.maximum(H-h,0)
        if np.any(c+1e-12<1-mp) or np.any(H+1e-12<-np.log(mp)) or np.any(H-h < -1e-12):raise IntegrityError('Uncertainty bounds or entropy decomposition')
        for acc,values in zip(reductions,(1-mp,1-(probs*probs).sum(0),c,H,h,dest)):acc.append(float(values.sum()))
        mode_counts+=np.bincount(winner,minlength=K);origin+=np.bincount(a0,minlength=K)
        if N*B>np.iinfo(np.uint64).max:raise IntegrityError('Expected transition count exceeds UInt64')
        for i in range(K):trans[i]+=z[:,a0==i].sum(1,dtype=np.uint64)
        for j,(_,a) in enumerate(pairs):
            chosen=z[np.asarray(a)[sl][v],np.arange(len(loc))]
            scores[j]+=int(chosen.sum(dtype=np.uint64))
    modal_risk,upper,change_mean,Hmean,hmean,dmean=[math.fsum(x)/N for x in reductions]
    best=max(scores);medoid=min(i for i,s in zip(ids,scores) if s==best);risk=1-best/(N*B)
    if modal_risk>risk+1e-12 or risk>upper+1e-12:raise IntegrityError('Medoid risk bounds violated')
    trans=trans.astype(np.float64)/B;qd=float(abs(mode_counts/N-trans.sum(0)/N).sum()/2)
    if qd>modal_risk+1e-12 or not np.allclose(trans.sum(1),origin,rtol=0,atol=1e-8):raise IntegrityError('Modal/transition conservation')
    for a in (p,mode,modal,entropy,change,margin):
        if isinstance(a,np.memmap):a.flush()
    return dict(expected_transition_counts=trans.tolist(),expected_change_fraction=change_mean,mean_entropy_nats=Hmean,mean_change_entropy_nats=hmean,mean_weighted_destination_entropy_nats=dmean,modal_quantity_disagreement=qd,medoid_minus_modal_risk=risk-modal_risk,ids=ids,B=B,counts=C,probabilities=p,mode=mode,modal_probability=modal,entropy=entropy,change_probability=change,modal_margin=margin,medoid_id=medoid,modal_risk=modal_risk,medoid_risk=risk,medoid_ties=scores.count(best),mcse_max=.5/np.sqrt(B))


def summarize(result,v,year,*,count_path=None,product_dir=None,snapshot=None,save_snapshot=None):
    if result.phase_digest!=v.metadata['phase_input_digest'] or result.phase!=v.phase or tuple(result.class_codes)!=v.classes.codes or not result.validity(year)['complete']:raise IntegrityError('Requires complete matching horizon')
    validity=result.validity(year);rows=sorted((r for r in result.members if r.year==year),key=lambda r:r.realization);maps=[(r.realization,r.map) for r in rows if r.status.valid_map];K=v.classes.size;m=require_mask(v.domains.simulation_mask);N=v.domains.n_sim
    initial=require_map(v.initial_lulc,m,K)
    if N!=int(m.sum()):raise IntegrityError('Simulation domain count mismatch')
    prod=spatial_products(maps,initial,m,K,Phase[v.phase.upper()],year,count_path=count_path,product_dir=product_dir,snapshot=snapshot,save_snapshot=save_snapshot)
    base=next(x['fractions'] for x in result.base['projections'] if x['year']==year)
    quantities,sets=quantity_products(rows,base,initial,m,K,v.domains.grid.cell_area_m2,prod)
    counts=validity['counts'];ratio=lambda a,b:counts[a]/counts[b] if counts[b] else None
    validity['proportions']={'B_G_over_B':counts['G']/validity['planned'] if validity['planned'] else None,'B_F_over_B_T':ratio('F','T'),'B_L_over_B_F':ratio('L','F'),'B_L_over_B':counts['L']/validity['planned'] if validity['planned'] else None,'B_E_over_B_L':ratio('E','L'),'B_E_over_B':counts['E']/validity['planned'] if validity['planned'] else None}
    stats=[dict(code=c,ctmc=distribution([x[k] for x in sets['ctmc']]),flus=distribution([x[k] for x in sets['flus']]),target_given_L=distribution([x[k] for x in sets['target_given_L']])) for k,c in enumerate(v.classes.codes)]
    for c,row in zip(v.classes.codes,quantities['classes']):row['code']=c
    from .selection import selection_products
    selection=selection_products(quantities['per_id'],validity,prod,m,v.classes.codes)
    return dict(validity=validity,spatial=prod,classes=stats,decomposition=quantities['decomposition'],quantities=quantities,selection=selection)
