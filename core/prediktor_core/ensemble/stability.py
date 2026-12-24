"""Monte Carlo diagnostics on planned ID prefixes, not completion order."""
import numpy as np
from tempfile import TemporaryDirectory
from pathlib import Path
from .products import EnsembleCounter,_products_from_counts,distribution
from .quantities import fractions
from prediktor_core.rng.streams import Phase
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.types import integer
from prediktor_core.flus import require_mask,require_map


def matching_horizon(result,v,year):
    if (result.phase_digest!=v.metadata['phase_input_digest'] or result.phase!=v.phase
        or tuple(result.class_codes)!=v.classes.codes or not result.validity(year)['complete']):
        raise IntegrityError('Complete matching horizon required')
    return sorted((r for r in result.members if r.year==year),key=lambda r:r.realization)


def _stats(x):
    return {'mean':float(x.mean()),'median':float(np.median(x)), 'p95':float(np.quantile(x,.95)), 'max':float(x.max())}


def prefix_stability(result,v,year,prefixes,*,count_path=None):
    if count_path is None:return _prefix_stability(result,v,year,prefixes,count_path=None,work=None)
    with TemporaryDirectory(dir=Path(count_path).parent,prefix='prefix-products-') as d:
        return _prefix_stability(result,v,year,prefixes,count_path=count_path,work=Path(d))


def _prefix_stability(result,v,year,prefixes,*,count_path,work):
    rows=matching_horizon(result,v,year);prev=None;out=[];m=require_mask(v.domains.simulation_mask);K=v.classes.size
    initial=require_map(v.initial_lulc,m,K);N=int(m.sum())
    planned=sorted(integer(i,'planned ID') for i in result.planned_ids)
    if planned!=list(range(1,len(planned)+1)):raise IntegrityError('Expected contiguous planned IDs from 1')
    ps=[integer(n,'prefix') for n in prefixes]
    if any(n<=0 for n in ps) or any(a>=b for a,b in zip(ps,ps[1:])):raise IntegrityError('Prefixes must be positive and increasing')
    prev_q=0;counter=EnsembleCounter(m,K,max(1,len(planned)),path=count_path);added=0
    for n in ps:
        if n>len(planned):continue
        L=[(r.realization,require_map(r.map,m,K,preserve_storage=True)) for r in rows if r.realization<=n and r.status.valid_map]
        Q=[fractions(r.fractions,K) for r in rows if r.realization<=n and r.fractions is not None]
        for b,a in L[added:]:counter.add(b,a)
        added=len(L);counter.verify()
        p=_products_from_counts(L,initial,m,K,Phase[v.phase.upper()],year,counter.counts,product_dir=None if work is None else work/str(n)) if L else None
        actual=[np.bincount(a[m],minlength=K)/N for _,a in L]
        row={'prefix':n,'B_Q':len(Q),'B_L':len(L),'new_valid_Q':len(Q)-prev_q,'new_valid_L':len(L)-(0 if prev is None else prev['B']), 'TV':None,'mode_disagreement':None,'mode_disagreement_change_union':None,'change_probability_abs_delta':None,'entropy_abs_delta':None,'modal_margin':None,'tie_fraction':None,'class_probability_mcse':None,'max_mcse':None if p is None else p['mcse_max'], 'quantities':[{'code':code,'ctmc':distribution([a[k] for a in Q]),'flus':distribution([a[k] for a in actual])} for k,code in enumerate(v.classes.codes)]}
        if p is not None:
            row['class_probability_mcse']=[]
            for k,code in enumerate(v.classes.codes):
                probs=p['probabilities'][k,m];mc=np.sqrt(probs*(1-probs)/p['B']);row['class_probability_mcse'].append({'code':code,**_stats(mc)})
            if K>1:
                margin=p['modal_margin'][m];row['modal_margin']=_stats(margin);row['tie_fraction']=float(np.mean(margin==0))
            else:row['tie_fraction']=0.
        if p is not None and prev is not None and p['B']>prev['B']:
            n1,n2=prev['B'],p['B']
            if n1*n2>np.iinfo(np.int64).max//2:raise IntegrityError('Prefix TV integer range exceeded')
            tv=np.empty(N,np.float64);offset=0
            for r in range(0,m.shape[0],128):
                sl=slice(r,r+128);mask=m[sl];c1=prev['counts'][:,sl][:,mask].astype(np.int64);c2=p['counts'][:,sl][:,mask].astype(np.int64);z=np.abs(n1*c2-n2*c1).sum(0,dtype=np.int64)/(2*n1*n2);tv[offset:offset+len(z)]=z;offset+=len(z)
            bound=(n2-n1)/n2
            change=np.abs(p['change_probability'][m]-prev['change_probability'][m]);ent=np.abs(p['entropy'][m]-prev['entropy'][m]);diff=p['mode'][m]!=prev['mode'][m];union=(p['mode'][m]!=initial[m])|(prev['mode'][m]!=initial[m])
            if tv.max()>bound+1e-12 or np.any(change>tv+1e-12):raise IntegrityError('Prefix TV bound failed')
            row.update(TV={**_stats(tv),'bound':bound},mode_disagreement=float(diff.mean()),mode_disagreement_change_union=float(diff[union].mean()) if union.any() else None,change_probability_abs_delta=_stats(change),entropy_abs_delta=_stats(ent))
        out.append(row)
        # The next prefix mutates the accumulator; preserve the preceding exact counts.
        if prev is not None and work is not None:
            for a in prev.values():
                if isinstance(a,np.memmap):a._mmap.close()
            import shutil
            shutil.rmtree(work/str(prev['prefix']))
        if p is not None:
            if work is None:p['counts']=p['counts'].copy()
            else:
                saved=np.lib.format.open_memmap(work/str(n)/'prev_counts.npy',mode='w+',dtype=counter.counts.dtype,shape=counter.counts.shape)
                for r in range(0,m.shape[0],128):saved[:,r:r+128]=counter.counts[:,r:r+128]
                saved.flush();p['counts']=saved;p['prefix']=n
        prev=p;prev_q=len(Q)
    if work is not None:
        if prev is not None:
            for a in prev.values():
                if isinstance(a,np.memmap):a._mmap.close()
        counter.counts._mmap.close()
    return out
