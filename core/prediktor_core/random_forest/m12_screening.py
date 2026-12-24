"""Opt-in M1.2 screening candidate, no temporal holdout used for selection.
The final three candidates use 200 trees on all training rows. The v2 protocol
binds the exact equivalence plan to durable screening identities.
"""
from itertools import product
from pathlib import Path
import json, os, time, math
import numpy as np
import sklearn
from prediktor_core import __version__
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.rng.streams import StreamKey,Mechanism
from .training import RFParameters,Encoder,_new_forest,probabilities,brier,_bytes_digest
from .m12_sampling import sample_order
GRID=tuple(product((10,20,30),(.3,.5,.7),(1,5,10,30)))
STAGES=((.05,32,12),(.20,64,6),(.50,100,3),(1.,200,1))
SAMPLING_SEED=12062027
DURABLE_PROTOCOL="m12-screen-ledger-v2-dedup"

def protocol_identity():
    return dict(protocol=DURABLE_PROTOCOL,grid=[list(x) for x in GRID],stages=[list(x) for x in STAGES],sampling_seed=SAMPLING_SEED,min_class=20,min_transition=10,final_encoding="sparse",final_trees=200,equivalence="all-fold-level-widths-v1",representative="lowest-nominal-id")

def select(s,folds,groups,*,workers=1,journal=None,on_checkpoint=None, durable_fold=None, boundary=None, on_plan=None):
    if durable_fold is not None and journal is not None:raise ValueError("Choose one checkpoint authority")
    if boundary is None:boundary=lambda:None
    if len(folds)!=5 or len(groups)!=len(s.y) or workers<1: raise ValueError('Five spatial folds required')
    rows=np.arange(len(s.y)); groups=np.asarray(groups)
    if not np.array_equal(np.sort(np.concatenate([b for a,b in folds])),rows): raise ValueError('Invalid OOF partition')
    for a,b in folds:
        if not len(a) or not len(b) or not np.array_equal(np.sort(np.concatenate((a,b))),rows) or np.intersect1d(groups[a],groups[b]).size or np.intersect1d(s.cell[a],s.cell[b]).size: raise ValueError('Invalid or leaking fold')
    from .m12_preflight import preflight
    boundary()
    plan=preflight(s,folds,groups,boundary=boundary)
    if on_plan is not None:on_plan(plan)
    identity=configuration_digest(dict(protocol=DURABLE_PROTOCOL if durable_fold is not None else 'm12-screen-v2-dedup',core=__version__,sklearn=sklearn.__version__,numpy=np.__version__,workers=workers,phase=int(s.phase),ids=s.ids,kinds=s.kinds,classes=s.class_codes,y=_bytes_digest(s.y),cell=_bytes_digest(s.cell),years=_bytes_digest(s.years),columns=[_bytes_digest(c) for c in s.columns],groups=_bytes_digest(groups),folds=[[_bytes_digest(a),_bytes_digest(b)] for a,b in folds],grid=GRID,stages=STAGES,seed=SAMPLING_SEED,plan=plan['plan_digest']))
    path=None if journal is None else Path(journal)
    state={'identity':identity,'records':[],'stages':[],'status':'IN_PROGRESS','plan':plan}
    if path is not None and path.exists():
        loaded=json.loads(path.read_text());checksum=loaded.pop('checksum',None)
        if checksum!=configuration_digest(loaded) or loaded['identity']!=identity: raise ValueError('Checkpoint integrity or identity mismatch')
        state=loaded
    def save():
        if path is not None:
            path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
            tmp.write_text(json.dumps({**state,'checksum':configuration_digest(state)},allow_nan=False));os.replace(tmp,path)
        if on_checkpoint is not None: on_checkpoint(len(state['records']))
    done={(r['stage'],r['fold'],r['candidate']):r for r in state['records']}
    if len(done)!=len(state['records']): raise ValueError('Duplicate checkpoint records')
    candidates=list(plan['representatives']);expected=set();stage_results=[]
    K=len(s.class_codes)
    for level,(frac,nt,keep) in enumerate(STAGES,1):
        for i,(a,b) in enumerate(folds,1):
            keys=[(level,i,c) for c in candidates];expected.update(keys)
            if all(key in done for key in keys): continue
            boundary()
            draw=sample_order(s.cell[a],s.years[a],s.y[a],groups[a],np.random.SeedSequence([SAMPLING_SEED,i-1]));idx,cov=draw(frac);tr=a[idx]
            cols=[x[tr] for x in s.columns];enc=Encoder.fit(cols,s.kinds);
            if enc.width!=plan['widths'][level-1][i-1]:raise ValueError('Preflight encoder width mismatch')
            X=enc.transform(cols,training=True);T=enc.transform([x[b] for x in s.columns]);seed=StreamKey(s.phase,Mechanism.RF_TRAIN,extra=(i,)).seed32()
            # Conservative bounded dense path; otherwise use native sparse.
            if (durable_fold is None or frac<1) and X.shape[0]*X.shape[1]*4<=64*1024**2: X=X.toarray(order='F')
            for key in keys:
                if key in done:continue
                boundary()
                cid=key[2];d,alpha,leaf=GRID[cid-1];p=RFParameters(200,d,alpha,2*leaf,leaf);start=time.perf_counter()
                def compute():
                    model=_new_forest(X,p,seed,workers,n_estimators=nt).fit(X,s.y[tr]).set_params(n_jobs=1);pr=probabilities(model,T,K)
                    return dict(stage=level,fold=i,candidate=cid,trees=nt,brier=brier(s.y[b],pr),test_rows=len(b),train_rows=len(tr),train_locations=cov['locations'],total_locations=cov['total_locations'],training_class_counts=np.bincount(s.y[tr],minlength=K).tolist(),seconds=time.perf_counter()-start,probability_hash=_bytes_digest(pr)[2])
                r=compute() if durable_fold is None else durable_fold(identity,level,i,cid,compute)
                if (r['stage'],r['fold'],r['candidate'])!=key:raise ValueError('Invalid screening unit identity')
                state['records'].append(r);done[key]=r;save()
            del X,T
        scores=[]
        for c in candidates:
            rs=[done[level,i,c] for i in range(1,6)]
            for i,r in enumerate(rs,1):
                if r['test_rows']!=len(folds[i-1][1]) or r['trees']!=nt or not math.isfinite(r['brier']) or not 0<=r['brier']<=2:raise ValueError('Invalid checkpoint score')
            scores.append([sum(r['brier']*r['test_rows'] for r in rs)/sum(r['test_rows'] for r in rs),c])
        scores.sort();candidates=[c for _,c in scores[:keep]];stage_results.append(dict(stage=level,scores=scores,promoted=candidates));state['stages']=stage_results;save()
    if set(done)!=expected:raise ValueError('Unexpected checkpoint records')
    d,alpha,leaf=GRID[candidates[0]-1];state['status']='COMPLETE';state['selected']=dict(candidate=candidates[0],brier=stage_results[-1]['scores'][0][0]);save()
    return RFParameters(200,d,alpha,2*leaf,leaf),state
