"""Stable nominal IDs and exact preflight task counts. Uses only calibration Samples and spatial folds.
"""
import numpy as np
from prediktor_core.random_forest.m12_screening import GRID,STAGES,SAMPLING_SEED
from prediktor_core.random_forest.m12_sampling import sample_order
from prediktor_core.random_forest.training import Encoder
from prediktor_core.inputs.identity import configuration_digest

def preflight(samples,folds,groups,stages=STAGES,boundary=None):
    if boundary is None:boundary=lambda:None
    groups=np.asarray(groups); rows=np.arange(len(samples.y))
    if len(folds)!=5 or groups.shape!=rows.shape or not np.array_equal(np.sort(np.concatenate([b for a,b in folds])),rows):raise ValueError('Invalid OOF partition')
    widths=[[] for _ in stages]
    for i,(a,b) in enumerate(folds):
        if not len(a) or not len(b) or not np.array_equal(np.sort(np.r_[a,b]),rows) or np.intersect1d(groups[a],groups[b]).size or np.intersect1d(samples.cell[a],samples.cell[b]).size:raise ValueError('Invalid or leaking fold')
        boundary()
        draw=sample_order(samples.cell[a],samples.years[a],samples.y[a],groups[a],np.random.SeedSequence([SAMPLING_SEED,i]))
        for k,(frac,nt,keep) in enumerate(stages):
            idx,_=draw(frac); tr=a[idx];widths[k].append(Encoder.fit([x[tr] for x in samples.columns],samples.kinds).width)
    reps={};aliases={}
    for cid,(d,alpha,leaf) in enumerate(GRID,1):
        sig=(d,leaf,tuple(max(1,int(np.floor(alpha*w))) for row in widths for w in row));aliases[str(cid)]=reps.setdefault(sig,cid)
    n=len(reps);counts=[]
    for frac,trees,keep in stages:
        counts.append(n*len(folds));n=min(n,keep)
    result=dict(protocol='m12-equivalence-preflight-v1',widths=widths,nominal_grid=[list(x) for x in GRID],aliases=aliases,representatives=sorted(reps.values()),stages=[list(x) for x in stages],stage_tasks=counts,planned_tasks=sum(counts),sampling_seed=SAMPLING_SEED)
    return {**result,'plan_digest':configuration_digest(result)}
