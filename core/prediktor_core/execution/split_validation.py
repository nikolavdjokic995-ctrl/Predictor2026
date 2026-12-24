"""Post-terminal evaluator for experimental I4-I6. No legacy controller changes."""
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.statuses import RunStatus
from prediktor_core.rng.streams import Phase
from prediktor_core.inputs.verification import evaluation_inputs
from prediktor_core.flus.endpoint import actual
from prediktor_core.bootstrap.blocks import from_verified
from prediktor_core.flus.contracts import require_map
from prediktor_core.flus.endpoint_lp import support_mask
from prediktor_core.execution.lifecycle import artifact_path
from prediktor_core.validation.spatial import evaluate

def evaluate_split(config,verified,split,adaptive=None,*,lags=(1,2,4,8)):
    l=split.life.ledger
    if (split.life.state not in (RunStatus.COMPLETED,RunStatus.COMPLETED_WITH_WARNINGS) or split.runner.phase!=Phase.VALIDATION or verified.phase!='validation' or tuple(verified.targets)!=split.years or len(split.years)!=1 or split.base!=verified.origin):raise IntegrityError('Require completed matching validation run before opening holdout')
    year=split.years[0];d=split.domains[year]
    if d.registry!=verified.classes or not np.array_equal(d.initial,verified.initial_lulc) or not np.array_equal(d.mask,verified.domains.simulation_mask):raise IntegrityError('Validation input mismatch')
    if from_verified(verified,split.runner.table.side).digest!=split.runner.table.digest:raise IntegrityError('Calibration block table differs from verified historical data')
    audit=l.audit()
    if audit['damaged'] or audit['task_errors'] or audit['sqlite_integrity']!=['ok'] or audit['foreign_key_violations']:raise IntegrityError('Validation audit failed')
    sel=l.confirmed(split.task('split_selection'))
    if sel is None:raise IntegrityError('No frozen selection')
    ids=list(sel.metadata['selected']);scope='frozen uniform subset';stop=None
    if adaptive is not None:
        if adaptive.split is not split:raise IntegrityError('Adaptive run mismatch')
        stop=next((v.metadata for n in adaptive.looks or (0,) if (v:=adaptive._get(adaptive.task('adaptive_look',n))) is not None and v.metadata['status']!='CONTINUE'),None)
        if stop is None:raise IntegrityError('No adaptive terminal decision')
        ids=list(stop['ids']);scope='adaptive prefix, conditional on stopping rule'
        if ids!=adaptive.spec['order'][:len(ids)]:raise IntegrityError('Adaptive prefix mismatch')
    rec=split.records();paths=[];support=support_mask(d.initial,d.mask,d.allowed,d.suitability)
    for b in ids:
        v=l.confirmed(split.spatial_task(b,year))
        if v is None or v.metadata['status']!='EXACT_CONVERGENCE':raise IntegrityError('Missing exact member')
        path=artifact_path(l,v,'map.npy');a=require_map(np.load(path,allow_pickle=False),d.mask,d.registry.size);q=np.asarray(rec[b]['horizons'][str(year)]['quotas'])
        if not support.reshape(d.registry.size,-1)[a[d.mask],np.flatnonzero(d.mask)].all() or not np.array_equal(actual(d.initial,a,d.registry.size,d.mask),q):raise IntegrityError('Stored map violates quota')
        paths.append(path)
    # Holdout is first opened here. Union class axis is evaluation-only.
    obs,m,union=evaluation_inputs(config,verified);mapping=np.searchsorted(union.codes,d.registry.codes)
    def encode(a):
        out=np.full(m.shape,-1,np.int64);out[m]=mapping[a[m]];return out
    if not m.any():return {'status':'EMPTY_EVALUATION_DOMAIN','year':year,'ids':ids}
    result=evaluate(encode(d.initial),union.encode(obs.values,m),m,((b,encode(np.load(path,allow_pickle=False))) for b,path in zip(ids,paths)),union.size,lags=lags,expected_ids=ids)
    comparable=bool(np.array_equal(m,d.mask));quantities=None
    if comparable:
        observed=np.asarray(result['observed_transition'],float);where=np.ix_(mapping,mapping);groups={'all_valid_projection':[], 'common_feasible':[], 'selected_integer':[]};common=set(sel.metadata['eligible'])
        for b in split.ids:
            row=rec[b]['horizons'][str(year)]
            for group,source in [('all_valid_projection','expected'),('common_feasible','expected'),('selected_integer','quotas')]:
                if row[source] is None or (group=='common_feasible' and b not in common) or (group=='selected_integer' and b not in ids):continue
                q=np.zeros_like(observed);q[where]=row[source];groups[group].append(q)
        quantities={}
        for group,rows in groups.items():
            if not rows:quantities[group]=None;continue
            a=np.asarray(rows);mu=a.mean(0);quantities[group]={'n':len(a),'mean_endpoint_counts':mu.tolist(),'mean_transition_error_cells':float(np.abs(mu-observed).sum()/2),'mean_quantity_error_cells':float(np.abs(mu.sum(0)-observed.sum(0)).sum()/2),'average_member_transition_error_cells':float(np.abs(a-observed).sum((1,2)).mean()/2)}
    return {**result,'year':year,'classes':list(union.codes),'observed_only_codes':sorted(set(union.codes)-set(d.registry.codes)),'coverage':float(m.sum()/d.n),'scope':scope,'adaptive_stop':None if stop is None else stop['status'],'planned_quantity_count':len(split.ids),'eligible_count':len(sel.metadata['eligible']),'quantity_full_domain_comparable':comparable,'quantity_errors':quantities,'quantity_summary_class_codes':list(d.registry.codes),'quantity_summary':split.report(),'observed_identity':obs.metadata(),'provenance_limit':'CTMC block table reconstructed from verified history; RF training derivation and constraint provenance still require controller binding.'}
