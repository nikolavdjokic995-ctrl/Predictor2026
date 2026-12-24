"""Independent temporal evaluation; holdout is opened after exact terminal membership checks."""
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.inputs.verification import evaluation_inputs
from prediktor_core.ensemble.products import summarize,distribution
from prediktor_core.flus import require_map
from prediktor_core.flus.contracts import require_quotas
from prediktor_core.common.statuses import RealizationStatus as RS
from prediktor_core.rng.streams import Phase
from .metrics import map_metrics,probability_metrics


def _verify(v,result):
    if v.phase!='validation' or result.phase!='validation' or result.phase_digest!=v.metadata['phase_input_digest'] or not result.complete or tuple(result.years)!=tuple(v.targets) or len(v.targets)!=1 or tuple(result.class_codes)!=v.classes.codes:raise IntegrityError('Requires complete matching validation ensemble before opening holdout')
    ids=tuple(result.planned_ids);year=v.targets[0]
    if not ids or ids!=tuple(range(1,len(ids)+1)) or len(ids)!=result.profile.ensemble_size:raise IntegrityError('Invalid planned validation IDs')
    if len(result.members)!=len(ids) or {r.realization for r in result.members}!=set(ids) or any(r.year!=year or not r.status.terminal for r in result.members):raise IntegrityError('Validation members not terminal or mismatched')
    if len(result.bootstraps)!=len(ids) or {r.realization for r in result.bootstraps}!=set(ids):raise IntegrityError('Incomplete bootstrap axis')
    records={r.realization:r for r in result.bootstraps};K=v.classes.size;m=v.domains.simulation_mask;N=v.domains.n_sim
    for member in result.members:
        b=records[member.realization]
        if b.phase!=Phase.VALIDATION or b.pilot or b.experiment!=result.experiment or len(b.horizons)!=1 or b.horizons[0].horizon!=year-v.origin:raise IntegrityError('Validation bootstrap provenance mismatch')
        h=b.horizons[0];p=h.projection
        if (p is not None)!=(h.status=='VALID_PROJECTION') or (p is not None and (not b.fit.valid or p.horizon!=h.horizon)):raise IntegrityError('Incompatible bootstrap projection')
        if (p is None)!=(member.fractions is None) or (p is not None and not np.array_equal(member.fractions,p.fractions)):raise IntegrityError('Member and bootstrap fractions differ')
        if p is not None and (p.fractions.shape!=(K,) or not np.isfinite(p.fractions).all() or np.any(p.fractions<0) or abs(p.fractions.sum()-1)>1e-10):raise IntegrityError('Invalid projected class fractions')
        if member.quotas is not None:
            q=require_quotas(member.quotas,N)
            if q.shape!=(K,) or p is None:raise IntegrityError('Invalid quota axis')
        if member.status.valid_map:
            if member.quotas is None or member.result is None or member.result.status!=member.status:raise IntegrityError('Valid member without matching FLUS result')
            a=require_map(member.map,m,K);counts=np.bincount(a[m],minlength=K);E=sum(abs(int(x)-int(y)) for x,y in zip(counts,q))//2
            if not np.array_equal(counts,member.result.counts) or not np.array_equal(q,member.result.quotas) or E!=member.result.final_error or (E==0)!=(member.status==RS.EXACT_CONVERGENCE):raise IntegrityError('Map and recorded FLUS quantities differ')
        elif member.map is not None:raise IntegrityError('Invalid member contains map')
    return year


def _metric_summary(rows,codes):
    keys=('OA','kappa','macro_F1','TD','QD','AD','max_OA')
    out={k:distribution([r[k] for r in rows if r[k] is not None]) for k in keys}
    out['change']={k:distribution([r['change'][k] for r in rows if r['change'][k] is not None]) for k in ('FoM','precision','recall','F1','destination_accuracy','delta_OA_persistence')}
    out['classes']=[{'code':c,**{k:distribution([r['classes'][i][k] for r in rows if r['classes'][i][k] is not None]) for k in ('precision','recall','F1','q','d','signed_error')}} for i,c in enumerate(codes)]
    return out


def _quantities(v,result,year,initial,observed,m,mapping,codes,rows,modal,persistence):
    N=int(m.sum());K=len(codes);full=N==v.domains.n_sim
    if not N:return {'status':'EMPTY_EVALUATION_DOMAIN','ctmc_comparable':False,'classes':[],'per_id':[]}
    obs=np.bincount(observed[m],minlength=K)/N;pers=np.bincount(initial[m],minlength=K)/N
    def quantities(a):
        d=a-obs;return {'fractions':a.tolist(),'signed_error':d.tolist(),'absolute_error':abs(d).tolist(),'QD':float(abs(d).sum()/2)}
    def pad(a):
        x=np.zeros(K);x[mapping]=a;return x
    # Recount every map on common evaluation mask; no global CTMC vs partial domain comparison.
    actual=[np.array([c['predicted'] for c in r['classes']])/N for r in rows];modal_q=None if modal is None else quantities(np.array([c['predicted'] for c in modal['classes']])/N)
    base=None;per=[];Q=[];T=[];by_id={r['realization']:a for r,a in zip(rows,actual)}
    if full:
        p=next(x for x in result.base['projections'] if x['year']==year)
        if p['fractions'] is not None:base=quantities(pad(p['fractions']));base['improvement_over_persistence']=persistence['QD']-base['QD']
    for member in sorted(result.members,key=lambda r:r.realization):
        row={'realization':member.realization,'actual':quantities(by_id[member.realization]) if member.realization in by_id else None,'ctmc':None,'target':None}
        if full and member.fractions is not None:row['ctmc']=quantities(pad(member.fractions));Q.append(row['ctmc']['fractions'])
        if full and member.quotas is not None:
            row['target']=quantities(pad(member.quotas/N));T.append(row['target']['fractions'])
            rounding=float(abs(np.asarray(row['target']['fractions'])-row['ctmc']['fractions']).sum()/2)
            if abs(row['target']['QD']-row['ctmc']['QD'])>rounding+1e-12:raise IntegrityError('CTMC target QD bound failed')
            if row['actual'] is not None and abs(row['actual']['QD']-row['target']['QD'])>member.result.final_error/N+1e-12:raise IntegrityError('Actual target QD bound failed')
        per.append(row)
    def intervals(a,k):
        d=distribution([x[k] for x in a]);lo,hi=d['lower'],d['upper'];o=float(obs[k]);return {**d,'covers_observed':None if lo is None else lo<=o<=hi,'distance_outside':None if lo is None else max(lo-o,o-hi,0.)}
    classes=[{'code':c,'observed_fraction':float(obs[k]),'persistence_fraction':float(pers[k]),'flus':intervals(actual,k),'ctmc':intervals(Q,k) if full else None,'target':intervals(T,k) if full else None} for k,c in enumerate(codes)]
    mean=quantities(np.mean(actual,axis=0)) if actual else None;qd=distribution([r['QD'] for r in rows])
    if mean is not None and mean['QD']>qd['mean']+1e-12:raise IntegrityError('QD mean convexity failed')
    return {'status':'AVAILABLE','ctmc_comparable':full,'classes':classes,'per_id':per,'persistence':quantities(pers),'modal':modal_q,'base_ctmc':base,'mean_actual':mean,'mean_individual_QD':qd}


def evaluate_ensemble(config,v,result):
    year=_verify(v,result);s=summarize(result,v,year);observed,m,union=evaluation_inputs(config,v);K=union.size;mapping=np.searchsorted(union.codes,v.classes.codes)
    def encode(a):
        x=np.full(m.shape,-1,np.int64);x[m]=mapping[a[m]];return x
    initial=encode(v.initial_lulc);o=union.encode(observed.values,m);persistence,_=map_metrics(initial,initial,o,m,K);rows=[]
    for member in sorted(result.members,key=lambda r:r.realization):
        if not member.status.valid_map:continue
        metrics,_=map_metrics(initial,encode(member.map),o,m,K);rows.append({'realization':member.realization,**metrics})
    summary=_metric_summary(rows,union.codes);spatial=s['spatial'];modal=agreement=prob=None
    if spatial is not None and m.any():
        modal,agreement=map_metrics(initial,encode(spatial['mode']),o,m,K);C=np.zeros((K,*m.shape),dtype=spatial['counts'].dtype);C[mapping]=spatial['counts'];prob=probability_metrics(C,spatial['B'],initial,o,m)
    quantities=_quantities(v,result,year,initial,o,m,mapping,union.codes,rows,modal,persistence)
    return {'year':year,'classes':union.codes,'observed_only_codes':sorted(set(union.codes)-set(v.classes.codes)),'n_v':int(m.sum()),'coverage':float(m.sum()/v.domains.n_sim),'coverage_percent':float(100*m.sum()/v.domains.n_sim),'observed_identity':observed.metadata(),'persistence':persistence,'per_id':rows,'summary':summary,'modal':modal,'agreement':agreement,'probability':prob,'quantities':quantities}
