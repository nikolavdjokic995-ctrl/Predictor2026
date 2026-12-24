"""Reference perturbations preserving sample rows, folds, class axis and domain."""
from dataclasses import replace,asdict,dataclass
import numpy as np
from prediktor_core.random_forest.training import Encoder,prepare_folds,cross_validate,train
from prediktor_core.random_forest.report import predict_suitability,RFResult
from prediktor_core.random_forest.importance import permutation_importance
from prediktor_core.rng.streams import StreamKey,Mechanism
from prediktor_core.inputs.raster_io import read_raster
from prediktor_core.common.exceptions import InputVerificationError,IntegrityError
from prediktor_core.ensemble.execution import rf_identity
from prediktor_core.common.types import immutable_array,integer

@dataclass(frozen=True)
class FutureReplacement:
    predictor:str
    year:int
    path:str
    available_year:int
    band:int=1


def _check(v,rf):
    if rf.report['phase_input_digest']!=v.metadata['phase_input_digest'] or 'sensitivity' in rf.report:raise IntegrityError('Expected matching reference RF')


def future_predictors(v,config,ref,replacements,*,chunk_cells=65536):
    _check(v,ref);m=v.domains.simulation_mask;s=ref.samples;data={(y,k):r.values for y,k,r in v.future_predictors};replacements=tuple(replacements);seen=set();links=[]
    if not replacements:raise InputVerificationError('Empty replacement scenario')
    for x in replacements:
        key=(integer(x.year,"replacement year"),x.predictor)
        integer(x.available_year,"available year");integer(x.band,"band")
        if key in seen or key not in data or x.available_year>v.origin:raise InputVerificationError('Invalid replacement identity/availability')
        seen.add(key);j=s.ids.index(x.predictor);r=read_raster(config.resolve_path(x.path),x.band,reference=v.domains.grid,categorical=s.kinds[j]=='categorical')
        if not r.valid[m].all():raise InputVerificationError('Replacement lacks domain coverage')
        data[key]=r.values;links.append({'replacement':asdict(x),'raster':r.metadata()})
    suits={};diag={}
    for y in v.targets:
        cols=[data[y,k] for k in s.ids];suits[y]=predict_suitability(ref.model,ref.encoder,cols,m,len(s.class_codes),chunk_cells);diag[str(y)]=dict(zip(s.ids,ref.encoder.diagnostics([x[m] for x in cols])))
    return replace(ref,suitability=suits,report={**ref.report,'future_diagnostics':diag,'sensitivity':{'kind':'future','reference_identity':rf_identity(ref),'replacements':links}})


def _ablation_samples(v,ref,predictor):
    _check(v,ref);s=ref.samples
    if predictor not in s.ids or len(s.ids)<2:raise InputVerificationError('Ablation requires at least one retained predictor')
    ix=[i for i,k in enumerate(s.ids) if k!=predictor];sub=lambda x:tuple(x[i] for i in ix)
    return replace(s,ids=sub(s.ids),kinds=sub(s.kinds),temporal=sub(s.temporal),columns=sub(s.columns))


def _ablation_report(ref,predictor,s,metrics,enc,model,pi,diag):
    return {**ref.report,'future_diagnostics':diag,'predictors':s.ids,'metrics':metrics,'trials':[],'encoded_width':enc.width,'effective_max_features':model.max_features,'permutation_importance':pi,'sensitivity':{'kind':'ablation','reference_identity':rf_identity(ref),'excluded':predictor,'metric_delta':{k:metrics[k]-ref.report['metrics'][k] for k in ('brier','oa','macro_f1')}}}


def ablate_predictor(v,ref,predictor,*,profile,workers=1,chunk_cells=65536):
    s=_ablation_samples(v,ref,predictor);prepared=prepare_folds(s,ref.folds);params=ref.parameters;metrics,oof,models=cross_validate(s,params,prepared,workers=workers);enc=Encoder.fit(s.columns,s.kinds);model=train(enc.transform(s.columns,training=True),s.y,params,StreamKey(s.phase,Mechanism.RF_TRAIN,extra=(0,)).seed32(),workers);K=len(s.class_codes);m=v.domains.simulation_mask;data={(y,k):r.values for y,k,r in v.future_predictors};suits={y:predict_suitability(model,enc,[data[y,k] for k in s.ids],m,K,chunk_cells) for y in v.targets}
    diag={str(y):dict(zip(s.ids,enc.diagnostics([data[y,k][m] for k in s.ids]))) for y in v.targets}
    md=_ablation_report(ref,predictor,s,metrics,enc,model,permutation_importance(s,prepared,models,metrics['brier'],profile),diag)
    return RFResult(s,params,ref.folds,immutable_array(oof),model,enc,suits,md)


def ablate_predictor_grouped(v,ref,predictor,*,profile,store,parents,workers=1,chunk_cells=65536):
    """Durable grouped ablation; reuse nominal rows, folds and RNG, no TPE.

    The store is scenario scoped. Only one fold and one group of trees are
    needed at a time; full sample/OOF/suitability arrays still occupy memory.
    Reconstruct from relative ledger artifacts instead of pickling a forest
    handle with absolute paths. The caller owns admission and writer lock.
    """
    from prediktor_core.random_forest.training import _bytes_digest
    from prediktor_core.random_forest.importance import permutation_importance_sequential
    if store.tree_batch_size is None or store.scenario=='reference' or not parents:
        raise InputVerificationError('Grouped ablation requires scenario storage and confirmed plan')
    s=_ablation_samples(v,ref,predictor);params=ref.parameters
    # Bind every retained row and frozen split to this scenario. No new folds.
    inputs={'excluded':predictor,'ids':s.ids,'kinds':s.kinds,'temporal':s.temporal,
            'class_codes':s.class_codes,'shape':s.shape,'cell_size':s.cell_size,
            'columns':[_bytes_digest(x) for x in s.columns],
            'y':_bytes_digest(s.y),'cell':_bytes_digest(s.cell),'years':_bytes_digest(s.years)}
    s,st=store.get('rf_samples',inputs,{},lambda:s,parents=parents)
    folds,ft=store.get('rf_folds',{'frozen':[[_bytes_digest(a),_bytes_digest(b)] for a,b in ref.folds]}, {},lambda:ref.folds,parents=(st,))
    prepared,fold_tasks=store.prepare_fixed_folds(s,st,folds,ft,sequential=True)
    model_tasks={}
    def callback(i,f,p):
        pair,t=store.fold_model(i,s,f,p,workers,fold_tasks[i],False);model_tasks[i]=t;return pair
    metrics,oof,_=cross_validate(s,params,prepared,workers=workers,fold_callback=callback,retain_models=False)
    def load_model(i):
        store.boundary();t=model_tasks[i];model,_=store.load(t,store.l.confirmed(t));return model
    pi=permutation_importance_sequential(s,prepared.importance_folds,load_model,metrics['brier'],profile,
        grouped_callback=lambda i,model,keys,prepare,y,K:store.permutation_batch(model,model_tasks[i],i,keys,prepare,y,K))
    (enc,model),mt=store.final_model(s,st,params,workers)
    K=len(s.class_codes);m=v.domains.simulation_mask;data={(y,k):r.values for y,k,r in v.future_predictors};suits={};diag={}
    for y in v.targets:
        cols=[data[y,k] for k in s.ids]
        suits[y]=predict_suitability(model,enc,cols,m,K,chunk_cells,
            batch_callback=lambda segments:store.suitability_batch(model,mt,enc,y,m.shape,K,segments))
        diag[str(y)]=dict(zip(s.ids,enc.diagnostics([x[m] for x in cols])))
    md=_ablation_report(ref,predictor,s,metrics,enc,model,pi,diag)
    return RFResult(s,params,folds,immutable_array(oof),model,enc,suits,md)
