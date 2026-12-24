from dataclasses import dataclass,asdict
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.types import immutable_array,integer
from prediktor_core.common.exceptions import InputVerificationError
from prediktor_core.rng.streams import StreamKey,Mechanism
from .samples import collect_samples,spatial_folds
from .training import RFParameters,Encoder,prepare_folds,cross_validate,objective_brier,train,probabilities,FoldPrefixTrainer
from .optimization import optimize
from .importance import permutation_importance,permutation_importance_sequential
from .storage import RFStorage
from .training import _bytes_digest,rf_worker_identity

@dataclass(eq=False)
class RFResult:
    samples:object
    parameters:object
    folds:tuple
    oof:np.ndarray
    model:object
    encoder:Encoder
    suitability:dict
    report:dict


def predict_suitability(model,encoder,columns,mask,K,chunk_cells=65536,*,segment_callback=None,batch_callback=None):
    chunk_cells=integer(chunk_cells,'chunk_cells')
    if chunk_cells<1:raise InputVerificationError('Invalid chunk size')
    m=np.asarray(mask);columns=tuple(np.asarray(x) for x in columns)
    if m.dtype!=bool or m.ndim!=2 or not m.any() or len(columns)!=len(encoder.kinds) or any(x.shape!=m.shape for x in columns):raise InputVerificationError("Invalid RF prediction domain or grid")
    K=integer(K,"RF class count")
    if K<1:raise InputVerificationError("Empty RF class axis")
    p=np.full((K,*m.shape),np.nan);indices=np.flatnonzero(m);flat=p.reshape(K,-1)
    def assign(ix,values):
        if values.shape!=(len(ix),K) or not np.isfinite(values).all() or np.any(values< -1e-12) or np.any(values>1+1e-12) or np.any(abs(values.sum(axis=1)-1)>1e-10):
            from prediktor_core.common.exceptions import IntegrityError
            raise IntegrityError("Invalid restored RF segment")
        flat[:,ix]=values.T
    if batch_callback is None:
        for start in range(0,len(indices),chunk_cells):
            ix=indices[start:start+chunk_cells];cols=[x.ravel()[ix] for x in columns]
            def compute():return probabilities(model,encoder.transform(cols),K)
            values=compute() if segment_callback is None else segment_callback(start,ix,cols,compute)
            assign(ix,values)
    else:
        if segment_callback is not None:raise InputVerificationError('Choose one RF segment callback')
        # 32 MiB heuristic for extra segment working sets, not a process cap.
        # CSR has at most one nonzero per original predictor per row. Include
        # index, raw columns, encoding transients, probability sums and output.
        per_row=8+sum(x.dtype.itemsize for x in columns)+32*len(columns)+32*K+16
        batch=max(1,min(4,(32*1024**2)//(chunk_cells*per_row)))
        for base in range(0,len(indices),batch*chunk_cells):
            segments=[]
            for start in range(base,min(len(indices),base+batch*chunk_cells),chunk_cells):
                ix=indices[start:start+chunk_cells]
                segments.append((start,ix,[x.ravel()[ix] for x in columns]))
            for (_,ix,_),values in zip(segments,batch_callback(segments),strict=True):
                assign(ix,values)
    return immutable_array(p)


def fit_phase_rf(verified,config,profile=REFERENCE_PROFILE,*,parameters=None,journal=None,workers=1,chunk_cells=65536,warm_prefix=False,lifecycle=None,poll=None,compact_storage=False,objective_only_storage=False,sequential_folds=False,sequential_models=False,tree_batch_size=None,objective_acceleration=None,rf_strategy="reference", screening_plan_callback=None):
    if rf_strategy not in ("reference","m12-experimental","m12-ledger"):raise InputVerificationError("Unknown RF strategy")
    if rf_strategy=="m12-experimental" and (verified.phase!="validation" or lifecycle is not None or warm_prefix or objective_acceleration is not None or parameters is not None):
        raise InputVerificationError("M1.2 experimental RF is restricted to non-durable development calibration")
    if rf_strategy=="m12-ledger" and (verified.phase!="validation" or lifecycle is None or warm_prefix or objective_acceleration is not None or parameters is not None):
        raise InputVerificationError("M1.2 ledger selection requires durable validation calibration")
    screening=None
    if objective_acceleration is not None and tree_batch_size is None:
        raise InputVerificationError("Candidate RF acceleration requires grouped RF")
    if tree_batch_size is not None and (lifecycle is None or not objective_only_storage or not sequential_folds or not sequential_models or warm_prefix):
        raise InputVerificationError('Experimental grouped RF requires durable objective-only and sequential access')
    if sequential_models and lifecycle is None:
        raise InputVerificationError("Sequential model access requires durable storage")
    if sequential_folds and lifecycle is None:
        raise InputVerificationError("Sequential fold access requires durable storage")
    if objective_only_storage and (lifecycle is None or warm_prefix):
        raise InputVerificationError("Objective-only storage requires a durable run without warm-prefix reuse")
    if warm_prefix and workers!=1:raise InputVerificationError("Warm prefix audit mode currently requires one RF worker")
    store=None if lifecycle is None else RFStorage(lifecycle,verified.phase,poll=poll,compact_storage=compact_storage,tree_batch_size=tree_batch_size,objective_acceleration=objective_acceleration)
    model_tasks={};selected_hashes=None
    if store is None:
        s=collect_samples(verified,config);folds,groups=spatial_folds(s,profile);prepared=prepare_folds(s,folds)
        callback=None
    else:
        s,st=store.samples(verified,config);folds,groups,prepared,fold_tasks=store.folds(s,st,profile,sequential=sequential_folds)
        def callback(i,f,p):
            opts={} if selected_hashes is None else {'expected_probability_hash':selected_hashes[i]}
            pair,t=store.fold_model(i,s,f,p,workers,fold_tasks[i],warm_prefix,**opts);model_tasks[i]=t;return pair
        if journal is None:
            suffix='-objective-v1' if objective_only_storage else ''
            if tree_batch_size is not None:suffix+=f'-grouped-{tree_batch_size}'
            if objective_acceleration is not None:suffix+='-candidate-fold-checkpoint-v1'
            journal=store.l.root/f'rf-tpe-{st.variant}{suffix}.json'
    if rf_strategy in ("m12-experimental","m12-ledger"):
        from .m12_screening import select
        if rf_strategy=="m12-ledger":
            def durable_fold(identity,level,i,cid,compute):
                return store.get('rf_screening_fold',{'identity':identity,'level':level,'fold':i,'candidate':cid},{},compute,parents=(fold_tasks[i-1],))[0]
            parameters,screening=select(s,folds,groups,workers=workers,durable_fold=durable_fold,boundary=store.boundary,on_plan=screening_plan_callback)
            selected_hashes={r['fold']-1:r['probability_hash'] for r in screening['records'] if r['stage']==4 and r['candidate']==screening['selected']['candidate']}
            selected_score=screening['selected']['brier']
        else:parameters,screening=select(s,folds,groups,workers=workers,journal=journal)
        trials=[]
    elif parameters is None:
        prefix=FoldPrefixTrainer() if warm_prefix and store is None else None
        identity=({'phase_input':verified.metadata['phase_input_digest'],**rf_worker_identity(workers)} if store is None else {'samples':st.key,'folds':[t.key for t in fold_tasks],**rf_worker_identity(workers)})
        if objective_only_storage:
            identity['trial_storage']='objective-only-v1'
            if tree_batch_size is not None:identity['tree_batch_size']=tree_batch_size
            if objective_acceleration is not None:
                identity['candidate_policy']=objective_acceleration.policy_identity()
                identity['fold_checkpoint']='v1'
            objective=lambda p:store.trial_objective(s,prepared,p,workers,fold_tasks)[0]
        else:objective=lambda p:objective_brier(s,p,prepared,workers=workers,prefix_trainer=prefix,fold_callback=callback)
        try:parameters,trials=optimize(s,profile,objective,identity=identity,journal=journal,on_checkpoint=None if store is None else lambda _:store.boundary())
        finally:
            if prefix is not None:prefix.clear()
            if objective_acceleration is not None:objective_acceleration.cache.clear()
        if objective_only_storage:
            from prediktor_core.common.exceptions import IntegrityError
            checked={}
            for row in trials:
                candidate=RFParameters(**row['parameters'])
                if candidate not in checked:checked[candidate]=store.trial_objective(s,prepared,candidate,workers,fold_tasks,require_confirmed=True)
                if checked[candidate][0].hex()!=float(row['value']).hex():raise IntegrityError('TPE journal and objective checkpoint disagree')
            selected_score,selected_hashes=checked[parameters]
    else:trials=[]
    metrics,oof,models=cross_validate(s,parameters,prepared,workers=workers,fold_callback=callback,retain_models=not sequential_models)
    if screening is not None and abs(metrics['brier']-screening['selected']['brier'])>1e-10:
        from prediktor_core.common.exceptions import IntegrityError
        raise IntegrityError("Reconstructed M1.2 RF Brier differs from screening; review dense/sparse equivalence")
    if selected_hashes is not None and screening is None and metrics['brier'].hex()!=selected_score.hex():
        from prediktor_core.common.exceptions import IntegrityError
        raise IntegrityError('Reconstructed selected RF objective differs from TPE checkpoint')
    def pi_callback(j,r,i,compute):
        return store.get('rf_permutation',{'predictor':j,'repeat':r,'fold':i},{},compute,parents=(model_tasks[i],))[0]
    importance_folds=prepared.importance_folds if sequential_folds else prepared
    if sequential_models:
        def load_model(i):
            store.boundary();task=model_tasks[i];version=store.l.confirmed(task)
            if version is None:
                from prediktor_core.common.exceptions import IntegrityError
                raise IntegrityError('Missing confirmed selected RF model')
            model,pr=store.load(task,version)
            del pr
            return model
        grouped_callback=None if tree_batch_size is None else lambda i,model,keys,prepare,y,K:store.permutation_batch(model,model_tasks[i],i,keys,prepare,y,K)
        pi=permutation_importance_sequential(s,importance_folds,load_model,metrics['brier'],profile,fold_callback=pi_callback,grouped_callback=grouped_callback)
    else:
        pi=permutation_importance(s,importance_folds,models,metrics['brier'],profile,fold_callback=None if store is None else pi_callback)
    if store is None:
        encoder=Encoder.fit(s.columns,s.kinds);X=encoder.transform(s.columns,training=True);model=train(X,s.y,parameters,StreamKey(s.phase,Mechanism.RF_TRAIN,extra=(0,)).seed32(),workers)
    else:(encoder,model),mt=store.final_model(s,st,parameters,workers)
    rasters={(y,k):r for y,k,r in verified.future_predictors};m=verified.domains.simulation_mask;K=len(s.class_codes);suits={};diagnostics={}
    for year in verified.targets:
        cols=[rasters[year,k].values for k in s.ids]
        def segment(start,ix,columns,compute):
            return store.get('rf_suitability_segment',{'year':year,'start':start,'indices':_bytes_digest(ix),'columns':[_bytes_digest(x) for x in columns],'shape':m.shape,'K':K},{},compute,parents=(mt,))[0]
        grouped_segment=None if tree_batch_size is None else lambda segments:store.suitability_batch(model,mt,encoder,year,m.shape,K,segments)
        suits[year]=predict_suitability(model,encoder,cols,m,K,chunk_cells,
            segment_callback=segment if store is not None and grouped_segment is None else None,
            batch_callback=grouped_segment)
        diagnostics[str(year)]=dict(zip(s.ids,encoder.diagnostics([x[m] for x in cols])))
    report={'phase':verified.phase,'phase_input_digest':verified.metadata['phase_input_digest'],'parameters':asdict(parameters),'predictors':s.ids,'class_codes':s.class_codes,'n_rf':len(s.y),'metrics':metrics,'permutation_importance':pi,'trials':trials,'encoded_width':encoder.width,'future_diagnostics':diagnostics,'groups':groups.tolist(),'folds':[{'train':a.tolist(),'test':b.tolist()} for a,b in folds]}
    if screening is not None:report["rf_strategy"]=rf_strategy;report["screening"]=screening
    return RFResult(s,parameters,folds,immutable_array(oof),model,encoder,suits,report)
