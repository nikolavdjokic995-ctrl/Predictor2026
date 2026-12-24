"""Local, single-writer RF artifacts. Only load joblib from a trusted run ledger.

Each completed unit is immutable and checksum-verified by Ledger before loading.
No imported models, cross-run reuse, or pickle portability is promised.
"""
from dataclasses import asdict, replace
from pathlib import Path
from prediktor_core.storage.rf_scratch import owned_rf_stage
import platform, sys, json
import joblib, numpy as np, scipy, sklearn
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution.identity import TaskId, cache_key
from prediktor_core.execution.lifecycle import Outcome, SafeInterruption, artifact_path
from prediktor_core.rng.streams import StreamKey, Mechanism
from .training import _bytes_digest, train, probabilities, Encoder, rf_worker_identity, objective_brier
from .fold_access import SequentialFolds, ImportanceFold
from .samples import collect_samples, spatial_folds
from .batched import BatchedForest, _Group, fit_groups, objective_probabilities_batched
from prediktor_core.common.types import integer
from prediktor_core.common.exceptions import InputVerificationError


class RFStorage:
    def __init__(self, life, phase, *, poll=None, scenario='reference', compact_storage=False, tree_batch_size=None, objective_acceleration=None):
        self.life=life; self.l=life.ledger; self.phase=phase; self.scenario=scenario; self.poll=poll
        self.versions={'core':NUMERICAL_VERSION,'python':sys.version,'platform':platform.platform(),
                       'numpy':np.__version__,'scipy':scipy.__version__, 'sklearn':sklearn.__version__, 'joblib':joblib.__version__}
        self.hits=0; self.writes=0; self.prefix_hits=0
        self._objective_equivalence={}  # scalar scores and hashes only; scoped to this phase
        self.objective_acceleration=objective_acceleration
        if objective_acceleration is not None and tree_batch_size is None:
            raise InputVerificationError("Objective acceleration requires grouped RF")
        # Experimental: confirmed encoder artifacts are uncompressed and can
        # be mapped copy-on-write; model artifacts can be losslessly compressed.
        self.compact_storage=compact_storage
        self.tree_batch_size=None if tree_batch_size is None else integer(tree_batch_size,'RF tree batch size')
        self._group_disk_reserve=None
        if self.tree_batch_size is not None:
            policy=self.l.manifest().get("large_domain_resource_policy")
            if policy is not None:
                from prediktor_core.common.exceptions import ResourceError
                reserve=policy.get("disk_reserve_bytes")
                if type(reserve) is not int or reserve<0:
                    raise ResourceError("Invalid frozen grouped RF disk reserve")
                self._group_disk_reserve=reserve
        if self.tree_batch_size is not None and (self.tree_batch_size<1 or sklearn.__version__!='1.8.0'):
            raise InputVerificationError('Grouped RF requires a positive batch size and sklearn 1.8.0')

    def boundary(self):
        if self.life.should_stop() or (self.poll is not None and self.poll()):
            raise SafeInterruption('RF unit boundary')

    def _before_group_store(self,folder,model):
        """Uncompressed actual-tree payload scenario before each durable write.

        No compression credit; engineering margin for serialization and headers,
        not a guaranteed file size or a filesystem quota. The owned stage is
        on the ledger volume. Only the current unconfirmed model is discarded
        if admission fails, and previously confirmed tasks remain reusable.
        """
        from prediktor_core.execution.resources import check_disk_space
        self.boundary()
        raw=sum(t.tree_.__getstate__()['nodes'].nbytes+t.tree_.value.nbytes
                for t in model.estimators_)
        allowance=2*raw+(len(model.estimators_)+1)*1024**2
        check_disk_space(folder,{'total_payload_estimate':allowance},
                         reserve_bytes=self._group_disk_reserve)

    def task(self,stage,inputs,parameters,parents=()):
        key=cache_key(stage,inputs={'data':inputs,'parents':[self.l.task(p)['cache_key'] for p in parents]},parameters=parameters,versions=self.versions)
        return TaskId(self.l.run,self.phase,stage,scenario=self.scenario,variant=key),key

    def load(self,task,version):
        if version.metadata.get('serialization')=='joblib-grouped-rf-v1':
            return self._load_grouped(task,version)
        if not self.l.task(task)['valid'] or version.metadata!={'serialization':'joblib-local-v1','key':task.variant}:
            raise IntegrityError('Invalid RF artifact contract')
        # Joblib is executable serialization; ledger hashes are integrity, not authenticity.
        path=artifact_path(self.l,version,'rf.joblib')
        # Never map compressed artifacts. Only encoder-fold artifacts are mapped;
        # copy-on-write permits sklearn operations without changing ledger bytes.
        mmap='c' if self.compact_storage and task.stage=='rf_encoder_fold' else None
        return joblib.load(path,mmap_mode=mmap)

    def get(self,stage,inputs,parameters,compute,*,parents=()):
        self.boundary();t,key=self.task(stage,inputs,parameters,parents);self.l.register(t,key,parents=parents)
        old=self.l.confirmed(t)
        if old is not None:
            self.hits+=1;return self.load(t,old),t
        with owned_rf_stage(self.l) as d:
            def work(*_):
                value=compute();p=Path(d)/'rf.joblib'
                compress=1 if self.compact_storage and stage in ('rf_fold_model','rf_final_model') else 0
                joblib.dump(value,p,compress=compress)
                return Outcome('RF_UNIT_CONFIRMED',True,{'serialization':'joblib-local-v1','key':key},{'rf.joblib':p})
            version=self.life.run_task(t,work)
            self.writes+=1
            return self.load(t,version),t

    def _load_grouped(self,task,version):
        # Validate ledger hashes before loading local executable serialization.
        version=self.l.version(version.id)
        md=version.metadata
        try:
            if (not self.l.task(task)['valid'] or version.task_key!=task.key or
                md['key']!=task.variant or task.stage not in ('rf_fold_model','rf_final_model') or
                set(md)!={'serialization','key','classes','dtype','max_features','n_estimators','groups','seed'}):
                raise ValueError('contract')
            classes=np.asarray(md['classes'],dtype=np.dtype(md['dtype']))
            n=integer(md['n_estimators'],'RF tree count');features=integer(md['max_features'],'RF max features')
            if n not in (100,200,500) or features<1 or classes.ndim!=1 or classes.dtype.kind not in 'iu' or not len(classes) or not np.array_equal(classes,np.unique(classes)):
                raise ValueError('axes')
            files={f['name']:f for f in version.files};aux=files.pop('rf.joblib')
            groups=[];seen=0
            expected=np.random.RandomState(md['seed']).randint(np.iinfo(np.int32).max,size=n)
            for item in md['groups']:
                name=f'{seen:08d}.joblib';seeds=tuple(item['seeds']);f=files.pop(name)
                if item['name']!=name or not seeds or seeds!=tuple(expected[seen:seen+len(seeds)]):
                    raise ValueError('tree sequence')
                groups.append(_Group(self.l.root/f['path'],f['sha256'],seeds));seen+=len(seeds)
            if files or seen!=n:raise ValueError('incomplete group manifest')
        except (KeyError,TypeError,ValueError,OverflowError) as exc:
            raise IntegrityError('Invalid grouped RF manifest') from exc
        model=BatchedForest(classes,features,n,tuple(groups))
        auxiliary=joblib.load(self.l.root/aux['path'])
        return (model,auxiliary) if task.stage=='rf_fold_model' else (auxiliary,model)

    def _get_grouped(self,stage,inputs,params,parents,X,y,p,seed,workers,auxiliary):
        self.boundary()
        params={**params,'grouped_tree_storage':'v1','tree_batch_size':self.tree_batch_size}
        t,key=self.task(stage,inputs,params,parents);self.l.register(t,key,parents=parents)
        old=self.l.confirmed(t)
        if old is not None:
            self.hits+=1;return self.load(t,old),t
        with owned_rf_stage(self.l) as d:
            def work(*_):
                folder=Path(d)/'groups';folder.mkdir()
                model=fit_groups(X,y,p,seed,batch_size=self.tree_batch_size,workers=workers,folder=folder,boundary=self.boundary,compress=1 if self.compact_storage else 0,
                                 before_store=self._before_group_store if self._group_disk_reserve is not None else None)
                value=auxiliary(model);self.boundary()
                aux=Path(d)/'rf.joblib';joblib.dump(value,aux,compress=0)
                sources={g.path.name:g.path for g in model._groups};sources['rf.joblib']=aux
                md={'serialization':'joblib-grouped-rf-v1','key':key,'classes':model.classes_.tolist(),
                    'dtype':model.classes_.dtype.str,'max_features':int(model.max_features),'n_estimators':model.n_estimators,
                    'seed':seed,'groups':[{'name':g.path.name,'seeds':list(map(int,g.seeds))} for g in model._groups]}
                self.boundary()
                return Outcome('RF_UNIT_CONFIRMED',True,md,sources)
            version=self.life.run_task(t,work);self.writes+=1
            return self.load(t,version),t

    def permutation_batch(self, model, model_task, fold, keys, prepare, y, K):
        """Only predict missing units; publish through existing per-unit ledger.

        The batch is a transient I/O optimization. On interruption, unconfirmed
        scalars may be recomputed, while confirmed tasks are reused unchanged.
        """
        from .training import expand_probabilities,brier
        results={};pending=[];matrices=[];counts=[]
        for j,r in keys:
            self.boundary()
            inputs={'predictor':j,'repeat':r,'fold':fold}
            task,key=self.task('rf_permutation',inputs,{},(model_task,))
            self.l.register(task,key,parents=(model_task,))
            old=self.l.confirmed(task)
            if old is not None:
                self.hits+=1;results[j,r]=self.load(task,old)
            else:
                X,c=prepare(j,r);matrices.append(X);counts.append(c);pending.append((j,r))
        if pending:
            raw=model.predict_proba_many(matrices,boundary=self.boundary)
            for (j,r),p,c in zip(pending,raw,counts,strict=True):
                expanded=expand_probabilities(p,model.classes_,len(y),K)
                value=(brier(y,expanded)*len(y),*c)
                del expanded
                results[j,r]=self.get('rf_permutation',{'predictor':j,'repeat':r,'fold':fold},{},lambda:value,parents=(model_task,))[0]
        return [results[k] for k in keys]

    def suitability_batch(self, model, model_task, encoder, year, shape, K, segments):
        """Bounded group-major inference with unchanged segment cache identities.

        Confirmed segments are loaded before encoding; each missing segment is
        independently published using the existing RF_UNIT_CONFIRMED contract.
        """
        from .training import expand_probabilities
        results={};pending=[];matrices=[]
        for start,ix,cols in segments:
            self.boundary()
            inputs={'year':year,'start':start,'indices':_bytes_digest(ix),
                    'columns':[_bytes_digest(x) for x in cols],'shape':shape,'K':K}
            task,key=self.task('rf_suitability_segment',inputs,{},(model_task,))
            self.l.register(task,key,parents=(model_task,))
            old=self.l.confirmed(task)
            if old is not None:
                self.hits+=1;results[start]=self.load(task,old)
            else:
                matrices.append(encoder.transform(cols));pending.append((start,len(ix),inputs))
        if pending:
            raw=model.predict_proba_many(matrices,boundary=self.boundary)
            for (start,n,inputs),p in zip(pending,raw,strict=True):
                value=expand_probabilities(p,model.classes_,n,K)
                results[start]=self.get('rf_suitability_segment',inputs,{},lambda:value,parents=(model_task,))[0]
        return [results[start] for start,_,_ in segments]

    def samples(self,v,config):
        # Historical values only: future predictors and holdout are not training data.
        descriptors=[{k:p[k] for k in ('id','kind','temporal')} for p in config.to_dict()['predictors']]
        inputs={'historical':[(y,_bytes_digest(r.values)) for y,r in v.historical],
                'predictors':[(y,k,_bytes_digest(r.values)) for y,k,r in v.history_predictors],
                'masks':[(y,_bytes_digest(m)) for y,m in v.rf_masks], 'descriptors':descriptors,
                'classes':v.classes.codes,'shape':v.domains.grid.shape,'cell_size':v.domains.grid.cell_size_m}
        return self.get('rf_samples',inputs,{},lambda:collect_samples(v,config))

    def folds(self,s,st,profile,*,sequential=False):
        (folds,groups),ft=self.get('rf_folds',{}, {'count':profile.rf_folds,'block_m':profile.rf_block_m},lambda:spatial_folds(s,profile),parents=(st,))
        prepared,tasks=self.prepare_fixed_folds(s,st,folds,ft,sequential=sequential)
        return folds,groups,prepared,tasks

    def prepare_fixed_folds(self,s,st,folds,ft,*,sequential=False):
        """Encode supplied, already confirmed folds without recomputing splits."""
        prepared=[];tasks=[];importance=[]
        for i,(a,b) in enumerate(folds):
            # prepare_folds uses its enumeration for the seed: preserve original i.
            def make():
                from .training import Fold
                cols=[x[a] for x in s.columns];enc=Encoder.fit(cols,s.kinds)
                return Fold(a,b,enc,enc.transform(cols,training=True),enc.transform([x[b] for x in s.columns]),StreamKey(s.phase,Mechanism.RF_TRAIN,extra=(i+1,)).seed32())
            f,t=self.get('rf_encoder_fold',{'fold':i},{},make,parents=(st,ft));tasks.append(t)
            if sequential:
                # Keep only the held-out row indices already owned by folds and
                # the fitted encoder. No encoded training/test matrix is retained.
                importance.append(ImportanceFold(b,f.encoder))
                del f
            else:prepared.append(f)
        if sequential:
            def load_fold(t):
                self.boundary();version=self.l.confirmed(t)
                if version is None:raise IntegrityError('Missing confirmed RF fold')
                return self.load(t,version)
            prepared=SequentialFolds(tuple(tasks),load_fold,tuple(importance))
        else:prepared=tuple(prepared)
        return prepared,tuple(tasks)

    def fold_model(self,i,s,f,p,workers,ft,warm_prefix,*,expected_probability_hash=None):
        parents=(ft,);inputs={'fold':i};params={'rf':asdict(p),**rf_worker_identity(workers)}
        def compute():
            model=None
            if warm_prefix:
                for n in (200,100):
                    if n>=p.n_estimators:continue
                    old,_=self.task('rf_fold_model',inputs,{'rf':asdict(replace(p,n_estimators=n)),**rf_worker_identity(workers)},parents)
                    if not self.l.db.execute('SELECT 1 FROM tasks WHERE key=?',(old.key,)).fetchone():continue
                    version=self.l.confirmed(old)
                    if version is not None:
                        model,_=self.load(old,version)
                        model.set_params(warm_start=True,n_estimators=p.n_estimators,n_jobs=workers).fit(f.Xtrain,s.y[f.train]);model.set_params(n_jobs=1);self.prefix_hits+=1;break
            if model is None:model=train(f.Xtrain,s.y[f.train],p,f.seed,workers)
            pr=probabilities(model,f.Xtest,len(s.class_codes))
            if expected_probability_hash is not None and _bytes_digest(pr)[2]!=expected_probability_hash:
                raise IntegrityError('Reconstructed selected RF probabilities differ from TPE checkpoint')
            return model,pr
        if self.tree_batch_size is None:
            pair,t=self.get('rf_fold_model',inputs,params,compute,parents=parents)
        else:
            if warm_prefix:raise InputVerificationError('Grouped RF does not support warm-prefix fitting')
            def aux(model):
                pr=probabilities(model,f.Xtest,len(s.class_codes))
                if expected_probability_hash is not None and _bytes_digest(pr)[2]!=expected_probability_hash:
                    raise IntegrityError('Grouped RF probabilities differ from TPE checkpoint')
                return pr
            pair,t=self._get_grouped('rf_fold_model',inputs,params,parents,f.Xtrain,s.y[f.train],p,f.seed,workers,aux)
        if expected_probability_hash is not None and _bytes_digest(pair[1])[2]!=expected_probability_hash:
            raise IntegrityError('Reconstructed selected RF probabilities differ from TPE checkpoint')
        return pair,t

    @staticmethod
    def objective_equivalence_key(prepared,p,workers,fold_tasks):
        """The fitted sklearn model uses integer max_features, not alpha.

        Two nominal trials can be reused only if *every* fold's actual
        estimator parameters coincide and the confirmed fold identities,
        seeds (bound by those identities) and worker policy are unchanged.
        Nominal TPE trial identity and journal remain untouched.
        """
        folds=prepared.importance_folds if isinstance(prepared,SequentialFolds) else prepared
        widths=tuple(f.encoder.width for f in folds)
        return (tuple(t.key for t in fold_tasks),workers,p.n_estimators,p.max_depth,
                p.min_samples_split,p.min_samples_leaf,
                tuple(max(1,int(np.floor(p.alpha*w))) for w in widths))

    def trial_objective(self,s,prepared,p,workers,fold_tasks,*,require_confirmed=False):
        """Objective-only terminal result; candidate additionally checkpoints completed folds.

        The OOF probabilities are reduced in their original order, then discarded.
        Store only the exact score and hashes; no trial forest is persisted.
        Selected forests are trained independently by fold_model and checked.
        """
        self.boundary()
        t,key=self.task('rf_trial_objective',{}, {'rf':asdict(p),**rf_worker_identity(workers),
                    'storage':'objective-only-v1',**({} if self.tree_batch_size is None else {'tree_batch_size':self.tree_batch_size}),
                    **({} if self.objective_acceleration is None else {'candidate_policy':self.objective_acceleration.policy_identity(),'fold_checkpoint':'v1'})},tuple(fold_tasks))
        if require_confirmed:
            if not self.l.db.execute('SELECT 1 FROM tasks WHERE key=?',(t.key,)).fetchone():
                raise IntegrityError('Missing committed TPE objective')
        else:self.l.register(t,key,parents=tuple(fold_tasks))
        old=self.l.confirmed(t)
        equivalent=self.objective_equivalence_key(prepared,p,workers,fold_tasks)
        if old is None:
            if require_confirmed:raise IntegrityError('Missing confirmed TPE objective')
            def work(prior,publish,_should_stop):
                if equivalent in self._objective_equivalence and prior is None:
                    value,hashes=self._objective_equivalence[equivalent]
                    return Outcome('RF_UNIT_CONFIRMED',True,{'schema':'rf-objective-only-v1','key':key,
                                   'brier_hex':value.hex(),'fold_probability_sha256':list(hashes)},{})
                hashes=[]
                def cb(i,f,params):
                    self.boundary()
                    if self.tree_batch_size is None:
                        model=train(f.Xtrain,s.y[f.train],params,f.seed,workers)
                        pr=probabilities(model,f.Xtest,len(s.class_codes))
                    else:
                        model=None
                        def report(stats):
                            # Diagnostic only; never treat this log as a checkpoint.
                            path=self.l.root.parent/'rf_objective_reports.jsonl'
                            with path.open('a',encoding='utf-8') as out:
                                out.write(json.dumps({'phase':self.phase,'scenario':self.scenario,
                                    'objective_key':key,'fold':i,'parameters':asdict(params),**stats})+'\n')
                        pr=objective_probabilities_batched(f.Xtrain,s.y[f.train],f.Xtest,params,f.seed,len(s.class_codes),batch_size=self.tree_batch_size,workers=workers,boundary=self.boundary,adaptive=True,report=report,**({} if self.objective_acceleration is None else {"acceleration":self.objective_acceleration,"fold_identity":fold_tasks[i].key}))
                    if self.objective_acceleration is None:
                        hashes.append(_bytes_digest(pr)[2]);self.boundary()
                    return model,pr
                if self.objective_acceleration is None:
                    value=objective_brier(s,p,prepared,fold_callback=cb)
                else:
                    from .objective_checkpoint import checkpointed_objective
                    value,hashes=checkpointed_objective(self,t,key,s,p,prepared,cb,prior,publish)
                return Outcome('RF_UNIT_CONFIRMED',True,{'schema':'rf-objective-only-v1','key':key,
                               'brier_hex':value.hex(),'fold_probability_sha256':hashes},{})
            old=self.life.run_task(t,work);self.writes+=1
        else:self.hits+=1
        md=old.metadata
        try:
            value=float.fromhex(md['brier_hex']);hashes=md['fold_probability_sha256']
            if (not self.l.task(t)['valid'] or old.files or set(md)!={'schema','key','brier_hex','fold_probability_sha256'}
                or md['schema']!='rf-objective-only-v1' or md['key']!=key or not 0<=value<=2
                or not isinstance(hashes,list) or len(hashes)!=len(fold_tasks)
                or any(not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in hashes)):
                raise ValueError('invalid objective metadata')
        except (KeyError,TypeError,ValueError,OverflowError) as exc:
            raise IntegrityError('Invalid objective-only RF checkpoint') from exc
        result=(value,tuple(hashes))
        if self.objective_acceleration is not None:
            self.l.retire_rf_objective_checkpoints(t)
        if equivalent in self._objective_equivalence and self._objective_equivalence[equivalent]!=result:
            raise IntegrityError('Equivalent RF objective checkpoints disagree')
        self._objective_equivalence[equivalent]=result
        return result

    def final_model(self,s,st,p,workers):
        def compute():
            enc=Encoder.fit(s.columns,s.kinds);X=enc.transform(s.columns,training=True)
            return enc,train(X,s.y,p,StreamKey(s.phase,Mechanism.RF_TRAIN,extra=(0,)).seed32(),workers)
        if self.tree_batch_size is None:
            return self.get('rf_final_model',{}, {'rf':asdict(p),**rf_worker_identity(workers)},compute,parents=(st,))
        enc=Encoder.fit(s.columns,s.kinds);X=enc.transform(s.columns,training=True)
        return self._get_grouped('rf_final_model',{}, {'rf':asdict(p),**rf_worker_identity(workers)},(st,),X,s.y,p,StreamKey(s.phase,Mechanism.RF_TRAIN,extra=(0,)).seed32(),workers,lambda _:enc)
