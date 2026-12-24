from dataclasses import dataclass,asdict
import hashlib
from copy import copy
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from prediktor_core.rng.streams import StreamKey,Mechanism
from prediktor_core.common.exceptions import InputVerificationError,NumericalError,IntegrityError
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.common.types import integer

@dataclass(frozen=True)
class RFParameters:
    n_estimators:int
    max_depth:int|None
    alpha:float
    min_samples_split:int
    min_samples_leaf:int
    def __post_init__(self):
        if self.n_estimators not in (100,200,500) or self.max_depth not in (10,20,30,None) or self.alpha not in (.3,.5,.7,1.) or self.min_samples_leaf not in (1,2,5,10,20,30) or (self.min_samples_split,self.min_samples_leaf) not in canonical_pairs():raise InputVerificationError('RF parameters outside canonical search space')

def canonical_pairs():
    return tuple(sorted({(max(s,2*l),l) for s in (2,5,10,20,50) for l in (1,2,5,10,20,30)}))

@dataclass(frozen=True,eq=False)
class Encoder:
    kinds:tuple
    categories:tuple
    ranges:tuple
    @classmethod
    def fit(cls,columns,kinds):
        columns=tuple(np.asarray(x) for x in columns);kinds=tuple(kinds)
        if not columns or len(columns)!=len(kinds) or any(x.ndim!=1 or not len(x) or len(x)!=len(columns[0]) for x in columns):raise InputVerificationError('Invalid encoder training rows')
        for x,k in zip(columns,kinds):cls._check_column(x,k)
        return cls(kinds,tuple(np.unique(x.astype(np.int64)) if k=='categorical' else None for x,k in zip(columns,kinds)),tuple((float(x.min()),float(x.max())) if k=='continuous' else None for x,k in zip(columns,kinds)))
    @staticmethod
    def _check_column(x,k):
        if x.ndim!=1:raise InputVerificationError('Expected vector predictor')
        if k=='categorical':
            if x.dtype.kind not in 'iu' or (x.dtype.kind=='u' and np.any(x>np.iinfo(np.int64).max)):raise InputVerificationError('Categorical predictor must use exact signed Int64-compatible codes')
        elif k=='continuous':
            if x.dtype.kind not in 'iuf' or not np.isfinite(x).all() or np.any(abs(x.astype(np.float64))>np.finfo(np.float32).max):raise InputVerificationError('Continuous predictor outside finite Float32 range')
        else:raise InputVerificationError('Unknown predictor kind')
    @property
    def width(self):return sum(1 if c is None else len(c) for c in self.categories)
    def transform(self,columns,*,training=False):
        if len(columns)!=len(self.kinds):raise InputVerificationError('Predictor axis differs from encoder')
        parts=[];n=None
        for x,k,c in zip(columns,self.kinds,self.categories):
            x=np.asarray(x);self._check_column(x,k)
            if n is not None and len(x)!=n:raise InputVerificationError('Predictor row count mismatch')
            n=len(x)
            if k=='continuous':
                a=x.astype(np.float32);parts.append(sparse.csr_matrix(a[:,None]))
            else:
                x=x.astype(np.int64,copy=False)
                idx=np.searchsorted(c,x);ok=idx<len(c);ok[ok]&=c[idx[ok]]==x[ok]
                parts.append(sparse.csr_matrix((np.ones(int(ok.sum()),np.float32),(np.flatnonzero(ok),idx[ok])),shape=(len(x),len(c))))
        X=sparse.hstack(parts,format='csc' if training else 'csr',dtype=np.float32)
        if not np.isfinite(X.data).all():raise InputVerificationError('Invalid RF encoded value')
        return X
    def diagnostics(self,columns):
        rows=[]
        for x,c,r in zip(columns,self.categories,self.ranges):
            if c is None:
                lo=float(np.mean(x<r[0]));hi=float(np.mean(x>r[1]));rows.append({'below':lo,'above':hi,'outside':lo+hi})
            else:rows.append({'unknown':float(np.mean(~np.isin(np.asarray(x,dtype=np.int64),c)))})
        return rows

@dataclass(eq=False)
class Fold:
    train:np.ndarray
    test:np.ndarray
    encoder:Encoder
    Xtrain:object
    Xtest:object
    seed:int


def prepare_folds(s,folds):
    result=[]
    for i,(a,b) in enumerate(folds):
        cols=[x[a] for x in s.columns];enc=Encoder.fit(cols,s.kinds)
        result.append(Fold(a,b,enc,enc.transform(cols,training=True),enc.transform([x[b] for x in s.columns]),StreamKey(s.phase,Mechanism.RF_TRAIN,extra=(i+1,)).seed32()))
    return tuple(result)


def rf_worker_identity(workers):
    """Bind new parallel artifacts to ordered prediction; preserve serial keys."""
    return {"workers":workers, **({"prediction_order":"serial-estimator-v1"} if workers!=1 else {})}


def _new_forest(X,params,seed,workers=1,*,n_estimators=None):
    return RandomForestClassifier(n_estimators=params.n_estimators if n_estimators is None else n_estimators,max_depth=params.max_depth,max_features=max(1,int(np.floor(params.alpha*X.shape[1]))),min_samples_split=params.min_samples_split,min_samples_leaf=params.min_samples_leaf,criterion='gini',bootstrap=True,max_samples=None,class_weight=None,oob_score=False,ccp_alpha=0,random_state=seed,n_jobs=workers)


def train(X,y,params,seed,workers=1):
    rf=_new_forest(X,params,seed,workers)
    rf.fit(X,y)
    # Tree fitting may run concurrently; summation of predicted probabilities
    # must follow estimator order, exactly as in the reference single-worker RF.
    return rf.set_params(n_jobs=1)


def probabilities(model,X,K):
    K=integer(K,'RF class count');classes=np.asarray(model.classes_)
    if K<1 or classes.ndim!=1 or not len(classes) or classes.dtype.kind not in 'iu' or np.any(classes<0) or np.any(classes>=K) or len(np.unique(classes))!=len(classes):raise IntegrityError('Invalid RF model class axis')
    # Also guard externally supplied or previously loaded parallel forests.
    # A shallow copy avoids changing the caller's model or its fitted trees.
    if isinstance(model,RandomForestClassifier) and model.n_jobs!=1:
        model=copy(model).set_params(n_jobs=1)
    raw=np.asarray(model.predict_proba(X),dtype=np.float64)
    return expand_probabilities(raw,classes,X.shape[0],K)


def expand_probabilities(raw,classes,n,K):
    """Expand the verified local class axis to the complete class axis."""
    K=integer(K,'RF class count');classes=np.asarray(classes)
    if K<1 or classes.ndim!=1 or not len(classes) or classes.dtype.kind not in 'iu' or np.any(classes<0) or np.any(classes>=K) or len(np.unique(classes))!=len(classes):raise IntegrityError('Invalid RF model class axis')
    raw=np.asarray(raw,dtype=np.float64)
    if raw.shape!=(n,len(classes)):raise IntegrityError('RF probability axis mismatch')
    p=np.zeros((n,K),dtype=np.float64);p[:,classes.astype(int)]=raw
    if not np.isfinite(p).all() or np.any(p< -1e-12) or np.any(p>1+1e-12) or np.any(abs(p.sum(axis=1)-1)>1e-10):raise NumericalError('Invalid RF probabilities')
    return p


def brier(y,p):
    y=np.asarray(y);p=np.asarray(p,dtype=np.float64)
    if y.ndim!=1 or y.dtype.kind not in 'iu' or p.ndim!=2 or len(y)==0 or len(y)!=len(p) or not p.shape[1] or np.any(y<0) or np.any(y>=p.shape[1]):raise IntegrityError('Invalid Brier class axis/rows')
    if not np.isfinite(p).all() or np.any(p < -1e-12) or np.any(p>1+1e-12) or np.any(abs(p.sum(axis=1)-1)>1e-10):raise NumericalError('Invalid Brier probability input')
    d=p.copy();d[np.arange(len(y)),y]-=1;return float(np.sum(d*d,dtype=np.float64)/len(y))


def cross_validate(s,params,prepared,*,workers=1,prefix_trainer=None,fold_callback=None,retain_models=True):
    K=len(s.class_codes);oof=np.full((len(s.y),K),np.nan);models=[];diagnostics=[]
    i=0
    for f in prepared:
        if fold_callback is None:
            model=train(f.Xtrain,s.y[f.train],params,f.seed,workers) if prefix_trainer is None else prefix_trainer.fit(i,s,f,params,workers);p=probabilities(model,f.Xtest,K)
        else:model,p=fold_callback(i,f,params)
        oof[f.test]=p
        if retain_models:models.append(model)
        diagnostics.append({'n_train':len(f.train),'n_test':len(f.test),'encoded_width':f.encoder.width,'effective_max_features':model.max_features,'training_class_counts':np.bincount(s.y[f.train],minlength=K).tolist(),'test_class_counts':np.bincount(s.y[f.test],minlength=K).tolist(),'predictor_diagnostics':f.encoder.diagnostics([x[f.test] for x in s.columns])})
        del f,p,model
        i+=1
    if not np.isfinite(oof).all():raise NumericalError('Incomplete OOF')
    labels=oof.argmax(axis=1);metrics={'brier':brier(s.y,oof),'oa':float(np.mean(labels==s.y)),'macro_f1':float(f1_score(s.y,labels,average='macro',zero_division=0)),'folds':diagnostics}
    return metrics,oof,tuple(models)


def objective_brier(s,params,prepared,*,workers=1,prefix_trainer=None,fold_callback=None):
    """TPE needs only the pooled OOF Brier score, not five live forests.

    Preserve fold order, row scatter, missing-class axis and the original
    Float64 Brier reduction. Durable callbacks still confirm the same model
    artifacts. The selected parameters are evaluated with full diagnostics
    and permutation importance by fit_phase_rf after TPE completes.
    """
    K=len(s.class_codes);oof=np.full((len(s.y),K),np.nan)
    i=0
    for f in prepared:
        if fold_callback is None:
            model=train(f.Xtrain,s.y[f.train],params,f.seed,workers) if prefix_trainer is None else prefix_trainer.fit(i,s,f,params,workers);p=probabilities(model,f.Xtest,K)
        else:model,p=fold_callback(i,f,params)
        oof[f.test]=p
        # Release this reference before the next fold is loaded/trained.
        # An explicitly enabled prefix trainer may retain its own references.
        del model,p,f
        i+=1
    if not np.isfinite(oof).all():raise NumericalError('Incomplete OOF')
    return brier(s.y,oof)


def _bytes_digest(a):
    a=np.ascontiguousarray(a)
    return (a.dtype.str,a.shape,hashlib.sha256(memoryview(a).cast('B')).hexdigest())


class FoldPrefixTrainer:
    """Opt-in, bounded in-memory warm prefixes for one TPE invocation.

    One last forest per fold, no cross-phase/alternative or persistent reuse.
    Returned models are owned by this trainer and may grow on later calls;
    never retain them as final or immutable scientific artifacts. Exact input
    bytes/axes, fold and encoder, nominal hyperparameters and seed are bound.
    """
    def __init__(self):self._models={};self.hits=0
    def clear(self):self._models.clear()
    def fit(self,i,s,f,p,workers=1):
        X=f.Xtrain;y=s.y[f.train];params=asdict(p);params.pop('n_estimators')
        key=configuration_digest({'phase':int(s.phase),'ids':s.ids,'kinds':s.kinds,'classes':s.class_codes,'fold':i,'train':_bytes_digest(f.train),'test':_bytes_digest(f.test),'cells':_bytes_digest(s.cell[f.train]),'years':_bytes_digest(s.years[f.train]),'y':_bytes_digest(y),'columns':[_bytes_digest(c[f.train]) for c in s.columns],'encoder':{'kinds':f.encoder.kinds,'categories':[None if a is None else _bytes_digest(a) for a in f.encoder.categories],'ranges':f.encoder.ranges},'X':{'format':X.format,'shape':X.shape,'data':_bytes_digest(X.data),'indices':_bytes_digest(X.indices),'indptr':_bytes_digest(X.indptr)},'seed':f.seed,'params':params,'workers':workers})
        old=self._models.pop(i,None)
        if old is not None and old[0]==key and len(old[1].estimators_)<=p.n_estimators:
            model=old[1]
            if len(model.estimators_)<p.n_estimators:
                model.set_params(warm_start=True,n_estimators=p.n_estimators,n_jobs=workers).fit(X,y)
                model.set_params(n_jobs=1)
                self.hits+=1
        else:model=train(X,y,p,f.seed,workers)
        self._models[i]=(key,model)
        return model
