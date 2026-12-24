"""M1.3 experimental conditional endpoint ranking; no state-RF cache reuse.
Training rows use source-year predictors and source-map neighborhood only.
Future scenario predictors are explicitly selected by the verified phase.
Scores are pooled historical endpoint scores, not calibrated forecasts.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import convolve
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.types import immutable_array, integer
from prediktor_core.common.exceptions import InputVerificationError, IntegrityError
from prediktor_core.rng.streams import Phase, StreamKey, Mechanism
from prediktor_core.flus.contracts import require_map, require_mask
from .samples import Samples, spatial_folds
from .training import Encoder, _new_forest, probabilities, brier, _bytes_digest
from .worker_budget import plan_rf_workers
from .optimization import optimize

PROTOCOL = 'm13-conditional-rf-v1'
# Separate RNG addresses from legacy state-RF tasks.
NAMESPACE = 1302

@dataclass(frozen=True, eq=False)
class TransitionSamples:
    rows: Samples
    origin: np.ndarray
    end_year: np.ndarray
    base_columns: int


def neighborhood(initial, mask, k):
    """Eight-neighbor fractions; exclude center, edges and LULC NoData."""
    a = require_map(initial, mask, k)
    kernel = np.ones((3,3), np.int16); kernel[1,1] = 0
    count = convolve(mask.astype(np.int16), kernel, mode='constant', cval=0)
    for j in range(k):
        num = convolve((a == j).astype(np.int16), kernel, mode='constant', cval=0)
        yield np.divide(num, count, out=np.zeros(a.shape, np.float32), where=count>0)


def collect(verified, config):
    """Pairwise complete cases, no target-year covariate in training rows."""
    preds = config.to_dict()['predictors']
    ids = tuple(p['id'] for p in preds); kinds = tuple(p['kind'] for p in preds)
    if len(set(ids)) != len(ids) or any(x.startswith('__m13_neighbor_') for x in ids):
        raise InputVerificationError('Invalid/reserved predictor identifier')
    maps = verified.historical; reg = verified.classes; k = reg.size
    years = [y for y,_ in maps]
    if len(years)<2 or years != sorted(set(years)) or years[-1] != verified.origin:
        raise InputVerificationError('Invalid conditional training window')
    data = {(y,i):r for y,i,r in verified.history_predictors}
    masks = dict(verified.rf_masks)
    columns = [[] for _ in range(len(ids)+k)]; src=[]; dst=[]; cells=[]; start=[]; end=[]
    for (y,a),(z,b) in zip(maps[:-1],maps[1:]):
        m = masks[y] & a.valid & b.valid
        if not m.any():
            raise InputVerificationError(f'No complete transition rows {y}-{z}')
        for c,(i,kind) in enumerate(zip(ids,kinds)):
            r = data[y,i]
            if np.any(m & ~r.valid): raise IntegrityError('Incomplete predictor on training mask')
            columns[c].append(r.values[m].astype(np.float32 if kind=='continuous' else np.int64))
        origin = reg.encode(a.values,a.valid)
        for j,n in enumerate(neighborhood(origin,a.valid,k)):
            columns[len(ids)+j].append(n[m])
        src.append(origin[m]); dst.append(reg.encode(b.values,m)[m]); cells.append(np.flatnonzero(m))
        start.append(np.full(int(m.sum()),y,np.int64)); end.append(np.full(int(m.sum()),z,np.int64))
    cat=lambda x: immutable_array(np.concatenate(x))
    s = Samples(Phase[verified.phase.upper()],ids+tuple(f'__m13_neighbor_{j}' for j in range(k)),kinds+('continuous',)*k,tuple(p['temporal'] for p in preds)+('source_neighborhood',)*k,reg.codes,tuple(cat(x) for x in columns),cat(dst),cat(cells),cat(start),verified.domains.grid.shape,verified.domains.grid.cell_size_m)
    return TransitionSamples(s,cat(src),cat(end),len(ids))


def sample_indices(t, indices, cap, fold_id):
    """Keep all changes; sample stays separately within source/year.
    Inverse inclusion weights correct stay undersampling in the fitted loss;
    they do not make RF scores calibrated or its bootstrap design-based.
    """
    s=t.rows; cap=integer(cap,'stay cap'); ix=np.asarray(indices)
    if cap<1 or ix.ndim!=1 or ix.dtype.kind not in 'iu' or not len(ix) or np.any(ix<0) or np.any(ix>=len(s.y)) or len(np.unique(ix))!=len(ix):
        raise InputVerificationError('Invalid conditional sample selection')
    picked=[]; weights=[]; diagnostics=[]
    for y in np.unique(s.years[ix]):
        for i in np.unique(t.origin[ix[s.years[ix]==y]]):
            rows=ix[(s.years[ix]==y)&(t.origin[ix]==i)]
            ch=rows[s.y[rows]!=i]; st=rows[s.y[rows]==i]; n=min(cap,len(st))
            rng=StreamKey(s.phase,Mechanism.RF_TRAIN,year=int(y),extra=(NAMESPACE,fold_id,int(i),0)).generator()
            take=np.sort(rng.choice(st,n,replace=False)) if len(st)>n else st
            picked.extend((ch,take)); weights.extend((np.ones(len(ch)),np.full(n,len(st)/n if n else 1.)))
            diagnostics.append(dict(origin=int(i),year=int(y),changes=len(ch),stays=len(st),sampled_stays=n))
    ix=np.concatenate(picked); w=np.concatenate(weights); order=np.argsort(ix,kind='stable')
    return ix[order],w[order],diagnostics


@dataclass(eq=False)
class ConditionalModel:
    encoder: Encoder
    forests: dict
    class_codes: tuple
    ids: tuple
    kinds: tuple
    diagnostics: dict
    mode: str


def fit(t, indices, params, *, cap, workers=1, fold_id=0, mode='conditional', boundary=None):
    """Train one forest per origin, or matched pooled-state reference.
    No observations for an origin => explicit persistence-only fallback.
    """
    if mode not in ('conditional','pooled'): raise InputVerificationError('Unknown RF mode')
    workers=integer(workers,'workers')
    if workers<1: raise InputVerificationError('Invalid RF workers')
    s=t.rows; ix,w,diag=sample_indices(t,indices,cap,fold_id)
    cols=[x[ix] for x in s.columns]; enc=Encoder.fit(cols,s.kinds)
    # Dense encoding avoids costly sparse tree fitting for continuous neighborhoods.
    X=enc.transform(cols,training=True).toarray(); forests={}; counts=[]
    for i in (range(len(s.class_codes)) if mode=='conditional' else [-1]):
        if boundary: boundary()
        use=np.flatnonzero(t.origin[ix]==i) if i>=0 else np.arange(len(ix))
        if not len(use):
            counts.append({'origin':i,'rows':0,'fallback':'persistence_only'}); continue
        seed=StreamKey(s.phase,Mechanism.RF_TRAIN,extra=(NAMESPACE,fold_id,i+1,1)).seed32()
        forest=_new_forest(X,params,seed,workers)
        forest.fit(X[use],s.y[ix[use]],sample_weight=w[use]); forest.set_params(n_jobs=1)
        forests[i]=forest
        counts.append({'origin':i,'rows':len(use),'destinations':forest.classes_.tolist(),'weighted_rows':float(w[use].sum())})
    if boundary: boundary()
    return ConditionalModel(enc,forests,s.class_codes,s.ids,s.kinds,{'sampling':diag,'models':counts,'sampled_rows':len(ix),'full_rows':len(indices)},mode)


def predict_rows(model, columns, origins, *, chunk_cells=65536, boundary=None):
    k=len(model.class_codes); a=np.asarray(origins); chunk_cells=integer(chunk_cells,'chunk_cells')
    if a.ndim!=1 or a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a>=k) or chunk_cells<1 or any(len(c)!=len(a) for c in columns):
        raise InputVerificationError('Invalid conditional prediction rows')
    p=np.zeros((len(a),k))
    for start in range(0,len(a),chunk_cells):
        if boundary: boundary()
        end=min(start+chunk_cells,len(a)); orig=a[start:end]
        X=model.encoder.transform([x[start:end] for x in columns]).toarray()
        for i in np.unique(orig):
            ids=np.flatnonzero(orig==i); f=model.forests.get(int(i) if model.mode=='conditional' else -1)
            if f is None: p[start+ids,i]=1.
            else: p[start+ids]=probabilities(f,X[ids],k)
    return p


def cv(t,folds,params,*,cap,workers=1,mode='conditional',boundary=None):
    s=t.rows; p=np.full((len(s.y),len(s.class_codes)),np.nan); details=[]
    for f,(a,b) in enumerate(folds,1):
        if np.intersect1d(s.cell[a],s.cell[b]).size: raise IntegrityError('Location leakage between folds')
        model=fit(t,a,params,cap=cap,workers=workers,fold_id=f,mode=mode,boundary=boundary)
        if np.isfinite(p[b]).any(): raise IntegrityError('Repeated CV test rows')
        p[b]=predict_rows(model,[x[b] for x in s.columns],t.origin[b],boundary=boundary)
        details.append({'fold':f,'rows':len(b),'brier':brier(s.y[b],p[b]),'sampled_rows':model.diagnostics['sampled_rows'],'missing_origins':[d['origin'] for d in model.diagnostics['models'] if d['rows']==0]})
    return brier(s.y,p),p,details


def fit_phase(verified,config,*,cap,parameters=None,profile=REFERENCE_PROFILE,workers=1,budget=None,journal=None,boundary=None,mode='conditional'):
    """Core phase adapter. Reuse encoder, folds, TPE journal, worker admission.
    No durable model serialization; old production controller remains untouched.
    """
    if budget is not None: workers=plan_rf_workers(budget,resume_workers=workers).workers
    t=collect(verified,config); s=t.rows; folds,groups=spatial_folds(s,profile)
    identity={'protocol':PROTOCOL,'mode':mode,'cap':cap,'workers':workers,'phase_input':verified.metadata['phase_input_digest'],'ids':s.ids,'kinds':s.kinds,'class_codes':s.class_codes,'arrays':[_bytes_digest(a) for a in (*s.columns,s.y,s.cell,s.years,t.origin,t.end_year)],'folds':[[_bytes_digest(a),_bytes_digest(b)] for a,b in folds]}
    if parameters is None:
        parameters,trials=optimize(s,profile,lambda p:cv(t,folds,p,cap=cap,workers=workers,mode=mode,boundary=boundary)[0],identity=identity,journal=journal,on_checkpoint=None if boundary is None else lambda _:boundary())
    else: trials=[]
    score,oof,details=cv(t,folds,parameters,cap=cap,workers=workers,mode=mode,boundary=boundary)
    model=fit(t,np.arange(len(s.y)),parameters,cap=cap,workers=workers,mode=mode,boundary=boundary)
    return model,{'protocol':PROTOCOL,'mode':mode,'identity':identity,'brier_cv':score,'folds':details,'trials':trials,'parameters':parameters.__dict__,'training':model.diagnostics,'intervals':[[int(y),int(z)] for y,z in sorted(set(zip(s.years,t.end_year)))], 'score_semantics':'pooled endpoint ranking; not calibrated future probability'}


def predict_phase(model,verified,config,target,*,chunk_cells=65536,boundary=None):
    if tuple(verified.classes.codes)!=model.class_codes or target not in verified.targets:
        raise InputVerificationError('Conditional prediction class axis/target mismatch')
    preds=config.to_dict()['predictors']; ids=tuple(p['id'] for p in preds); kinds=tuple(p['kind'] for p in preds); k=len(model.class_codes)
    if model.ids!=ids+tuple(f'__m13_neighbor_{j}' for j in range(k)) or model.kinds!=kinds+('continuous',)*k:
        raise InputVerificationError('Conditional prediction feature axis mismatch')
    m=require_mask(verified.domains.simulation_mask); a=require_map(verified.initial_lulc,m,k)
    data={(y,i):r for y,i,r in verified.future_predictors}; columns=[]
    for i,kind in zip(ids,kinds):
        r=data[target,i]
        if np.any(m&~r.valid): raise InputVerificationError('Missing future predictor')
        columns.append(r.values[m].astype(np.float32 if kind=='continuous' else np.int64))
    columns.extend(n[m] for n in neighborhood(a,m,k))
    p=predict_rows(model,columns,a[m],chunk_cells=chunk_cells,boundary=boundary)
    result=np.full((k,*m.shape),np.nan);result[:,m]=p.T
    return result,{'target':target,'predictor_diagnostics':model.encoder.diagnostics(columns),'dynamic_predictor_warning':any(p['temporal']!='static' for p in preds),'note':'source-year training covariates; verified target scenario covariates may shift score distribution; no calibrated duration model'}
