"""Experimental disk-backed RF tree groups (R10B7E).

Opt-in local RF tree grouping. Only locally generated trusted artifacts;
not a loader for external pickle files. Tested sklearn 1.8.0 only.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
from time import perf_counter
import joblib
import numpy as np
import sklearn
from prediktor_core.common.exceptions import InputVerificationError, IntegrityError, ResourceError
from prediktor_core.common.types import integer
from .training import _new_forest


def _digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


@dataclass(frozen=True)
class _Group:
    path: Path
    digest: str
    seeds: tuple


@dataclass(frozen=True)
class BatchedForest:
    """File-backed, single-output probability predictor; paths owned by caller."""
    classes_: np.ndarray
    max_features: int
    n_estimators: int
    _groups: tuple

    def _load(self, group):
        if not group.path.is_file() or _digest(group.path) != group.digest:
            raise IntegrityError('Missing or damaged RF scratch group')
        model = joblib.load(group.path)
        if (tuple(t.random_state for t in model.estimators_) != group.seeds
                or not np.array_equal(model.classes_, self.classes_)
                or model.max_features != self.max_features or model.n_jobs != 1):
            raise IntegrityError('RF scratch group identity mismatch')
        return model

    def predict_proba(self, X):
        return self.predict_proba_many((X,))[0]

    def predict_proba_many(self, matrices, *, boundary=None):
        """Reuse each verified group across a caller-bounded set of inputs.

        Each input keeps its own estimator-order Float64 sum. No averaging
        of partial forests, no persistent model cache, no changed seeds.
        """
        matrices = list(matrices)
        if not matrices:
            return []
        totals = None
        seen = 0
        for group in self._groups:
            if boundary is not None: boundary()
            model = self._load(group)
            if totals is None:
                matrices = [model._validate_X_predict(X) for X in matrices]
                totals = [np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
                          for X in matrices]
            for tree in model.estimators_:
                for X, total in zip(matrices, totals):
                    total += tree.predict_proba(X, check_input=False)
                seen += 1
            del tree, model
        if seen != self.n_estimators or totals is None:
            raise IntegrityError('Incomplete RF tree sequence')
        if boundary is not None: boundary()
        for total in totals: total /= seen
        return totals


def fit_groups(X, y, params, seed, *, batch_size, folder, workers=1, boundary=None, compress=0, before_store=None):
    """Write locally generated tree groups into an empty caller-owned folder.

    The caller owns cleanup and durable publication. Nothing is confirmed here.
    """
    if sklearn.__version__ != '1.8.0':
        raise InputVerificationError('Experimental batched RF requires sklearn 1.8.0')
    batch_size = integer(batch_size, 'RF batch size')
    workers = integer(workers, 'RF workers')
    seed = integer(seed, 'RF seed')
    y = np.asarray(y)
    if (batch_size < 1 or workers < 1 or seed < 0 or seed >= 2**32
            or y.ndim != 1 or y.dtype.kind not in 'iu' or not len(y)):
        raise InputVerificationError('Invalid batched RF input')
    if type(compress) is not int or compress not in (0,1):
        raise InputVerificationError('RF group compression must be 0 or 1')
    folder = Path(folder)
    if not folder.is_dir() or any(folder.iterdir()):
        raise IntegrityError('RF group directory must be empty')
    classes = np.unique(y)
    stream = np.random.RandomState(seed)
    expected = np.random.RandomState(seed).randint(np.iinfo(np.int32).max, size=params.n_estimators)
    groups = []
    max_features = None
    for start in range(0, params.n_estimators, batch_size):
        if boundary is not None: boundary()
        count = min(batch_size, params.n_estimators - start)
        model = _new_forest(X, params, stream, min(workers,count), n_estimators=count)
        model.fit(X, y)
        model.set_params(n_jobs=1)
        seeds = tuple(t.random_state for t in model.estimators_)
        if seeds != tuple(expected[start:start+count]) or not np.array_equal(model.classes_, classes):
            raise IntegrityError('Batched RF seed or class axis differs from reference')
        max_features = model.max_features
        path = folder / f'{start:08d}.joblib'
        if before_store is not None: before_store(folder, model)
        joblib.dump(model, path, compress=compress)
        groups.append(_Group(path, _digest(path), seeds))
        del model
    if boundary is not None: boundary()
    return BatchedForest(classes, max_features, params.n_estimators, tuple(groups))


@contextmanager
def fit_batched(X, y, params, seed, *, batch_size, workers=1, scratch_dir=None):
    """Fit scratch groups; clean up on normal exit or ordinary exceptions."""
    with TemporaryDirectory(prefix='predictor-rf-batches-', dir=scratch_dir) as folder:
        yield fit_groups(X, y, params, seed, batch_size=batch_size, workers=workers, folder=folder)


def objective_group_size(rows, params, batch_size):
    """Reuse the frozen full-tree payload allowance for objective-only fits.

    A binary tree with at most ``rows`` distinct training observations has
    at most 2*rows-1 nodes. The already chosen max_depth bounds the number
    further, and a leaf needs at least min_samples_leaf distinct observations
    (bootstrap multiplicities are weights, not additional observations).
    No occupancy assumption, sampling change or change to the search space.
    Keep durable model groups unchanged. The existing two-copy engineering
    allowance is a payload estimate, not a process memory quota.
    """
    rows=integer(rows,'RF training rows');batch_size=integer(batch_size,'RF batch size')
    if rows<1 or batch_size<1:raise InputVerificationError('Invalid RF objective group bound')
    full=2*rows-1
    leaves=max(1,rows//params.min_samples_leaf)
    if params.max_depth is not None:leaves=min(leaves,1<<params.max_depth)
    bound=2*leaves-1
    return max(batch_size,min(32,params.n_estimators,batch_size*full//bound))


def objective_probabilities_batched(X, y, Xtest, params, seed, K, *, batch_size, workers=1, boundary=None, adaptive=False, report=None, acceleration=None, fold_identity=None):
    """Experimental objective-only path: discard each trained tree group.

    No disk or model retention. Use the exact reference tree seed sequence and
    estimator-order Float64 accumulation. Intended for TPE, not selected
    durable model artifacts. Interruptions discard the whole uncommitted fold.
    """
    from prediktor_core.common.exceptions import NumericalError
    if sklearn.__version__ != '1.8.0':
        raise InputVerificationError('Experimental batched RF requires sklearn 1.8.0')
    batch_size=integer(batch_size,'RF batch size');workers=integer(workers,'RF workers')
    seed=integer(seed,'RF seed');K=integer(K,'RF class count')
    y=np.asarray(y)
    if (batch_size<1 or workers<1 or not 0<=seed<2**32 or K<1 or y.ndim!=1
            or y.dtype.kind not in 'iu' or not len(y) or np.any(y<0) or np.any(y>=K)):
        raise InputVerificationError('Invalid batched RF objective input')
    classes=np.unique(y);stream=np.random.RandomState(seed)
    expected=np.random.RandomState(seed).randint(np.iinfo(np.int32).max,size=params.n_estimators)
    frozen_batch=batch_size
    if adaptive:batch_size=objective_group_size(len(y),params,batch_size)
    raw=None;seen=0;fit_seconds=0.;predict_seconds=0.;groups=0
    started=perf_counter();representation='reference';reused=0;maximum_threads=0;largest_group=0;conversion_seconds=0.;cache_key=None
    if acceleration is not None:
        # The cache is per phase and scoped by the confirmed fold artifact.
        # Keep the ordinary path unchanged when this candidate is disabled.
        if boundary is not None:boundary()
        if acceleration.resource_reader().memory_bytes < acceleration.reserve_bytes+512*1024**2:
            acceleration.cache.clear()
        t=perf_counter();X,representation=acceleration.matrix(X,params,K);conversion_seconds=perf_counter()-t
        cache_key=acceleration.identity(fold_identity,seed,K,X.shape[1],params,representation)
        seen,raw=acceleration.cache.get(cache_key,params.n_estimators);reused=seen
        if raw is not None and (raw.shape!=(Xtest.shape[0],len(classes)) or raw.dtype!=np.float64 or not np.isfinite(raw).all()):
            raise IntegrityError('Invalid RF prefix cache array')
        if seen:stream.randint(np.iinfo(np.int32).max,size=seen)
    validated_test=None
    while seen<params.n_estimators:
        if boundary is not None:boundary()
        remaining=params.n_estimators-seen
        if acceleration is None:
            count=min(batch_size,remaining);threads=min(workers,count)
        else:
            # Stop at exact prefixes. The reduction order is never changed.
            remaining=min(remaining,min(n-seen for n in (100,200,500) if n>seen))
            extra=8*Xtest.shape[0]*len(classes)*2
            try:plan=acceleration.plan(len(y),X.shape[1],K,params,remaining,extra_bytes=extra)
            except ResourceError:
                if not acceleration.cache.bytes:raise
                acceleration.cache.clear();plan=acceleration.plan(len(y),X.shape[1],K,params,remaining,extra_bytes=extra)
            count=plan.group;threads=plan.workers
        start=seen;maximum_threads=max(maximum_threads,threads);largest_group=max(largest_group,count)
        t=perf_counter()
        model=_new_forest(X,params,stream,threads,n_estimators=count).fit(X,y)
        fit_seconds+=perf_counter()-t;groups+=1
        t=perf_counter()
        if (tuple(t.random_state for t in model.estimators_)!=tuple(expected[start:start+count])
                or not np.array_equal(model.classes_,classes)):
            raise IntegrityError('Batched objective seed or class axis differs from reference')
        if validated_test is None:validated_test=model._validate_X_predict(Xtest)
        if raw is None:raw=np.zeros((Xtest.shape[0],len(classes)),dtype=np.float64)
        for tree in model.estimators_:
            raw+=tree.predict_proba(validated_test,check_input=False);seen+=1
        del tree,model
        if acceleration is not None and seen in (100,200,500):
            if acceleration.resource_reader().memory_bytes >= acceleration.reserve_bytes+256*1024**2+raw.nbytes:
                acceleration.cache.put(cache_key,seen,raw)
        predict_seconds+=perf_counter()-t
    if seen!=params.n_estimators:raise IntegrityError('Incomplete RF objective tree sequence')
    if boundary is not None:boundary()
    raw/=seen
    result=np.zeros((Xtest.shape[0],K),dtype=np.float64);result[:,classes.astype(int)]=raw
    if not np.isfinite(result).all() or np.any(result < -1e-12) or np.any(result>1+1e-12) or np.any(abs(result.sum(axis=1)-1)>1e-10):
        raise NumericalError('Invalid RF probabilities')
    if report is not None:
        report({'rows':len(y),'test_rows':Xtest.shape[0],'trees':params.n_estimators,
                'frozen_group_size':frozen_batch,'objective_group_size':batch_size,
                'worker_limit':workers,'maximum_fit_threads':min(workers,batch_size,params.n_estimators),
                'groups':groups,'fit_seconds':fit_seconds,'prediction_seconds':predict_seconds,
                'total_seconds':perf_counter()-started,
                **({} if acceleration is None else {'representation':representation,'conversion_seconds':conversion_seconds,
                 'reused_trees':reused,'trained_trees':seen-reused,'cache_bytes':acceleration.cache.bytes,
                 'actual_maximum_fit_threads':maximum_threads,'actual_maximum_group_size':largest_group})})
    return result
