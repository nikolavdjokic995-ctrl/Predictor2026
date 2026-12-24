"""All complete location-year rows, with a frozen predictor and class axis."""
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from prediktor_core.common.types import immutable_array
from prediktor_core.common.exceptions import InputVerificationError,InvariantViolationError
from prediktor_core.rng.streams import Phase,Mechanism,StreamKey
from prediktor_core.common.constants import REFERENCE_PROFILE

@dataclass(frozen=True,eq=False)
class Samples:
    phase:Phase
    ids:tuple
    kinds:tuple
    temporal:tuple
    class_codes:tuple
    columns:tuple
    y:np.ndarray
    cell:np.ndarray
    years:np.ndarray
    shape:tuple
    cell_size:float


def collect_samples(v,config):
    predictors=config.to_dict()['predictors'];ids=tuple(p['id'] for p in predictors);kinds=tuple(p['kind'] for p in predictors);temporal=tuple(p['temporal'] for p in predictors)
    data={(year,k):r for year,k,r in v.history_predictors};maps=dict(v.historical);columns=[[] for _ in ids];ys=[];cells=[];years=[]
    for year,m in v.rf_masks:
        ys.append(v.classes.encode(maps[year].values,m)[m]);cells.append(np.flatnonzero(m));years.append(np.full(int(m.sum()),year,dtype=np.int64))
        for j,k in enumerate(ids):columns[j].append(data[year,k].values[m].astype(np.float32 if kinds[j]=='continuous' else np.int64))
    return Samples(Phase[v.phase.upper()],ids,kinds,temporal,v.classes.codes,tuple(immutable_array(np.concatenate(x)) for x in columns),immutable_array(np.concatenate(ys)),immutable_array(np.concatenate(cells)),immutable_array(np.concatenate(years)),v.domains.grid.shape,v.domains.grid.cell_size_m)


def spatial_folds(s,profile=REFERENCE_PROFILE):
    b=max(1,int(np.floor(profile.rf_block_m/s.cell_size+.5)));ncols=s.shape[1];groups=(s.cell//ncols//b)*((ncols+b-1)//b)+(s.cell%ncols//b)
    if len(np.unique(groups))<profile.rf_folds:raise InputVerificationError('Insufficient spatial groups for configured CV')
    cv=StratifiedGroupKFold(n_splits=profile.rf_folds,shuffle=True,random_state=StreamKey(s.phase,Mechanism.RF_FOLDS).seed32())
    folds=tuple((immutable_array(a),immutable_array(b)) for a,b in cv.split(np.zeros(len(s.y)),s.y,groups))
    if any(not len(a) or not len(b) or np.intersect1d(groups[a],groups[b]).size for a,b in folds) or not np.array_equal(np.sort(np.concatenate([b for _,b in folds])),np.arange(len(s.y))):raise InvariantViolationError('Invalid spatial fold partition')
    return folds,immutable_array(groups)
