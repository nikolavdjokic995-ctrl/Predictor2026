"""Sequential TPE with verified, atomic ask/tell replay (Master §4.3/11.2).
Replay reconstructs Optuna study/sampler state in the same software environment;
no opaque pickle or assumption of portability across versions.
"""
import json,os,platform,tempfile,copy,time
from pathlib import Path
from dataclasses import asdict
import optuna,numpy as np,sklearn,scipy
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.common.exceptions import IntegrityError,NumericalError
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.rng.streams import StreamKey,Mechanism
from .training import RFParameters,canonical_pairs


def _valid_value(x):
    return type(x) in (int,float) and np.isfinite(x) and 0<=x<=2


def _load(path,key,trials):
    try:
        doc=json.loads(path.read_text(encoding='utf-8'))
        if set(doc)!= {'state','sha256'} or configuration_digest(doc['state'])!=doc['sha256']:raise IntegrityError('TPE journal checksum mismatch')
        state=doc['state']
        if set(state)!= {'schema','identity','trials','pending'} or state['schema']!=2 or state['identity']!=key or not isinstance(state['trials'],list) or len(state['trials'])>trials:raise IntegrityError('Incompatible TPE journal')
        for i,row in enumerate(state['trials']):
            if set(row)!= {'trial','parameters','value','cache_hit'} or type(row['trial']) is not int or row['trial']!=i or type(row['cache_hit']) is not bool or not _valid_value(row['value']):raise IntegrityError('Invalid committed TPE trial')
        pending=state['pending']
        if pending is not None and (set(pending)!= {'trial','parameters'} or type(pending['trial']) is not int or pending['trial']!=len(state['trials']) or len(state['trials'])>=trials):raise IntegrityError('Invalid pending TPE trial')
        return state
    except IntegrityError:raise
    except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:raise IntegrityError('Unreadable or incompatible TPE journal') from exc


def _save(path,state):
    path.parent.mkdir(parents=True,exist_ok=True)
    doc={'state':state,'sha256':configuration_digest(state)}
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix='.tpe-',delete=False) as f:
            tmp=Path(f.name);json.dump(doc,f,allow_nan=False);f.flush();os.fsync(f.fileno())
        # Windows may temporarily deny replacement while another process has
        # the journal open. Keep the previous verified checkpoint intact.
        # Retry publication only: never repeat ask/tell or the RF objective.
        for delay in (0.02,0.05,0.10,0.20,0.40,0.80,1.0,1.0,1.0,None):
            try:
                os.replace(tmp,path)
                break
            except OSError as exc:
                if delay is None or getattr(exc,'winerror',None) not in (5,32,33):raise
                time.sleep(delay)
        if os.name!='nt':
            fd=os.open(path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
            try:os.fsync(fd)
            finally:os.close(fd)
    finally:
        if tmp is not None:
            # A cleanup failure must not replace the original write error.
            try:tmp.unlink(missing_ok=True)
            except OSError:pass


def optimize(s,profile,objective,*,identity,journal=None,on_checkpoint=None):
    seed=StreamKey(s.phase,Mechanism.TPE).seed32()
    key=configuration_digest({'schema':2,'identity':identity,'profile':profile.to_dict(),'phase':int(s.phase),'seed':seed,'core':NUMERICAL_VERSION,'python':platform.python_version(),'optuna':optuna.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__})
    path=None if journal is None else Path(journal)
    state={'schema':2,'identity':key,'trials':[],'pending':None}
    if path is not None and path.exists():state=_load(path,key,profile.tpe_trials)
    def save():
        if path is not None:_save(path,state)
        if on_checkpoint is not None:on_checkpoint(copy.deepcopy(state))
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=profile.tpe_startup,n_ei_candidates=profile.tpe_ei_candidates,multivariate=False,group=False,constant_liar=False),pruner=optuna.pruners.NopPruner())
    cache={};pairs=canonical_pairs();pair_choices=[f'{a}:{b}' for a,b in pairs]
    for i in range(profile.tpe_trials):
        t=study.ask();n=t.suggest_categorical('n_estimators',[100,200,500]);depth=t.suggest_categorical('max_depth',[10,20,30,None]);alpha=t.suggest_categorical('alpha',[.3,.5,.7,1.]);a,b=map(int,t.suggest_categorical('split_leaf',pair_choices).split(':'));p=RFParameters(n,depth,alpha,a,b);md=asdict(p)
        if i<len(state['trials']):
            row=state['trials'][i]
            if row['trial']!=i or row['parameters']!=md or row['cache_hit']!=(p in cache):raise IntegrityError('TPE replay mismatch')
            value=float(row['value'])
            if p in cache and cache[p]!=value:raise IntegrityError('Inconsistent cached TPE objective')
            study.tell(t,value)
        else:
            pending={'trial':i,'parameters':md}
            if state['pending'] is not None and state['pending']!=pending:raise IntegrityError('Pending TPE replay mismatch')
            state['pending']=pending;save();value=cache[p] if p in cache else float(objective(p))
            if not _valid_value(value):raise NumericalError('Invalid TPE Brier objective')
            study.tell(t,value)
            state['trials'].append({**pending,'value':value,'cache_hit':p in cache});state['pending']=None;save()
        cache[p]=value
    if not state['trials'] or state['pending'] is not None:raise IntegrityError('Incomplete final TPE journal')
    best=min(state['trials'],key=lambda row:(row['value'],row['trial']))
    return RFParameters(**best['parameters']),state['trials']
