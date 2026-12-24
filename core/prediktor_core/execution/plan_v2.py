"""Deterministic pre-execution plan for M1.1; not an execution engine.
Separate requested/eligible from actual numerical success. Phase 4 consumes
these scenarios; phase 5 consumes spatial rules. No estimated ETA or PASS.
"""
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.exceptions import ConfigurationError
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.execution.identity import TaskId,cache_key
from prediktor_core import NUMERICAL_VERSION

OAT=(('Neighborhood_5',5,.10),('Neighborhood_7',7,.10),('CARS_005',3,.05),('CARS_020',3,.20))
ANALYSES=('predictor','temporal','spatial')


def build_plan(config, *, requested=None):
    d=config.to_dict()
    if d.get('schema_version')!='2.0': raise ConfigurationError('M1.1 planner requires a v2 configuration')
    selected=d['sensitivity'] if requested is None else requested
    if any(k not in ANALYSES for k in selected) or len(set(selected))!=len(selected):
        raise ConfigurationError('Invalid sensitivity selection')
    years=config.historical_years; workflow=d['workflow']; profile=REFERENCE_PROFILE
    phases=('validation','final') if workflow=='all' else (workflow,)
    result=[]
    for phase in phases:
        history=years[:-1] if phase=='validation' else years
        targets=(years[-1],) if phase=='validation' else tuple(sorted(d['prediction']['target_years']))
        intervals=list(zip(history[:-1],history[1:])); analyses=[]
        for kind in ANALYSES:
            status='NOT_REQUESTED'; reason=None; alternatives=[]
            if kind in selected:
                status='PENDING'
                if kind=='predictor':
                    if len(d['predictors'])<2: status='NOT_APPLICABLE'; reason='At least two predictors are required'
                    else: alternatives=[{'id':f'Predictor_{i:04d}','exclude':p['id']} for i,p in enumerate(d['predictors'],1)]
                elif kind=='temporal':
                    if len(intervals)<2: status='NOT_APPLICABLE'; reason='At least two phase calibration intervals are required'
                    else: alternatives=[{'id':f'LOIO_{i:04d}','omit_interval':list(iv),'retain_intervals':[list(x) for j,x in enumerate(intervals) if j!=i-1]} for i,iv in enumerate(intervals,1)]
                else: alternatives=[{'id':n,'neighborhood':m,'cars_mu':mu} for n,m,mu in OAT]
            analyses.append({'analysis':kind,'status':status,'reason':reason,'alternatives':alternatives,
                'planned_alternative_units':len(alternatives)*len(targets)*(1 if kind=='temporal' else profile.ensemble_size),
                'unit_type':'nominal_ctmc_projection' if kind=='temporal' else 'flus_realization',
                'requires_verified_reference':True})
        result.append({'phase':phase,'origin':history[-1],'history':list(history),'targets':list(targets),
                       'intervals':[list(x) for x in intervals],'analyses':analyses})
    out={'plan_schema':1,'methodology_version':'1.1','config_digest':config.digest,'profile':profile.to_dict(),
         'workflow':workflow,'requires_compatible_validation':workflow=='final' and config.has_holdout,
         'status':'PLAN_CREATED','ready_for_simulation':False,'phases':result,
         'note':'Structural plan only; numerical feasibility and reference availability not checked.'}
    out['plan_digest']=configuration_digest(out)
    return out


def alternative_task(run, *, phase, analysis, alternative, year, realization, reference_identity, parameters, environment):
    """Identity includes scenario configuration, verified reference and versions.
    This is NOT an RNG key. Realization ID stays paired with nominal RNG address.
    """
    if analysis not in ANALYSES or not reference_identity or not environment:
        raise ConfigurationError('Verified reference and environment identities required')
    if not isinstance(alternative,dict) or not isinstance(alternative.get('id'),str):
        raise ConfigurationError('Invalid alternative')
    if type(realization) is not int or (analysis=='temporal' and realization!=0) or (analysis!='temporal' and not 1<=realization<=REFERENCE_PROFILE.ensemble_size):
        raise ConfigurationError('Invalid realization ID for analysis')
    key=cache_key('sensitivity_'+analysis,inputs={'reference':reference_identity,'phase':phase,'year':year,'realization':realization},
                  parameters={'scenario':alternative,'parameters':parameters,'methodology':'1.1'},versions={'core':NUMERICAL_VERSION,'environment':environment})
    return TaskId(run,phase,'sensitivity_'+analysis,realization=realization,year=year,scenario=alternative['id'],variant=key),key


def freeze_plan(ledger, config):
    """Persist the exact plan in the controller-owned ledger before dispatch.

    Caller must create the ledger with the matching v2 configuration digest.
    Existing plans are immutable; a mismatch requires a new run. This is only
    registration of intent, not status/progress for completed analyses.
    """
    from prediktor_core.common.exceptions import IntegrityError
    from prediktor_core.inputs.identity import canonical_json_bytes
    plan=build_plan(config)
    if ledger.manifest().get('config_digest')!=config.digest or ledger.manifest().get('m11_plan_digest',plan['plan_digest'])!=plan['plan_digest']:
        raise IntegrityError('Run manifest does not match v2 configuration')
    payload=canonical_json_bytes(plan).decode('ascii')
    with ledger._transaction():
        ledger.db.execute('CREATE TABLE IF NOT EXISTS m11_plan(id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL, digest TEXT NOT NULL)')
        old=ledger.db.execute('SELECT payload,digest FROM m11_plan WHERE id=1').fetchone()
        if old is None:
            ledger.db.execute('INSERT INTO m11_plan VALUES(1,?,?)',(payload,plan['plan_digest']))
        elif tuple(old)!=(payload,plan['plan_digest']):
            raise IntegrityError('Frozen M1.1 plan changed; create a new run')
    return plan


def read_frozen_plan(ledger):
    return read_plan_snapshot(ledger.db,ledger.manifest())


def read_plan_snapshot(db,manifest):
    """Read-only identity validation, also usable by IPC status readers."""
    import json
    from prediktor_core.common.exceptions import IntegrityError
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='m11_plan'").fetchone():
        raise IntegrityError('Missing frozen M1.1 plan')
    row=db.execute('SELECT payload,digest FROM m11_plan WHERE id=1').fetchone()
    if row is None: raise IntegrityError('Missing frozen M1.1 plan')
    try:
        p=json.loads(row[0]); digest=p.pop('plan_digest')
        if digest!=row[1] or configuration_digest(p)!=digest or p['config_digest']!=manifest.get('config_digest') or digest!=manifest.get('m11_plan_digest',digest):
            raise IntegrityError('Frozen M1.1 plan identity mismatch')
        p['plan_digest']=digest
        return p
    except (KeyError,TypeError,ValueError) as e: raise IntegrityError('Invalid frozen M1.1 plan') from e
