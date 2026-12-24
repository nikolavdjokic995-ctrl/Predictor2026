"""Technical progress, independent of scientific identities and outcomes.

Plans are estimates, not additional simulation requests. Only terminal ledger
records count as processed. Timing is observed controller wall time; crash
recovery may lose the last unflushed interval, never count offline time.
"""
import json
import time
from collections import Counter, defaultdict

GROUPS = {
    'verify': ('verify',),
    'base': ('base_ctmc',),
    'rf': ('rf_samples','rf_folds','rf_encoder_fold','rf_trial_objective','rf_screening_fold','rf_fold_model','rf_final_model','rf_permutation','rf_suitability_segment','rf'),
    'pilot': ('pilot',),
    'ensemble': ('bootstrap','flus'),
    'export': ('export',),
    'sensitivity_predictor': ('predictor_batch_plan','sensitivity_rf','predictor_batch_export'),
    'sensitivity_temporal': ('temporal_batch_plan','temporal_alternative','temporal_batch_summary'),
    'sensitivity_spatial': ('flus_oat_plan','flus_oat_export'),
}
STAGE_GROUP={stage: group for group,stages in GROUPS.items() for stage in stages}
# Technical display thresholds, not scientific convergence criteria.
MIN_ETA_TASKS = 20
MIN_ETA_SECONDS = 5.
DONE_STATES = ('COMPLETED','COMPLETED_WITH_WARNINGS')


class ProgressClock:
    def __init__(self, ledger, config, profile, phases, *, clock=time.monotonic):
        self.l=ledger; self.clock=clock; self.last=clock(); self.active=None
        self.db=ledger.db
        with ledger._transaction():
            self.db.execute('CREATE TABLE IF NOT EXISTS progress_groups(phase TEXT, name TEXT, planned INTEGER NOT NULL, elapsed REAL NOT NULL DEFAULT 0, closed INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(phase,name))')
            self.db.execute('CREATE TABLE IF NOT EXISTS progress_clock(id INTEGER PRIMARY KEY CHECK(id=1), elapsed REAL NOT NULL, phase TEXT, name TEXT)')
            self.db.execute('INSERT OR IGNORE INTO progress_clock VALUES(1,0,NULL,NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS progress_rf_screening_plan(phase TEXT PRIMARY KEY, digest TEXT NOT NULL, tasks INTEGER NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS progress_pilot_levels(phase TEXT PRIMARY KEY, levels TEXT NOT NULL)')
            d=config.to_dict(); K=len(d['predictors']); F=profile.rf_folds
            for phase in phases:
                H=1 if phase=='validation' else len(d['prediction']['target_years'])
                trials=profile.tpe_trials if phase=='validation' or ('validation' not in phases and 'validation_source' not in ledger.manifest()) else 0
                trial_tasks=trials if ledger.manifest().get('rf_execution_policy') else F*trials
                if phase=='validation' and ledger.manifest().get('rf_methodology',{}).get('protocol') in ('m12-screen-ledger-v1','m12-screen-ledger-v2-dedup'):trial_tasks=285
                plan=dict(verify=1,base=1,rf=4+F*(2+K*profile.permutation_repeats)+trial_tasks+H,pilot=3*profile.pilot_sizes[0],ensemble=profile.ensemble_size*(1+H),export=H)
                if d.get('schema_version')=='2.0':
                    from .plan_v2 import build_plan
                    pp=next(p for p in build_plan(config)['phases'] if p['phase']==phase)
                    for a in pp['analyses']:
                        if a['status']!='NOT_REQUESTED':
                            n=len(a['alternatives']);kind=a['analysis']
                            plan['sensitivity_'+kind]=1 if not n else (n+3 if kind=='temporal' else 2+n*(H*profile.ensemble_size+H+1+int(kind=='predictor')))
                            if kind=='predictor' and n and ledger.manifest().get('large_domain_resource_policy',{}).get('grouped_sensitivity'):
                                plan['sensitivity_predictor']+=n*(3+F*(2+(K-1)*profile.permutation_repeats)+H)
                self.db.executemany('INSERT OR IGNORE INTO progress_groups(phase,name,planned) VALUES(?,?,?)',[(phase,n,p) for n,p in plan.items()])
            self.db.execute('UPDATE progress_clock SET phase=NULL,name=NULL WHERE id=1')

    def tick(self, *, force=False):
        now=self.clock(); dt=max(0.,now-self.last)
        if not force and dt<1.:return
        with self.l._transaction():
            self.db.execute('UPDATE progress_clock SET elapsed=elapsed+? WHERE id=1',(dt,))
            if self.active is not None:
                self.db.execute('UPDATE progress_groups SET elapsed=elapsed+? WHERE phase=? AND name=? AND closed=0',(dt,*self.active))
        self.last=now

    def switch(self, phase, name):
        self.tick(force=True); self.active=(phase,name)
        with self.l._transaction():self.db.execute('UPDATE progress_clock SET phase=?,name=? WHERE id=1',self.active)

    def plan(self, phase, name, n):
        with self.l._transaction():self.db.execute('UPDATE progress_groups SET planned=? WHERE phase=? AND name=? AND closed=0',(int(n),phase,name))

    def rf_screening_plan(self, phase, plan, other_units):
        from prediktor_core.common.exceptions import IntegrityError
        n=int(plan['planned_tasks']);digest=plan['plan_digest']
        if not 0<n<=285:raise IntegrityError('Invalid RF screening task count')
        with self.l._transaction():
            row=self.db.execute('SELECT digest,tasks FROM progress_rf_screening_plan WHERE phase=?',(phase,)).fetchone()
            if row is not None and tuple(row)!=(digest,n):raise IntegrityError('RF screening plan changed on resume')
            self.db.execute('INSERT OR IGNORE INTO progress_rf_screening_plan VALUES(?,?,?)',(phase,digest,n))
            self.db.execute("UPDATE progress_groups SET planned=? WHERE phase=? AND name='rf' AND closed=0",(other_units+n,phase))

    def pilot_plan(self, phase, candidates, sizes):
        # Record the actual cumulative level targets; replay on resume must
        # not reset a previously reached level to the initial estimate.
        levels=[int(candidates)*int(n) for n in sizes] if candidates else []
        with self.l._transaction():
            existing=self.db.execute('SELECT levels FROM progress_pilot_levels WHERE phase=?',(phase,)).fetchone()
            self.db.execute('INSERT OR IGNORE INTO progress_pilot_levels VALUES(?,?)',(phase,json.dumps(levels)))
            if existing is None:
                # Older ledgers have no level metadata. Infer the minimum
                # reached target from their confirmed/registered pilot tasks.
                count=self.db.execute("SELECT count(*) FROM tasks WHERE json_extract(identity,'$.phase')=? AND json_extract(identity,'$.stage')='pilot'",(phase,)).fetchone()[0]
                target=next((n for n in levels if n>=count),levels[-1] if levels else 0)
                old=self.db.execute("SELECT planned FROM progress_groups WHERE phase=? AND name='pilot'",(phase,)).fetchone()[0]
                if count and old in levels:target=max(target,old)
                self.db.execute("UPDATE progress_groups SET planned=? WHERE phase=? AND name='pilot' AND closed=0",(target,phase))

    def close(self, phase, name, *, skipped=False):
        self.tick(force=True)
        with self.l._transaction():
            self.db.execute('UPDATE progress_groups SET closed=? WHERE phase=? AND name=?',(2 if skipped else 1,phase,name))
            if self.active==(phase,name):
                self.db.execute('UPDATE progress_clock SET phase=NULL,name=NULL WHERE id=1')
        if self.active==(phase,name):self.active=None

    def finish(self):
        self.tick(force=True)
        with self.l._transaction():self.db.execute('UPDATE progress_clock SET phase=NULL,name=NULL WHERE id=1')
        self.active=None


def expand_pilot(ledger, phase, n):
    # Called at the actual adaptive level boundary, before dispatch.
    if not ledger.db.execute("SELECT 1 FROM sqlite_master WHERE name='progress_groups'").fetchone():return
    with ledger._transaction():
        ledger.db.execute("UPDATE progress_groups SET planned=max(planned,?) WHERE phase=? AND name='pilot' AND closed=0",(int(n),phase))


def snapshot(db, state):
    rows=db.execute("SELECT identity,state,valid,outcome FROM tasks"); groups=defaultdict(Counter); details=defaultdict(Counter)
    for ident,status,valid,outcome in rows:
        t=json.loads(ident); phase=t['phase']; stage=t['stage']; group=STAGE_GROUP.get(stage)
        scenario=t['scenario']
        if group=='rf' and scenario.startswith('Predictor_'):
            group='sensitivity_predictor'
        if stage in ('flus','sensitivity_plan') and scenario not in ('reference','endpoint-reservation-v1'):
            group='sensitivity_predictor' if scenario.startswith('Predictor_') else ('sensitivity_spatial' if scenario in ('Neighborhood_5','Neighborhood_7','CARS_005','CARS_020') else None)
        if stage=='sensitivity_batch_summary':group='sensitivity_'+scenario
        for c in ([details[(phase,stage)]]+([groups[(phase,group)]] if group else [])):
            c['registered']+=1;c[status]+=1
            if status=='TERMINAL':
                c['valid']+=int(bool(valid));c['invalid']+=int(not valid)
                c['deviation']+=int(outcome=='COMPLETED_WITH_DEVIATION')
    result={'schema_version':2,'active':None,'observed_active_seconds':None,'overall_percent':None,'ETA':'Calculating','eta_seconds':None,'groups':[],'milestones':None,'current':None,'stages':[{'phase':p,'stage':s,**dict(c)} for (p,s),c in sorted(details.items())]}
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='progress_groups'").fetchone():return result
    elapsed,phase,name=db.execute('SELECT elapsed,phase,name FROM progress_clock WHERE id=1').fetchone()
    result['observed_active_seconds']=round(elapsed,2); result['active']=None if phase is None else {'phase':phase,'group':name}
    estimates=[]
    pilot_levels={}
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='progress_pilot_levels'").fetchone():
        pilot_levels={p:json.loads(raw) for p,raw in db.execute('SELECT phase,levels FROM progress_pilot_levels')}
    for p,n,plan,seconds,closed in db.execute('SELECT phase,name,planned,elapsed,closed FROM progress_groups'):
        c=groups[p,n]; done=c['TERMINAL']; registered=c['registered']; planned=done if closed else max(plan,registered)
        fraction=1. if closed else (min(1.,done/planned) if planned else 0.)
        # A full task count is not group completion: status is authoritative.
        estimates.append(dict(phase=p,group=n,planned=planned,processed=done,valid=c['valid'],invalid=c['invalid'],completed_with_deviation=c['deviation'],registered=registered,active_tasks=c['RUNNING'],status='SKIPPED' if closed==2 else 'COMPLETE' if closed else 'OPEN',fraction=fraction,observed_seconds=seconds))
    order={g:i for i,g in enumerate(GROUPS)}
    estimates.sort(key=lambda x:(x['phase']!='validation',order[x['group']]))
    # Global progress is a count of settled groups, NOT a runtime fraction.
    # Skipped groups are separately counted; no adaptive denominator changes.
    closed=sum(r['status']=='COMPLETE' for r in estimates)
    skipped=sum(r['status']=='SKIPPED' for r in estimates)
    result['milestones']={'completed':closed,'skipped':skipped,'total':len(estimates)}
    active_row=next((r for r in estimates if (r['phase'],r['group'])==(phase,name)),None)
    for row in estimates:
        left=max(0,row['planned']-row['processed']);secs=row['observed_seconds']
        # Only a conditional estimate for the active target, never a guess
        # from another phase, a tiny sample, or an already closed group.
        eta=None
        if (state=='RUNNING' and row is active_row and row['status']=='OPEN'
                and row['group'] in ('pilot','ensemble') and left
                and row['processed']>=MIN_ETA_TASKS and secs>=MIN_ETA_SECONDS):
            eta=max(.1,round(secs/row['processed']*left,1))
        row['eta_seconds']=eta
        row['observed_seconds']=round(secs,2)
        if row['group']=='pilot':
            levels=pilot_levels.get(row['phase'],[])
            if levels and row['planned'] in levels:
                row['pilot_level']={'index':levels.index(row['planned'])+1,'maximum':len(levels),
                                    'maximum_tasks':levels[-1], 'cumulative_targets':levels}
    result['groups']=estimates
    if state in DONE_STATES:
        result.update(overall_percent=100.,ETA='Complete',eta_seconds=0.,active=None)
    elif state=='FAILED':result['ETA']='Failed'
    else:
        if active_row is not None and active_row['status']=='OPEN':
            result['current']={k:active_row[k] for k in ('phase','group','processed','planned','status','eta_seconds')}
            if 'pilot_level' in active_row:result['current']['pilot_level']=active_row['pilot_level']
        if state=='RUNNING' and closed+skipped==len(estimates) and estimates:
            result['ETA']='Finalizing'
        elif state!='RUNNING':result['ETA']='N/A'
        elif any(r['status']=='OPEN' and r['group']=='pilot' for r in estimates):
            result['ETA']='Undetermined (adaptive pilot)'
        elif active_row is not None and active_row['eta_seconds'] is not None:
            # Export, final audit and report overhead are unmeasured. No
            # misleading whole-run ETA from the active target extrapolation.
            result['ETA']='Undetermined (current target only)'
    result['estimate_note']='Group count is not elapsed-time percentage. Current target ETA is conditional on observed average throughput; adaptive levels, replay, cache and final checks may change duration. Offline time is excluded.'
    return result
