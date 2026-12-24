"""Read available analysis horizons from confirmed source metadata.
This is a UI admission hint, not an integrity audit; the postprocess command
rechecks the full source, environment and raster identities before calculation.
"""
from pathlib import Path
import json
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution.identity import TaskId
from prediktor_core.execution.project_snapshot import reject_archived, managed_writer
from prediktor_core.storage import Ledger
from prediktor_core.execution.admission import load_execution_project
from prediktor_core.execution.cross_run import environment_identity


def analysis_options(project,workdir):
    root=Path(workdir).resolve();reject_archived(root);config=load_execution_project(project)
    with managed_writer(root),Ledger(root/'Internal/Database') as l:
        l.db.execute('PRAGMA query_only=ON')
        if l.db.execute('SELECT state FROM lifecycle').fetchone()[0] not in ('COMPLETED','COMPLETED_WITH_WARNINGS'):raise IntegrityError('Choose a completed reference run.')
        manifest=l.manifest()
        from prediktor_core.execution.compatibility import require_compatible_producer
        require_compatible_producer(manifest)
        if manifest['config_digest']!=config.digest or manifest['environment']!=environment_identity():raise IntegrityError('Incompatible configuration or Core environment.')
        out={}
        for phase in ('validation','final'):
            t=TaskId(l.run,phase,'verify')
            if not l.db.execute('SELECT 1 FROM tasks WHERE key=? AND state=\'TERMINAL\'',(t.key,)).fetchone():continue
            v=l.confirmed(t);codes=v.metadata['class_codes'];years=[];spatial=[];quantities=[]
            for y in v.metadata['target_years']:
                t=TaskId(l.run,phase,'export',year=y)
                if not l.db.execute('SELECT 1 FROM tasks WHERE key=? AND state=\'TERMINAL\'',(t.key,)).fetchone():continue
                # Check metadata and the summary itself; not all large maps at this stage.
                row=l.task(t);ex=l.version_metadata(row['result'])
                if ex.task_key!=t.key or ex.kind!='result':raise IntegrityError('Invalid confirmed export pointer')
                f=next((x for x in ex.files if x['name']=='summary.json'),None)
                if f is None:continue
                from prediktor_core.inputs.identity import file_identity
                p=l.root/f['path'];h=file_identity(p)
                if p.resolve()!=p or h.sha256!=f['sha256'] or h.size_bytes!=f['size_bytes']:raise IntegrityError('Confirmed summary damaged')
                s=json.loads(p.read_text(encoding='utf-8'));years.append(y)
                if s.get('status')=='CTMC_ONLY':quantities.append(y)
                elif s.get('status')!='CTMC_UNAVAILABLE':
                    q=s.get('quantities',{}).get('classes',[])
                    if any(r.get('central',{}).get('base_ctmc') is not None or any(r['distributions'][k]['ha']['n']>0 for k in ('ctmc','target','flus')) for r in q):quantities.append(y)
                    if any(r['distributions']['flus']['ha']['n']>0 for r in q):spatial.append(y)
            if years:
                out[phase]={'class_codes':codes,'years':sorted(years),'quantity_years':sorted(quantities),'spatial_years':sorted(spatial)}
                if config.to_dict()['schema_version']=='2.0' and 'm11_plan_digest' in manifest and 'rf_methodology' not in manifest:
                    from prediktor_core.execution.plan_v2 import read_frozen_plan,build_plan,ANALYSES
                    frozen=read_frozen_plan(l)
                    spec=next((p for p in build_plan(config,requested=ANALYSES)['phases'] if p['phase']==phase),None)
                    if spec is not None and frozen['methodology_version']=='1.1':
                        out[phase]['sensitivity']=[{**a,'available':a['status']=='PENDING' and bool(spatial if a['analysis']!='temporal' else quantities),'availability_reason':a['reason'] or (None if (spatial if a['analysis']!='temporal' else quantities) else 'No confirmed compatible reference products')} for a in spec['analyses']]
                        out[phase]['predictors']=[p['id'] for p in config.to_dict()['predictors']]
                        out[phase]['origin']=spec['origin']
        return {'status':'ANALYSIS_OPTIONS','phases':out,'note':'Availability hint; full integrity and feasibility checks run before postprocessing.'}
