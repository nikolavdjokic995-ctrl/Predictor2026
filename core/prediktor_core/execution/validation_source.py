"""R7C automatic selection of a confirmed nominal validation in the owned project.
Only frozen RF hyperparameters are transferred. Never select by holdout score.
The source run name is relative to the managed Results directory.
"""
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import json,re,sqlite3
from prediktor_core.common.exceptions import IntegrityError,InputVerificationError,PrediktorError
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.inputs.portable import portable_root,input_inventory
from prediktor_core.inputs.verification import verify_phase,evaluation_inputs
from prediktor_core.random_forest import RFParameters
from prediktor_core.storage import Ledger
from .identity import TaskId
from .cross_run import CrossRunReuse,environment_identity
from .compatibility import compatible_producer
from .admission import load_execution_project
from .lifecycle import artifact_path

CONTRACT='managed_validation_source_v1'
RUN=re.compile(r'Run_\d{4,}')


def _source_paths(root,name):
    if not isinstance(name,str) or not RUN.fullmatch(name):raise IntegrityError('Invalid managed validation run name')
    path=root/'Results'/name;cfg=root/'Run_configs'/(name+'.json');db=path/'Internal/Database'
    if any(p.resolve()!=p or p.is_symlink() for p in (path,cfg,db,db/'ledger.sqlite3')):raise IntegrityError('Linked validation source')
    if (path/'Relocated_run.json').exists():raise IntegrityError('Archived validation source')
    return path,cfg,db


def _inspect(root,name,profile,v,observed):
    path,cfg,db=_source_paths(root,name)
    if not cfg.is_file() or not (db/'ledger.sqlite3').is_file():raise IntegrityError('Missing validation snapshot or ledger')
    # Cheap screening without acquiring a writer lock on an active/incomplete run.
    with closing(sqlite3.connect((db/'ledger.sqlite3').as_uri()+'?mode=ro',uri=True)) as conn:
        state=conn.execute('SELECT state FROM lifecycle').fetchone()
        if not state or state[0] not in ('COMPLETED','COMPLETED_WITH_WARNINGS'):raise IntegrityError('Validation source not completed')
    with Ledger(db) as old:
        old.db.execute('PRAGMA query_only=ON');m=old.manifest()
        if m.get('workflow') not in ('all','validation'):raise IntegrityError('No nominal validation phase')
        if not compatible_producer(m) or m.get('environment')!=environment_identity() or configuration_digest(m.get('profile'))!=configuration_digest(profile.to_dict()):raise IntegrityError('Validation source environment/profile differs')
        source_config=load_execution_project(cfg)
        if portable_root(source_config)!=root or source_config.digest!=m.get('config_digest') or input_inventory(source_config,root)!=m.get('portable_inputs'):
            raise IntegrityError('Validation source snapshot or input inventory differs')
        # Full ledger/plan/artifact integrity, not merely the presence of output files.
        CrossRunReuse(old)
        def confirmed(stage,year=0):
            t=TaskId(old.run,'validation',stage,year=year)
            row=old.db.execute('SELECT state,valid FROM tasks WHERE key=?',(t.key,)).fetchone()
            if row is None or row['state']!='TERMINAL' or not row['valid']:raise IntegrityError('Missing confirmed validation '+stage)
            return old.confirmed(t)
        verified=confirmed('verify')
        if verified.metadata.get('phase_input_digest')!=v.metadata['phase_input_digest']:raise IntegrityError('Validation phase inputs differ')
        rf=confirmed('rf')
        if rf.metadata.get('phase')!='validation' or rf.metadata.get('phase_input_digest')!=v.metadata['phase_input_digest'] or not rf.metadata.get('trials'):raise IntegrityError('No tuned nominal validation RF')
        params=RFParameters(**rf.metadata['parameters']);e=confirmed('export',v.targets[0])
        if configuration_digest(e.metadata.get('observed_identity'))!=configuration_digest(observed):raise IntegrityError('Validation holdout differs')
        report=json.loads(artifact_path(old,e,'validation.json').read_text(encoding='utf-8'))
        if not report.get('n_v') or not report.get('per_id') or report.get('modal') is None:raise IntegrityError('No evaluable spatial validation')
        if configuration_digest(report.get('observed_identity'))!=configuration_digest(observed):raise IntegrityError('Validation report holdout differs')
        return {'contract':CONTRACT,'source_name':name,'run':old.run,'manifest':old.manifest_digest,'rf_digest':rf.digest,'export_digest':e.digest,
                'validation_phase_digest':v.metadata['phase_input_digest'],'parameters':asdict(params)}


def find_validation_source(config,profile,*,exclude=None,pinned=None,all_candidates=False):
    """Latest compatible numeric run ID, or exact pinned reference. No score ranking."""
    root=portable_root(config)
    if root is None:raise InputVerificationError('Automatic validation selection requires imported managed project inputs')
    v=verify_phase(config,'validation');observed=evaluation_inputs(config,v)[0].metadata()
    if pinned is not None:
        if not isinstance(pinned,dict) or pinned.get('contract')!=CONTRACT:raise IntegrityError('Invalid pinned validation source')
        name=pinned.get('source_name')
        if name==exclude:raise IntegrityError('Validation source cannot be the destination')
        try:found=_inspect(root,name,profile,v,observed)
        except (PrediktorError,OSError,sqlite3.Error,ValueError,KeyError,TypeError) as e:raise IntegrityError('Pinned validation source unavailable: '+str(e)) from e
        if configuration_digest(found)!=configuration_digest(pinned):raise IntegrityError('Pinned validation source identity changed')
        return found,[]
    base=root/'Results';rejected=[];candidates=[]
    if not base.is_dir():return ([] if all_candidates else None),rejected
    if base.resolve()!=base:raise IntegrityError('Linked Results directory')
    names=sorted((p.name for p in base.iterdir() if RUN.fullmatch(p.name) and p.name!=exclude),key=lambda n:(int(n[4:]),n),reverse=True)
    for name in names:
        try:
            found=_inspect(root,name,profile,v,observed)
            if not all_candidates:return found,rejected
            candidates.append(found)
        except (PrediktorError,OSError,sqlite3.Error,ValueError,KeyError,TypeError) as e:rejected.append({'run':name,'reason':str(e)})
    return (candidates if all_candidates else None),rejected


def read_resume_source(workdir):
    path=Path(workdir)/'Internal/Database/ledger.sqlite3'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        raw,digest=db.execute('SELECT manifest,digest FROM run_info').fetchone()
    m=json.loads(raw)
    if configuration_digest(m)!=digest:raise IntegrityError('Run manifest invalid')
    return m.get('validation_source')


def pin_path(config):return config.path.with_suffix('.validation_source.json')


def read_pin(config):
    path=pin_path(config)
    from prediktor_core.config.project import _unique_object,_bad_constant
    if path.resolve()!=path or path.is_symlink():raise IntegrityError('Linked validation source pin')
    try:raw=json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=_unique_object,parse_constant=_bad_constant)
    except (OSError,ValueError) as e:raise IntegrityError('Invalid validation source pin') from e
    if not isinstance(raw,dict) or raw.get('contract')!=CONTRACT:raise IntegrityError('Invalid validation source pin')
    return raw
