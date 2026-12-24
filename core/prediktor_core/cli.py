"""Module 1 CLI. Verification is not simulation readiness."""
import argparse
import json
import sys
from dataclasses import asdict
from . import __version__
from .inputs.identity import file_identity
from .common.exceptions import PrediktorError, NotImplementedStageError
from .common.constants import REFERENCE_PROFILE


def main(argv=None):
    parser = argparse.ArgumentParser(prog='prediktor', description='Predictor2026 Core — development controller')
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    v = sub.add_parser('validate-config', help='Validate JSON structure and basic semantic rules, not rasters'); v.add_argument('project')
    plan = sub.add_parser('plan-v2', help='Validate M1.1 configuration and print structural plan; does not execute'); plan.add_argument('project')
    mig = sub.add_parser('migrate-v2', help='Preview migration of v1 configuration and provenance; does not write files'); mig.add_argument('project'); mig.add_argument('--workflow', choices=('all','validation','final'), required=True); mig.add_argument('--sensitivity', choices=('predictor','temporal','spatial'), action='append', default=[])
    reg = sub.add_parser('class-registry', help='Read original class codes from historical raster descriptors; not verification'); reg.add_argument('project')
    pack = sub.add_parser('import-inputs', help='Copy prepared GeoTIFF inputs into the owned project, without preprocessing'); pack.add_argument('project'); pack.add_argument('--expected-digest')
    cp = sub.add_parser('save-project-as', help='Create verified independent project copy; eligible managed runs retain portable checkpoints'); cp.add_argument('project'); cp.add_argument('destination'); cp.add_argument('--expected-digest')
    h = sub.add_parser('hash-file', help='SHA-256 byte identity of one local file'); h.add_argument('file')
    sub.add_parser('profile', help='Print reference parameters')
    verify = sub.add_parser('verify', help='Read-only raster verification, optionally export manifests and masks'); verify.add_argument('project'); verify.add_argument('--phase', choices=('all','validation','final'), default='all'); verify.add_argument('--output', help='New directory for manifests and arrays (optional)')
    rp=sub.add_parser('resource-plan',help='Read-only large-domain workload scenario (not a memory guarantee)');rp.add_argument('project');rp.add_argument('--workflow',choices=('all','validation','final'));rp.add_argument('--large-domain-node-percent',type=int,required=True);rp.add_argument('--max-workers',type=int);rp.add_argument('--disk-reserve-mib',type=int);rp.add_argument('--rf-group-memory-mib',type=int,help='Experimental tree-group payload budget, not a RAM quota');rp.add_argument('--auto-rf-group',action='store_true',help='Choose ordinary or grouped RF using estimated available memory');rp.add_argument('--grouped-sensitivity',action='store_true',help='Explicit experimental grouped sensitivity admission');rp.add_argument('--staged-disk',action='store_true',help='Experimental grouped staged disk admission');rp.add_argument('--output-path',help='Optional output directory for read-only current resource comparison')
    for name in ('run','status','pause','resume','stop'):
        p = sub.add_parser(name, help='Development controller command (requires --workdir)'); p.add_argument('project'); p.add_argument('--workdir')
        if name in ('run','resume'):
            p.add_argument('--workflow',choices=('all','validation','final'),default=None)
            p.add_argument('--rf-strategy',choices=('reference','m12-ledger'),default='reference',help='Explicit M1.2 candidate opt-in (reference default)')
            p.add_argument('--allocation-strategy',choices=('reference','endpoint-reservation-v1'),default='reference')
            p.add_argument('--ctmc-solver',choices=('reference','newton_experimental'),default='reference')
            mode=p.add_mutually_exclusive_group()
            mode.add_argument('--parallel-worker-mib',type=int,help='Enable spawn batches with explicit peak memory estimate per worker (MiB)')
            mode.add_argument('--auto-workers',action='store_true',help='Enable measured spawn worker budgeting')
            mode.add_argument('--experimental-r10a9',action='store_true',help='Development only: combined measured CTMC scheduling and packed FLUS groups')
            mode.add_argument('--large-domain-node-percent',type=int,help='Experimental integrated mode; explicit RF tree-node occupancy scenario (1..100, not a model limit)')
            p.add_argument('--staged-disk',action='store_true');p.add_argument('--auto-rf-group',action='store_true');p.add_argument('--grouped-sensitivity',action='store_true')
            p.add_argument('--rf-group-memory-mib',type=int,help='Experimental tree-group payload budget in large-domain mode')
            p.add_argument('--large-domain-numba',action='store_true',help='Optional compiled bootstrap backend in large-domain mode')
            p.add_argument('--disk-reserve-mib',type=int,help='Enable conservative full-phase disk preflight with additional reserve (MiB)')
            p.add_argument('--max-workers',type=int,help='Technical cap for spawn batches')
            p.add_argument('--reuse-from',help='Trusted completed local run directory; reuse compatible confirmed units')
    launch=sub.add_parser('launch',help='Launch an independent local Core process')
    launch.add_argument('project');launch.add_argument('--workdir',required=True);launch.add_argument('--resume',action='store_true')
    launch.add_argument('--workflow',choices=('all','validation','final'),default=None);launch.add_argument('--reuse-from');launch.add_argument('--rf-strategy',choices=('reference','m12-ledger'),default='reference')
    launch.add_argument('--allocation-strategy',choices=('reference','endpoint-reservation-v1'),default='reference')
    launch.add_argument('--ctmc-solver',choices=('reference','newton_experimental'),default='reference')
    mode=launch.add_mutually_exclusive_group();mode.add_argument('--auto-workers',action='store_true');mode.add_argument('--parallel-worker-mib',type=int);mode.add_argument('--experimental-r10a9',action='store_true',help='Opt in to combined experimental execution')
    mode.add_argument('--large-domain-node-percent',type=int);launch.add_argument('--large-domain-numba',action='store_true')
    launch.add_argument('--staged-disk',action='store_true');launch.add_argument('--grouped-sensitivity',action='store_true');launch.add_argument('--auto-rf-group',action='store_true');launch.add_argument('--rf-group-memory-mib',type=int);launch.add_argument('--max-workers',type=int);launch.add_argument('--disk-reserve-mib',type=int)
    aux=sub.add_parser('launch-auxiliary',help='Detached sensitivity or postprocessing operation')
    aux.add_argument('project');aux.add_argument('--workdir',required=True);aux.add_argument('--output',required=True)
    aux.add_argument('--operation',choices=('sensitivity','postprocess','sensitivity-batch'),required=True);aux.add_argument('--scenario');aux.add_argument('--analysis',choices=('predictor','temporal','spatial'),action='append');aux.add_argument('--resume',action='store_true')
    aux.add_argument('--phase',choices=('validation','final'),default='final');aux.add_argument('--year',type=int,action='append');aux.add_argument('--groups');aux.add_argument('--zones');aux.add_argument('--zone-band',type=int,default=1);aux.add_argument('--kind',choices=('ctmc','target','flus'),action='append');aux.add_argument('--zone-code',type=int,action='append');aux.add_argument('--zone-systems',help='JSON file of named independent zone systems');aux.add_argument('--archive-zone-inputs',action='store_true')
    ipc=sub.add_parser('ipc-status',help='Read detached process ticket and durable run status');ipc.add_argument('--workdir',required=True)
    post=sub.add_parser('postprocess',help='Independent postprocessing of a completed reference run')
    post.add_argument('project');post.add_argument('--workdir',required=True);post.add_argument('--output',required=True)
    post.add_argument('--phase',choices=('validation','final'),default='final');post.add_argument('--year',type=int,action='append')
    post.add_argument('--groups',help='JSON object mapping group names to original class codes')
    post.add_argument('--kind',choices=('ctmc','target','flus'),action='append');post.add_argument('--zones');post.add_argument('--zone-band',type=int,default=1);post.add_argument('--zone-code',type=int,action='append');post.add_argument('--zone-systems',help='JSON file of named independent zone systems');post.add_argument('--archive-zone-inputs',action='store_true',help='Copy zone GeoTIFFs and local sidecars into the managed project')
    sen=sub.add_parser("sensitivity",help="Run or resume a separate sensitivity scenario from a trusted completed reference")
    sen.add_argument("project");sen.add_argument("--workdir",required=True);sen.add_argument("--scenario",required=True);sen.add_argument("--output",required=True);sen.add_argument("--resume",action="store_true")
    batch=sub.add_parser('sensitivity-batch',help='Run standard M1.1 analyses from a confirmed reference');batch.add_argument('project');batch.add_argument('--workdir',required=True);batch.add_argument('--output',required=True);batch.add_argument('--phase',choices=('validation','final'),default='final');batch.add_argument('--analysis',choices=('predictor','temporal','spatial'),action='append',required=True);batch.add_argument('--resume',action='store_true')
    report=sub.add_parser('report',help='Regenerate offline HTML from confirmed terminal run results')
    report.add_argument('--workdir',required=True)
    options=sub.add_parser('analysis-options',help='List confirmed phase and horizon choices for additional analyses')
    options.add_argument('project');options.add_argument('--workdir',required=True)
    zonescan=sub.add_parser('zone-registry',help='Read exact original zone codes from a prepared categorical raster');zonescan.add_argument('path');zonescan.add_argument('--band',type=int,default=1)
    args = parser.parse_args(argv)
    try:
        if args.command == 'zone-registry':
            from .postprocessing.zone_exports import scan_zone_codes
            out=scan_zone_codes(args.path,args.band)
        elif args.command == 'analysis-options':
            from .postprocessing.options import analysis_options
            out=analysis_options(args.project,args.workdir)
        elif args.command == 'report':
            from .reporting.summary import regenerate_report
            out=regenerate_report(args.workdir)
        elif args.command == 'resource-plan':
            from .execution.workload_resources import plan_workload,preview_admission
            policy,out=plan_workload(args.project,workflow=args.workflow,node_percent=args.large_domain_node_percent,max_workers=args.max_workers,disk_reserve_bytes=(512 if args.disk_reserve_mib is None else args.disk_reserve_mib)*1024**2,rf_group_memory_bytes=None if args.rf_group_memory_mib is None else args.rf_group_memory_mib*1024**2,auto_group=args.auto_rf_group,grouped_sensitivity=args.grouped_sensitivity,staged_disk=args.staged_disk)
            if args.output_path is not None:out['preview']=preview_admission(policy,out,args.output_path)
        elif args.command == 'launch':
            from .execution.ipc import launch
            out=launch(args.project,args.workdir,resume=args.resume,workflow=args.workflow,reuse_from=args.reuse_from,auto_workers=args.auto_workers,experimental_r10a9=args.experimental_r10a9,large_domain_node_percent=args.large_domain_node_percent,large_domain_numba=args.large_domain_numba,parallel_worker_mib=args.parallel_worker_mib,max_workers=args.max_workers,disk_reserve_mib=args.disk_reserve_mib,rf_group_memory_mib=args.rf_group_memory_mib,auto_rf_group=args.auto_rf_group,grouped_sensitivity=args.grouped_sensitivity,staged_disk=args.staged_disk,rf_strategy=args.rf_strategy,allocation_strategy=args.allocation_strategy,ctmc_solver=args.ctmc_solver)
        elif args.command == 'launch-auxiliary':
            from .execution.ipc import launch_auxiliary
            out=launch_auxiliary(args.project,args.workdir,args.output,operation=args.operation,scenario=args.scenario,resume=args.resume,phase=args.phase,years=args.year,groups=args.groups,zones=args.zones,zone_band=args.zone_band,kinds=args.kind,zone_codes=args.zone_code,zone_systems=args.zone_systems,archive_zone_inputs=args.archive_zone_inputs,analyses=args.analysis)
        elif args.command == 'ipc-status':
            from .execution.ipc import ipc_status
            out=ipc_status(args.workdir)
        elif args.command == 'save-project-as':
            from .execution.project_snapshot import save_project_as
            out=save_project_as(args.project,args.destination,args.expected_digest)
        elif args.command == 'import-inputs':
            from .inputs.project_import import import_project_inputs
            out=import_project_inputs(args.project,args.expected_digest)
        elif args.command == 'class-registry':
            from .inputs.class_registry import scan_registry
            out=scan_registry(args.project)
        elif args.command == 'plan-v2':
            from .config.project_v2 import load_project_v2
            from .execution.plan_v2 import build_plan
            out=build_plan(load_project_v2(args.project))
        elif args.command == 'migrate-v2':
            from .config.project_v2 import migrate_legacy
            config,audit=migrate_legacy(args.project,workflow=args.workflow,sensitivity=args.sensitivity)
            out={'status':'MIGRATION_PREVIEW','configuration':config.to_dict(),'audit':audit,'ready_for_simulation':False}
        elif args.command == 'validate-config':
            from .config.project import load_project
            p = load_project(args.project)
            out = {'status': 'CONFIG_VALID', 'raster_verification': 'NOT_PERFORMED', 'ready_for_simulation': False, 'config_sha256': p.digest, 'historical_years': p.historical_years, 'holdout_possible': p.has_holdout, 'warning': None if p.has_holdout else 'Two maps: no independent temporal validation'}
        elif args.command == 'verify':
            from .inputs.verification import verify_phase
            from .inputs.manifest import export_verification
            from .execution.admission import load_execution_project, verification_phases, capability_blockers, is_v2
            p=load_execution_project(args.project)
            names=verification_phases(p,args.phase)
            phases=[verify_phase(p,name) for name in names]
            out={'status':'INPUTS_VERIFIED','software_version':__version__,'ready_for_simulation':False,'holdout_possible':p.has_holdout,'phases':[x.manifest() for x in phases]}
            if is_v2(p):
                out['config_digest']=p.digest
                out['execution_blockers']=capability_blockers(p)
                out['workflow']=p.to_dict()['workflow']
                out['requires_compatible_validation']=out['workflow']=='final' and p.has_holdout
                if out['requires_compatible_validation']:
                    from .inputs.portable import portable_root
                    from .execution.validation_source import find_validation_source
                    if portable_root(p) is not None:
                        candidates,rejected=find_validation_source(p,p.reference_profile,all_candidates=True)
                        source=candidates[0] if candidates else None
                        out['validation_source_candidates']=candidates
                        out['validation_source']=source;out['validation_source_rejections']=rejected
                        out['requires_compatible_validation']=source is None
            if args.output: out['output_directory']=export_verification(phases,args.output)
        elif args.command == 'sensitivity-batch':
            from .sensitivity.posthoc import run_posthoc
            out=run_posthoc(args.project,args.workdir,args.output,phase=args.phase,analyses=args.analysis,resume=args.resume)
        elif args.command == 'sensitivity':
            from .sensitivity.workflow import run_sensitivity
            out=run_sensitivity(args.project,args.workdir,args.scenario,args.output,resume=args.resume)
        elif args.command == 'postprocess':
            from .postprocessing.workflow import run_postprocessing
            from .common.exceptions import ConfigurationError
            from pathlib import Path
            groups=None
            if args.groups is not None:
                from .config.project import _unique_object,_bad_constant
                try:groups=json.loads(Path(args.groups).read_text(encoding='utf-8-sig'),object_pairs_hook=_unique_object,parse_constant=_bad_constant)
                except (OSError,ValueError) as e:raise ConfigurationError('Cannot read class groups') from e
                if not isinstance(groups,dict) or any(not isinstance(x,list) for x in groups.values()):raise ConfigurationError('Expected group-name to class-code lists')
            zone_systems=None
            if args.zone_systems is not None:
                from .config.project import _unique_object,_bad_constant
                try:zone_systems=json.loads(Path(args.zone_systems).read_text(encoding='utf-8-sig'),object_pairs_hook=_unique_object,parse_constant=_bad_constant)
                except (OSError,ValueError) as e:raise ConfigurationError('Cannot read zone systems') from e
                if not isinstance(zone_systems,dict) or not zone_systems:raise ConfigurationError('Expected named zone systems')
            out=run_postprocessing(args.project,args.workdir,args.output,phase=args.phase,years=args.year,groups=groups,zone_path=args.zones,zone_band=args.zone_band,zone_codes=args.zone_code,kinds=args.kind or ('flus',),zone_systems=zone_systems,archive_zone_inputs=args.archive_zone_inputs)
        elif args.command == 'hash-file': out = asdict(file_identity(args.file))
        elif args.command == 'profile': out = REFERENCE_PROFILE.to_dict()
        elif args.command in ('run','status','pause','resume','stop') and args.workdir:
            if args.command in ('run','resume'):
                from .execution.controller import run_project
                from .execution.resources import WorkerBudget,AutoBudget,experimental_r10a9_budget
                from .common.exceptions import ResourceError
                if args.max_workers is not None and args.parallel_worker_mib is None and not args.auto_workers and not args.experimental_r10a9 and args.large_domain_node_percent is None:raise ResourceError('--max-workers requires a parallel mode')
                budget=experimental_r10a9_budget(max_workers=args.max_workers) if args.experimental_r10a9 else (AutoBudget(max_workers=args.max_workers) if args.auto_workers else (None if args.parallel_worker_mib is None else WorkerBudget(args.parallel_worker_mib*1024**2,max_workers=args.max_workers)))
                reserve=None if args.disk_reserve_mib is None else args.disk_reserve_mib*1024**2
                if args.large_domain_numba and args.large_domain_node_percent is None:raise ResourceError('--large-domain-numba requires large-domain mode')
                if args.rf_group_memory_mib is not None and args.large_domain_node_percent is None:raise ResourceError("--rf-group-memory-mib requires large-domain mode")
                if args.auto_rf_group and (args.large_domain_node_percent is None or args.rf_group_memory_mib is not None):raise ResourceError('--auto-rf-group requires large-domain mode without an explicit RF group budget')
                if args.grouped_sensitivity and (args.large_domain_node_percent is None or args.large_domain_numba or not (args.auto_rf_group or args.rf_group_memory_mib is not None)):
                    raise ResourceError('--grouped-sensitivity requires large-domain mode with automatic or explicit RF groups and the NumPy bootstrap backend')
                if args.staged_disk and args.large_domain_node_percent is None:raise ResourceError('--staged-disk requires grouped large-domain RF')
                from .execution.admission import admit_public_strategies, load_execution_project, admit_run, admit_rf_strategy
                admit_public_strategies(args.rf_strategy,args.allocation_strategy,worker_mode=bool(args.auto_workers or args.experimental_r10a9 or args.large_domain_node_percent is not None or args.parallel_worker_mib is not None),staged_disk=args.staged_disk,grouped_sensitivity=args.grouped_sensitivity,disk_reserve_mib=args.disk_reserve_mib)
                cfg=load_execution_project(args.project)
                _,phases,plan=admit_run(cfg,args.workflow)
                admit_rf_strategy(args.rf_strategy,phases,plan,reuse=args.reuse_from is not None,folds=cfg.reference_profile.rf_folds)
                from .execution.ctmc_policy import admit_ctmc_solver
                admit_ctmc_solver(args.ctmc_solver,args.rf_strategy,reuse=args.reuse_from is not None,sensitivity=args.grouped_sensitivity)
                if args.command=='resume':
                    from .execution.rf_resume import check_resume_strategy
                    check_resume_strategy(args.workdir,args.rf_strategy,args.allocation_strategy,args.ctmc_solver)
                extra={}
                if args.large_domain_node_percent is not None:
                    from .execution.workload_resources import plan_workload
                    frozen_batch=None
                    auto=args.auto_rf_group
                    if auto and args.command=='resume':
                        from .execution.large_domain_resources import saved_group_batch
                        frozen_batch=saved_group_batch(args.workdir);auto=False
                    policy,_=plan_workload(args.project,workflow=args.workflow,node_percent=args.large_domain_node_percent,max_workers=args.max_workers,disk_reserve_bytes=512*1024**2 if reserve is None else reserve,rf_group_memory_bytes=None if args.rf_group_memory_mib is None else args.rf_group_memory_mib*1024**2,auto_group=auto,frozen_group_batch=frozen_batch,grouped_sensitivity=args.grouped_sensitivity,staged_disk=args.staged_disk)
                    extra=dict(large_domain_resources=policy,large_domain_fast_flus=not args.grouped_sensitivity and args.allocation_strategy=="reference",large_domain_bootstrap_backend='numba' if args.large_domain_numba else 'numpy');reserve=None
                out=run_project(args.project,args.workdir,resume=args.command=='resume',budget=budget,reuse_from=args.reuse_from,disk_reserve_bytes=reserve,workflow=args.workflow,rf_strategy=args.rf_strategy,allocation_strategy=args.allocation_strategy,ctmc_solver=args.ctmc_solver,**extra)
            elif args.command=='status':
                from .execution.status_reader import read_status
                out=read_status(args.workdir)
            else:
                from .execution.controller import request_control
                out=request_control(args.workdir,args.command)
        else: raise NotImplementedStageError(f'{args.command}: specify --workdir for development controller')
        print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False)); return 2 if out.get('state')=='FAILED' and args.command in ('run','resume') else 0
    except PrediktorError as e:
        print(json.dumps({'status': 'ACTION_REQUIRED', 'error_type': type(e).__name__, 'message': str(e)}, ensure_ascii=False), file=sys.stderr); return 2
