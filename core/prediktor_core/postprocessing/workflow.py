"""Independent postprocessing of a frozen, confirmed reference ensemble.
No calls to RF fitting, CTMC optimization, or FLUS simulation. Source ledger
is locked against writers and query-only during reconstruction and export.
"""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os
import numpy as np
from prediktor_core import __version__
from prediktor_core.common.constants import ReferenceProfile
from prediktor_core.common.exceptions import IntegrityError, ConfigurationError
from prediktor_core.common.statuses import RealizationStatus as RS
from prediktor_core.execution.admission import load_execution_project
from prediktor_core.inputs.verification import verify_phase
from prediktor_core.inputs.identity import file_identity, configuration_digest
from prediktor_core.storage import Ledger
from prediktor_core.execution.identity import TaskId
from prediktor_core.execution.lifecycle import artifact_path
from prediktor_core.execution.durable import restore_bootstrap
from prediktor_core.execution.cross_run import environment_identity
from prediktor_core.bootstrap import BootstrapRunner, from_verified
from prediktor_core.rng.streams import Phase
from prediktor_core.ctmc import largest_remainder
from prediktor_core.flus import require_map
from prediktor_core.flus.simulation import FLUSResult
from prediktor_core.ensemble.execution import EnsembleResult, Member
from prediktor_core.ensemble.products import distribution
from prediktor_core.ctmc.report import plain
from .paired_quantities import aggregate_classes, paired_year_quantities, class_groups, group_metadata, _group_summary
from .group_exports import nominal_groups, write_group_csvs
from .zonal import summarize_zone_snapshot
from .zone_exports import zone_requests, load_zone_snapshot, verify_zone_files, write_zone_csvs


def _confirmed(l,t):
    v=l.confirmed(t)
    if v is None:raise IntegrityError('Missing confirmed source task: '+t.stage)
    return v


def restore_reference(l,config,phase,*,allow_point_only=False):
    """Caller holds source ledger lock; no scientific compute or writes."""
    if phase not in ('validation','final') or (phase=='validation' and not config.has_holdout):
        raise ConfigurationError('Requested phase unavailable')
    manifest=l.manifest()
    from prediktor_core.execution.compatibility import require_compatible_producer
    require_compatible_producer(manifest)
    if manifest['config_digest']!=config.digest or manifest['environment']!=environment_identity():
        raise IntegrityError('Source configuration or environment differs')
    if l.db.execute('SELECT state FROM lifecycle').fetchone()[0] not in ('COMPLETED','COMPLETED_WITH_WARNINGS'):
        raise IntegrityError('Postprocessing requires completed source run')
    a=l.audit()
    if a['damaged'] or a['task_errors'] or a['running_tasks'] or a['sqlite_integrity']!=['ok'] or a['foreign_key_violations']:
        raise IntegrityError('Source integrity audit failed')
    if 'm11_plan_digest' in manifest:
        from prediktor_core.execution.plan_v2 import read_frozen_plan
        plan=read_frozen_plan(l)
        if phase not in [p['phase'] for p in plan['phases']]:raise ConfigurationError('Requested phase unavailable')
    if 'portable_inputs' in manifest:
        from prediktor_core.inputs.portable import portable_root,input_inventory
        root=portable_root(config)
        if root is None or input_inventory(config,root)!=manifest['portable_inputs']:raise IntegrityError('Managed source inventory differs')
    v=verify_phase(config,phase);digest=v.metadata['phase_input_digest'];used=[]
    def get(t):
        r=_confirmed(l,t);used.append({'task':asdict(t),'version':r.id,'digest':r.digest});return r
    vm=get(TaskId(l.run,phase,'verify')).metadata
    if vm['phase_input_digest']!=digest:raise IntegrityError('Source raster identity changed')
    base=get(TaskId(l.run,phase,'base_ctmc')).metadata
    if base['phase_input_digest']!=digest or tuple(base['class_codes'])!=v.classes.codes:raise IntegrityError('Nominal reference mismatch')
    t=TaskId(l.run,phase,'ensemble_plan')
    if not l.db.execute('SELECT 1 FROM tasks WHERE key=?',(t.key,)).fetchone():
        if not allow_point_only:raise IntegrityError('No confirmed ensemble: CTMC-only has no zonal or ensemble products')
        for year in v.targets:
            e=get(TaskId(l.run,phase,'export',year=year))
            if e.metadata['year']!=year or e.metadata.get('reason') not in ('NO_NBB','CTMC_CALIBRATION_FAILURE'):raise IntegrityError('Missing confirmed CTMC-only decision')
        return v,EnsembleResult(phase,digest,v.classes.codes,tuple(v.targets),(),base,(),(),True,ReferenceProfile(**manifest['profile']),0,''),used
    p=get(t).metadata;profile=ReferenceProfile(**manifest['profile']);years=tuple(v.targets)
    if (p['phase']!=digest or tuple(p['years'])!=years or p['B']!=profile.ensemble_size or
        configuration_digest(p['profile'])!=configuration_digest(profile.to_dict()) or base['phase_input_digest']!=digest or
        tuple(base['class_codes'])!=v.classes.codes or base['generator'] is None):raise IntegrityError('Reference plan mismatch')
    side=p['side'];experiment=p['experiment'];ids=tuple(range(1,p['B']+1))
    runner=BootstrapRunner(from_verified(v,side),base['origin_counts'],Phase[phase.upper()],profile=profile)
    members=[];boots=[];m=v.domains.simulation_mask;K=v.classes.size
    for b in ids:
        bv=get(TaskId(l.run,phase,'bootstrap',b,variant=f'side{side}-exp{experiment}'))
        md=bv.metadata
        if (md['realization'],md['side'],md['pilot'],md['experiment'])!=(b,side,False,experiment):raise IntegrityError('Bootstrap identity mismatch')
        record=restore_bootstrap(runner,b,md,experiment=experiment);boots.append(record)
        if tuple(h.horizon for h in record.horizons)!=tuple(float(y-v.origin) for y in years):raise IntegrityError('Bootstrap horizon mismatch')
        for year,h in zip(years,record.horizons):
            t=TaskId(l.run,phase,'flus',b,year);fv=get(t);md=fv.metadata;status=RS(md['status'])
            if not status.terminal or bool(l.task(t)['valid'])!=status.valid_map or l.task(t)['outcome']!=status:
                raise IntegrityError('FLUS terminal status mismatch')
            f=None if h.projection is None else h.projection.fractions
            if status in (RS.CTMC_CALIBRATION_FAILURE,RS.CTMC_PROJECTION_FAILURE,RS.QUOTA_CONSTRUCTION_FAILURE):
                if ((status==RS.CTMC_CALIBRATION_FAILURE)!= (not record.fit.valid) or
                    (status==RS.CTMC_PROJECTION_FAILURE)!=(record.fit.valid and f is None) or
                    (status==RS.QUOTA_CONSTRUCTION_FAILURE and f is None) or
                    md.get('fractions')!=(None if f is None else f.tolist()) or fv.files):raise IntegrityError('Upstream failure mismatch')
                members.append(Member(b,year,status,f));continue
            if f is None:raise IntegrityError('Missing CTMC projection for FLUS')
            q=largest_remainder(f,v.domains.n_sim,v.classes)
            if md['quotas']!=q.tolist():raise IntegrityError('Confirmed quota mismatch')
            arr=None;counts=None if md['counts'] is None else np.asarray(md['counts'],dtype=np.int64)
            if status.valid_map:
                arr=np.load(artifact_path(l,fv,'map.npy'),allow_pickle=False,mmap_mode='r');require_map(arr,m,K)
                if not np.array_equal(np.bincount(arr[m],minlength=K),counts):raise IntegrityError('Confirmed map count mismatch')
            elif fv.files:raise IntegrityError('Invalid map payload')
            r=FLUSResult(status,md['reason'],arr,q,counts,md['final_error'],md['iterations'],tuple(md['history']),md['hard_flow'],md['rf_flow'],md.get('diagnostics'))
            members.append(Member(b,year,status,f,q,r))
    result=EnsembleResult(phase,digest,v.classes.codes,years,ids,base,tuple(boots),tuple(members),True,profile,experiment,p['rf'])
    for year in years:
        e=get(TaskId(l.run,phase,'export',year=year))
        if e.metadata['year']!=year or not result.validity(year)['complete']:raise IntegrityError('Unconfirmed horizon')
    return v,result,used


def _zone_groups(zones,groups,v):
    """Aggregate within each member and zone before computing statistics."""
    g=class_groups(v,groups);area=v.domains.grid.cell_area_m2/10000
    metrics=('gain_ha','loss_ha','persistent_inside_ha','persistent_outside_ha','net_change_ha')
    for zone in zones['zones']:
        N=zone['simulation_cells'];initial=np.asarray(zone['initial_counts']);data={r['realization']:np.asarray(r['counts']) for r in zone['per_id']}
        rows=_group_summary(data,g,v,N,area,initial)
        for row in rows:
            if not N:row['initial_ha']=None
            codes=set(row['codes']);members=[]
            for r in zone['per_id']:
                inside=loss=gain=outside=0
                for i,j,count in r['transitions']:
                    if i in codes and j in codes:inside+=count
                    elif i in codes:loss+=count
                    elif j in codes:gain+=count
                    else:outside+=count
                if inside+loss+gain+outside!=N:raise IntegrityError('Zonal group membership conservation')
                members.append(dict(realization=r['realization'],gain_ha=gain*area,loss_ha=loss*area,persistent_inside_ha=inside*area,persistent_outside_ha=outside*area,net_change_ha=(gain-loss)*area))
            row['endpoint_membership']={'per_id':members,**{k:distribution([r[k] for r in members]) for k in metrics}}
        zone['groups']=rows
    return zones


def _zone_pairs(a,b,groups,v):
    if a['zone_raster']!=b['zone_raster'] or a['zone_system']!=b['zone_system'] or a['selected_zone_codes']!=b['selected_zone_codes'] or len(a['zones'])!=len(b['zones']):raise IntegrityError('Zone raster or selection changed between horizons')
    g=class_groups(v,groups);area=v.domains.grid.cell_area_m2/10000;rows=[]
    for za,zb in zip(a['zones'],b['zones']):
        if (za['zone_code'],za['simulation_cells'],za['initial_counts'])!=(zb['zone_code'],zb['simulation_cells'],zb['initial_counts']):raise IntegrityError('Zone identity mismatch')
        x={r['realization']:np.asarray(r['counts'],dtype=np.int64) for r in za['per_id']};y={r['realization']:np.asarray(r['counts'],dtype=np.int64) for r in zb['per_id']};ids=sorted(x.keys()&y.keys());d={i:y[i]-x[i] for i in ids};N=za['simulation_cells']
        if any(int(z.sum())!=0 for z in d.values()):raise IntegrityError('Paired zone area conservation')
        def stats(ix):
            vals=[int(d[i][list(ix)].sum()) for i in ids]
            return {'delta_ha':distribution([n*area for n in vals]),'delta_pp':distribution([n*100/N for n in vals]) if N else distribution([]),'per_id':[{'realization':i,'delta_ha':n*area} for i,n in zip(ids,vals)]}
        rows.append({'zone_code':za['zone_code'],'simulation_cells':N,'B_pair':len(ids),'ids':ids,'only_a':sorted(x.keys()-y.keys()),'only_b':sorted(y.keys()-x.keys()),
            'status':'AVAILABLE' if ids else 'UNAVAILABLE','reason':None if ids else ('EMPTY_ZONE' if not N else 'NO_SHARED_VALID_FLUS_IDS'),
            'groups':[{'group':name,'codes':[v.classes.codes[k] for k in ix],**stats(ix)} for name,ix in g.items()],
            'classes':[{'code':code,**stats((k,))} for k,code in enumerate(v.classes.codes)]})
    return {'zone_system':a['zone_system'],'kind':'flus','year_a':a['year'],'year_b':b['year'],'zones':rows}


def run_postprocessing(project,workdir,output,*,phase='final',years=None,groups=None,zone_path=None,zone_band=1,zone_codes=None,kinds=('flus',),zone_systems=None,archive_zone_inputs=False):
    from prediktor_core.execution.project_snapshot import reject_archived
    reject_archived(workdir);reject_archived(output)
    config=load_execution_project(project);root=Path(workdir).resolve();target=Path(output).absolute()
    if target.resolve()!=target or target.exists():raise IntegrityError('Postprocessing output must be new and not use symlinks')
    if root==target or target in root.parents or (root in target.parents and root/'08_Postprocessing' not in target.parents):
        raise IntegrityError('Output inside source run requires a new subdirectory of 08_Postprocessing')
    if groups is not None and (not isinstance(groups,dict) or any(not isinstance(x,(list,tuple)) for x in groups.values())):raise ConfigurationError('Expected group-name to class-code lists')
    requests=zone_requests(zone_systems,zone_path,zone_band,zone_codes)
    kinds=tuple(kinds)
    if not kinds or len(set(kinds))!=len(kinds) or not set(kinds)<= {'ctmc','target','flus'}:raise ConfigurationError('Invalid quantity kinds')
    from prediktor_core.execution.project_snapshot import managed_writer,managed_root
    archive_root=managed_root(root) if archive_zone_inputs and requests else None
    if archive_zone_inputs and requests and archive_root is None:raise ConfigurationError('Archiving zone inputs requires a managed project run')
    if not (root/'Internal/Database/ledger.sqlite3').is_file():raise IntegrityError('Missing source ledger')
    with managed_writer(root), Ledger(root/'Internal'/'Database') as l:
        l.db.execute('PRAGMA query_only=ON');v,result,used=restore_reference(l,config,phase,allow_point_only=not requests and any(k!='flus' for k in kinds))
        ys=list(result.years) if years is None else sorted(years)
        if not ys or any(type(y) is not int for y in ys) or len(set(ys))!=len(ys) or not set(ys)<=set(result.years):raise ConfigurationError('Invalid selected horizons')
        class_groups(v,groups)
        quantities=[aggregate_classes(result,v,y,groups,kind=k) for y in ys for k in kinds]
        pairs=[paired_year_quantities(result,v,a,b,groups,kind=k) for i,b in enumerate(ys) for a in ys[:i] for k in kinds]
        points=[row for y in ys for row in nominal_groups(result.base,v,y,groups,kinds)]
        products={'class_groups.json':quantities,'paired_year_groups.json':pairs,'nominal_class_groups.json':points}
        availability={'ensemble_planned':bool(result.planned_ids),'nominal_points':any(p['status']=='POINT_ONLY' for p in points),'ensemble_distributions':any(q['ids'] for q in quantities)}
        if not result.planned_ids:
            for q in quantities+pairs:q['reason']='NO_CONFIRMED_ENSEMBLE'
        warnings=group_metadata(v,groups)
        zones=[];zone_pairs=[];system_metadata=[];zone_availability={}
        for name,spec in requests.items():
            if archive_root is not None:
                from prediktor_core.inputs.project_import import _bundle
                from prediktor_core.inputs.portable import bind_raster
                source=config.resolve_path(spec['path']).resolve()
                target_zone,inventory,bundle=_bundle(archive_root,'Analysis_zones',source)
                raster=bind_raster(load_zone_snapshot(config,v,{**spec,'path':str(target_zone)}),archive_root)
            else:raster=load_zone_snapshot(config,v,spec)
            current=[]
            for y in ys:
                z=_zone_groups(summarize_zone_snapshot(result,v,y,raster,zone_codes=spec['codes']),groups,v)
                z['zone_system']=name;current.append(z)
            verify_zone_files(raster)
            zones.extend(current)
            zone_pairs.extend(_zone_pairs(a,b,groups,v) for i,b in enumerate(current) for a in current[:i])
            system_metadata.append({'name':name,'raster':raster.metadata(),'selected_zone_codes':current[0]['selected_zone_codes'],'requested_zone_codes':spec['codes'],'archived_in_project':archive_root is not None})
            zone_availability[name]=any(row['status']=='AVAILABLE' for z in current for row in z['zones'])
        if requests:
            products.update({'zones.json':zones,'paired_zone_years.json':zone_pairs})
        target.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=target.parent,prefix='.postprocessing-') as tmp:
            stage=Path(tmp)/'result';stage.mkdir()
            def write(name,data):
                (stage/name).write_text(json.dumps(plain(data),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
            for name,data in products.items():write(name,data)
            csv_names=write_group_csvs(stage,quantities,pairs,points,phase)
            if requests:csv_names+=write_zone_csvs(stage,zones,zone_pairs,phase)
            map_records=[];map_files=[]
            if groups is not None and 'flus' in kinds:
                from .group_maps import export_group_maps
                map_records,map_files=export_group_maps(stage,result,v,ys,groups)
                write('group_maps.json',map_records);map_files.append('group_maps.json')
            names=[*products,*csv_names,*map_files]
            md={'availability':availability,'group_metadata':warnings,'group_maps':map_records,'core_version':__version__,'source_run':l.run,'source_manifest':l.manifest_digest,'source_phase_digest':result.phase_digest,'phase':phase,'years':ys,'kinds':kinds,'groups':groups,'zone':None if zone_path is None else zones[0]['zone_raster'],'zone_codes':zone_codes,'zone_systems':system_metadata,'zone_availability':zone_availability,'zone_note':'Independent zone systems; overlaps between systems are not additive. Zonal quantities are FLUS only.','source_versions':used,'files':{name:asdict(file_identity(stage/name)) for name in names}}
            write('manifest.json',md)
            if target.exists():raise IntegrityError('Output already exists')
            os.rename(stage,target)
        from prediktor_core.reporting.summary import try_report
        report=try_report(l,root) if target.parent==root/'08_Postprocessing' else {'status':'NOT_IN_RUN_REPORT_SCOPE'}
    return {'report':report,'state':'POSTPROCESSING_COMPLETED','directory':str(target),'source_run':md['source_run'],'years':ys,'files':sorted([*names,'manifest.json']),'availability':availability,'group_metadata':warnings,'zone_availability':zone_availability}
