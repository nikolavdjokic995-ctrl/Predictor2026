"""Byte-preserving import into an owned project. No raster preprocessing.
A failed transaction may leave unreferenced immutable input bundles, never a
partially rewritten configuration. Old bundles are retained for run snapshots.
"""
from dataclasses import asdict
from pathlib import Path
import json, os, shutil, tempfile
from prediktor_core.common.exceptions import IntegrityError, InputVerificationError, ResourceError
from prediktor_core.config.project_v2 import load_project_v2
from prediktor_core.inputs.identity import file_identity, configuration_digest
from prediktor_core.storage.ledger import writer_lock
from prediktor_core.execution.ipc import atomic_json


def descriptors(d):
    for r in d['historical_lulc']:yield 'Historical_LULC',r
    for p in d['predictors']:
        if p['temporal']=='static':yield 'Predictors',p['raster']
        else:
            for k in ('observations','future_projections'):
                for r in p.get(k,[]):yield 'Predictors',r if k=='observations' else r['raster']
    for a in d['constraints']['restriction_areas']:
        if a['scope']=='raster':yield 'Spatial_constraints',a['raster']


def _inventory(path):
    import rasterio
    if not path.is_file():raise InputVerificationError(f'Missing local GeoTIFF: {path}')
    try:
        with rasterio.open(path,'r') as ds:
            if ds.driver!='GTiff':raise InputVerificationError(f'Expected local GeoTIFF: {path}')
            paths={path,*[Path(p).absolute() for p in ds.files]}
    except (OSError,rasterio.errors.RasterioError) as e:raise InputVerificationError(f'Cannot inspect raster: {path}: {e}') from e
    if any(p.parent!=path.parent or p.is_symlink() or p.resolve()!=p or not p.is_file() for p in paths):
        raise IntegrityError('Dataset has nonlocal, linked or nested dependencies; prepare a self-contained GeoTIFF externally')
    if len({p.name.casefold() for p in paths})!=len(paths):raise IntegrityError('Dataset filenames collide on case-insensitive filesystem')
    return {p.name:asdict(file_identity(p)) for p in sorted(paths)}


def _owned(root,path):
    if path.resolve()!=path or root not in path.parents:raise IntegrityError('Unsafe project-owned path: '+str(path))
    return path


def _bundle(root,category,source):
    before=_inventory(source);key=configuration_digest({'primary':source.name,'files':before})
    parent=_owned(root,root/'Input_data'/category);parent.mkdir(parents=True,exist_ok=True)
    dest=_owned(root,parent/key);target=dest/source.name
    if dest.exists():
        if not dest.is_dir() or _inventory(target)!=before:raise IntegrityError('Existing input bundle has been modified: '+str(dest))
    else:
        needed=sum(x['size_bytes'] for x in before.values())
        if shutil.disk_usage(parent).free<needed:raise ResourceError('Not enough disk space to copy raster and sidecars')
        with tempfile.TemporaryDirectory(dir=parent,prefix='.import-') as tmp:
            stage=Path(tmp)/'bundle';stage.mkdir()
            for name,identity in before.items():
                p=stage/name;shutil.copyfile(source.parent/name,p)
                if asdict(file_identity(p))!=identity:raise IntegrityError('Copied input checksum differs: '+name)
                with p.open('r+b') as f:os.fsync(f.fileno())
            if _inventory(stage/source.name)!=before:raise IntegrityError('Copied GeoTIFF dependencies differ')
            if _inventory(source)!=before:raise IntegrityError('Source changed during import')
            stage.rename(dest)
    if _inventory(source)!=before:raise IntegrityError('Source changed during import')
    return target,before,key


def import_project_inputs(project,expected_digest=None):
    project=Path(project).resolve();root=project.parent
    if project.name!='project.json':raise InputVerificationError('Import requires the project-owned project.json')
    try:
        with writer_lock(root/'.project.lock'):
            config=load_project_v2(project);d=config.to_dict()
            if expected_digest is not None and config.digest!=expected_digest:raise IntegrityError('Project changed before input import')
            records=[];seen={}
            for category,r in descriptors(d):
                source=config.resolve_path(r['path']).resolve()
                # Already imported datasets must match their content-addressed directory.
                if source.is_relative_to(root/'Input_data'):
                    inv=_inventory(source);key=configuration_digest({'primary':source.name,'files':inv})
                    if source.parent.name!=key or source.parent.parent.name not in ('Historical_LULC','Predictors','Spatial_constraints') or source.parent.parent.parent!=root/'Input_data':
                        raise IntegrityError('Managed input changed or has an invalid bundle location: '+str(source))
                    target=source
                    if source.parent.parent.name!=category:target,inv,key=_bundle(root,category,source)
                else:
                    cache=(category,source)
                    if cache not in seen:seen[cache]=_bundle(root,category,source)
                    target,inv,key=seen[cache]
                r['path']=target.relative_to(root).as_posix()
                records.append({'path':r['path'],'source':str(source),'bundle':key,'files':inv})
            d['project']['output_directory']='Results'
            if load_project_v2(project).digest!=config.digest:raise IntegrityError('Project changed during import')
            # Provenance is immutable per imported configuration; commit JSON last.
            new_digest=configuration_digest(d);audit_dir=_owned(root,root/'Input_data'/'Manifests');audit_dir.mkdir(exist_ok=True)
            audit=audit_dir/(new_digest+'.json')
            if not audit.exists():atomic_json(audit,{'schema':1,'source_config_digest':config.digest,'config_digest':new_digest,'inputs':records})
            if new_digest!=config.digest:atomic_json(project,d)
            return {'status':'INPUTS_IMPORTED','config_digest':new_digest,'datasets':len(records),'manifest':str(audit),'ready_for_simulation':False}
    except OSError as e:raise IntegrityError(f'Input import failed: {e}') from e
