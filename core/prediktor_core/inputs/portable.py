"""R7B2 location-independent identity for new, managed v2 snapshots only.
Actual raster paths remain absolute for I/O. External inputs and historical
snapshots retain their original path-bound identity. No ledger migration.
"""
from dataclasses import asdict,replace
from pathlib import Path
import re
from .identity import configuration_digest
from prediktor_core.common.exceptions import IntegrityError

CONTRACT='managed_bundle_v1'


def portable_root(config):
    from .project_import import descriptors
    d=config.to_dict();p=config.path
    if d.get('schema_version')!='2.0':return None
    if p.name=='project.json':root=p.parent;prefix=''
    elif p.parent.name=='Run_configs' and re.fullmatch(r'Run_\d{4,}\.json',p.name):
        root=p.parent.parent;prefix='../'
    else:return None
    if not (root/'project.json').is_file():return None
    rows=list(descriptors(d))
    if not rows:return None
    # Exact POSIX spelling: no external path, traversal or drive alias.
    for category,r in rows:
        s=r['path'];parts=s.removeprefix(prefix).split('/')
        if not (len(parts)==4 and parts[:2]==['Input_data',category] and re.fullmatch('[0-9a-f]{64}',parts[2]) and parts[3] not in ('','.','..') and not any(c in parts[3] for c in '\\:') and s==prefix+'/'.join(parts)):
            return None
    return root


def bind_raster(raster,root):
    if root is None:return raster
    p=Path(raster.path);rel=p.relative_to(root).as_posix() if p.is_relative_to(root) else None
    if rel is None or len(Path(rel).parts)!=4 or Path(rel).parts[0]!='Input_data':raise IntegrityError('Managed raster escaped its bundle')
    files={}
    for name,h,n in raster.files:
        f=Path(name)
        if f.parent!=p.parent:raise IntegrityError('Managed raster dependency escaped its bundle')
        files[f.name]={'sha256':h,'size_bytes':n}
    if p.parent.name!=configuration_digest({'primary':p.name,'files':files}):raise IntegrityError('Managed input changed: '+rel)
    return replace(raster,identity_root=str(root))


def input_inventory(config,root):
    """Freeze all managed input bytes, even unused future/holdout inputs.
    This is an execution-integrity contract, never a calibration feature.
    """
    from .project_import import descriptors,_inventory
    out={}
    for category,r in descriptors(config.to_dict()):
        p=config.resolve_path(r['path']);rel=p.relative_to(root).as_posix() if p.is_relative_to(root) else ''
        if rel!=r['path'].removeprefix('../') or p.parent.parent!=root/'Input_data'/category:
            raise IntegrityError('Managed input escaped its declared bundle')
        if rel not in out:
            files=_inventory(p)
            if p.parent.name!=configuration_digest({'primary':p.name,'files':files}):raise IntegrityError('Managed input changed: '+rel)
            out[rel]=files
    return {'contract':CONTRACT,'inputs':out}
