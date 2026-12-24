"""M1.1 structural contract; deliberately separate from the v1 executor.
No raster reads or execution. Never lower new spatial rules silently to v1.
"""
from copy import deepcopy
from pathlib import Path
from importlib.resources import files
import json
from jsonschema import Draft202012Validator, validators
from prediktor_core.common.exceptions import ConfigurationError, IntegrityError
from prediktor_core.inputs.identity import canonical_json_bytes, configuration_digest, file_identity
from .project import ProjectConfig, _unique_object, _bad_constant, _semantic_checks, load_project


def _validate(d):
    schema=json.loads(files('prediktor_core.config').joinpath('project_v2.schema.json').read_text(encoding='utf-8'))
    tc=Draft202012Validator.TYPE_CHECKER.redefine('integer',lambda checker, instance: type(instance) is int)
    strict=validators.extend(Draft202012Validator,type_checker=tc)
    err=next(strict(schema).iter_errors(d),None)
    if err: raise ConfigurationError(f'{err.json_path}: {err.message}')
    # Reuse existing temporal checks without reinterpreting new spatial rules.
    legacy=deepcopy(d); legacy['constraints']={'no_change':None,'prohibit_destination':[],'prohibit_transition':[]}
    _semantic_checks(legacy)
    years=[r['year'] for r in d['historical_lulc']]
    if d['workflow'] in ('all','validation') and len(years)<3:
        raise ConfigurationError('Independent validation requires at least three historical maps')
    if d['workflow'] in ('all','final') and not d['prediction']['target_years']:
        raise ConfigurationError('Future prediction requires at least one target year')
    areas=d['constraints']['restriction_areas']; ids=[a['id'] for a in areas]
    if len(ids)!=len(set(ids)): raise ConfigurationError('Duplicate restriction area ID')
    if any(r['area_id'] not in ids for r in d['constraints']['transition_rules']):
        raise ConfigurationError('Transition rule refers to unknown restriction area')
    # Class code existence is a raster-dependent validation in phase 5.


def build_project_v2(path, data):
    _validate(data)
    return ProjectConfig(Path(path).resolve(),canonical_json_bytes(data))


def load_project_v2(path):
    path=Path(path).resolve()
    try:
        d=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=_unique_object,parse_constant=_bad_constant)
    except (OSError,UnicodeError,json.JSONDecodeError) as e:
        raise ConfigurationError(f'Cannot read configuration: {e}') from e
    return build_project_v2(path,d)


def migrate_legacy(path, *, workflow, sensitivity=()):
    """Return a v2 config and audit record. Relative paths retain the source base.
    No file is overwritten; output must remain at the same base or be explicitly
    rebased by the future project manager. No raster or class inference here.
    """
    source=file_identity(path);old=load_project(path)
    if file_identity(path)!=source:raise IntegrityError("Legacy project changed during migration")
    original=old.to_dict(); d=deepcopy(original)
    areas=[]; rules=[]; c=d['constraints']
    def add(area_id,name,raster,source,target):
        a={'id':area_id,'name':name,'scope':'domain' if raster is None else 'raster'}
        if raster is not None: a['raster']=deepcopy(raster)
        areas.append(a); rules.append({'area_id':area_id,'from':source,'to':target})
    if c['no_change'] is not None: add('legacy_no_change','No-change',c['no_change'],'all','all')
    for r in sorted(c['prohibit_destination'],key=lambda r:r['class_code']):
        code=r['class_code']; add(f'legacy_destination_{code}',f'Destination {code}',r['raster'],'all',[code])
    if c['prohibit_transition']:
        areas.append({'id':'legacy_domain','name':'Entire simulation domain','scope':'domain'})
        for r in sorted(c['prohibit_transition'],key=lambda r:(r['from_code'],r['to_code'])):
            rules.append({'area_id':'legacy_domain','from':[r['from_code']],'to':[r['to_code']]})
    d.update(schema_version='2.0',methodology_version='1.1',workflow=workflow,sensitivity=list(sensitivity),
             constraints={'restriction_areas':areas,'transition_rules':rules})
    new=build_project_v2(old.path,d)
    audit={'migration_version':1,'source_path':str(old.path),'relative_path_base':str(old.path.parent),
           'source_digest':old.digest,'source_file_sha256':source.sha256,'source_file_size_bytes':source.size_bytes,'source_configuration':original,'migrated_digest':new.digest}
    return new,audit
