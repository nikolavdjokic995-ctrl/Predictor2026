"""Structural and basic semantic config validation. Not raster verification."""
from dataclasses import dataclass
from pathlib import Path
from importlib.resources import files
import json
from jsonschema import Draft202012Validator, validators
from prediktor_core.common.exceptions import ConfigurationError
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.inputs.identity import canonical_json_bytes, configuration_digest


def _unique_object(pairs):
    out = {}
    for k, v in pairs:
        if k in out: raise ConfigurationError(f'Duplicate JSON key: {k}')
        out[k] = v
    return out

def _bad_constant(value): raise ConfigurationError(f'Nonfinite JSON value: {value}')

def _unique(values, label):
    if len(values) != len(set(values)): raise ConfigurationError(f'Duplicate {label}')


def _semantic_checks(d):
    years = [r['year'] for r in d['historical_lulc']]
    _unique(years, 'historical LULC year')
    if years != sorted(years): raise ConfigurationError('Historical LULC years must be in ascending order')
    if any(y <= years[-1] for y in d['prediction']['target_years']): raise ConfigurationError('Future target years must be after last historical LULC year')
    _unique([p['id'] for p in d['predictors']], 'predictor id')
    for p in d['predictors']:
        if p['temporal'] == 'static': continue
        observations = p['observations']; obs = {r['year']: r for r in observations}
        _unique([r['year'] for r in observations], f"observation year ({p['id']})")
        for r in observations:
            if r.get('available_year', r['year']) < r['year']:
                raise ConfigurationError('Observed predictor cannot be available before its observation year')
        links = p.get('historical_links', [])
        _unique([r['lulc_year'] for r in links], f"historical link ({p['id']})")
        for r in links:
            y, o = r['lulc_year'], r['observation_year']
            if y not in years or o not in obs or o > y or obs[o].get('available_year', o) > y:
                raise ConfigurationError(f"Invalid temporal link ({p['id']}): {y} -> {o}")
        projections = p.get('future_projections', [])
        _unique([r['target_year'] for r in projections], f"future projection ({p['id']})")
        allowed_targets = set(d['prediction']['target_years']) | ({years[-1]} if len(years) >= 3 else set())
        for r in projections:
            if r['target_year'] not in allowed_targets: raise ConfigurationError('Projection target not requested')
            origin = years[-2] if r['target_year'] == years[-1] else years[-1]
            if r['available_year'] > origin: raise ConfigurationError('Projection not available at corresponding forecast origin')
    c = d['constraints']
    _unique([r['class_code'] for r in c['prohibit_destination']], 'destination restriction code')
    pairs = [(r['from_code'], r['to_code']) for r in c['prohibit_transition']]
    _unique(pairs, 'transition restriction')
    if any(a == b for a,b in pairs): raise ConfigurationError('Diagonal persistence cannot be prohibited')

@dataclass(frozen=True, slots=True)
class ProjectConfig:
    path: Path
    _canonical: bytes

    def to_dict(self): return json.loads(self._canonical)
    @property
    def digest(self): return configuration_digest(self.to_dict())
    @property
    def reference_profile(self): return REFERENCE_PROFILE
    @property
    def historical_years(self): return tuple(r['year'] for r in self.to_dict()['historical_lulc'])
    @property
    def has_holdout(self): return len(self.historical_years) >= 3
    def resolve_path(self, value):
        p = Path(value)
        return p if p.is_absolute() else (self.path.parent / p).resolve()


def load_project(path):
    path = Path(path).resolve()
    try:
        d = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique_object, parse_constant=_bad_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as e: raise ConfigurationError(f'Cannot read configuration: {e}') from e
    schema = json.loads(files('prediktor_core.config').joinpath('project.schema.json').read_text(encoding='utf-8'))
    # JSON Schema regards 1.0 as integer mathematically; strict program contracts do not.
    tc = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, instance: type(instance) is int)
    strict = validators.extend(Draft202012Validator, type_checker=tc)
    err = next(strict(schema).iter_errors(d), None)
    if err: raise ConfigurationError(f'{err.json_path}: {err.message}')
    _semantic_checks(d)
    return ProjectConfig(path, canonical_json_bytes(d))
