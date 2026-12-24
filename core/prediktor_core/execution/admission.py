"""Explicit schema and capability admission at the execution boundary (R3B).
Never reinterpret pending M1.1 rules or analyses as a nominal legacy run.
"""
import json
from pathlib import Path
from prediktor_core.common.exceptions import ConfigurationError, InputVerificationError, NotImplementedStageError
from prediktor_core.config.project import load_project, _unique_object, _bad_constant
from prediktor_core.config.project_v2 import build_project_v2
from .plan_v2 import build_plan


def load_execution_project(path):
    path = Path(path).resolve()
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique_object, parse_constant=_bad_constant)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ConfigurationError(f'Cannot read configuration: {exc}') from exc
    if not isinstance(data, dict):
        raise ConfigurationError('Project must be a JSON object')
    if data.get('schema_version') == '2.0':
        return build_project_v2(path, data)
    return load_project(path)


def is_v2(config):
    return config.to_dict()['schema_version'] == '2.0'


def capability_blockers(config):
    return []


def admit_run(config, workflow=None, profile=None):
    """Return the authoritative workflow, ordered phases and optional frozen plan.
    The v2 document is authoritative; a conflicting CLI selection is an error.
    No output directory is created until admission succeeds.
    """
    if is_v2(config):
        plan = build_plan(config)
        if workflow is not None and workflow != plan['workflow']:
            raise InputVerificationError('Workflow differs from v2 project configuration')
        blockers = capability_blockers(config)
        if blockers:
            raise NotImplementedStageError('; '.join(blockers))
        if profile is not None and profile != config.reference_profile:
            raise InputVerificationError('M1.1 execution requires the nominal reference profile')
        return plan['workflow'], tuple(p['phase'] for p in plan['phases']), plan
    workflow = 'all' if workflow is None else workflow
    if workflow not in ('all', 'validation', 'final'):
        raise InputVerificationError('Unknown workflow')
    if workflow == 'validation' and not config.has_holdout:
        raise InputVerificationError('Independent validation requires at least three historical maps')
    phases = ('validation', 'final') if config.has_holdout else ('final',)
    return workflow, phases if workflow == 'all' else (workflow,), None


def verification_phases(config, requested='all'):
    if not is_v2(config):
        return (('validation', 'final') if config.has_holdout else ('final',)) if requested == 'all' else (requested,)
    d = config.to_dict()
    phases = tuple(p['phase'] for p in build_plan(config)['phases'])
    if requested == 'all':
        return phases
    if requested not in phases:
        raise InputVerificationError('Requested verification phase is outside the v2 workflow')
    return (requested,)


def admit_rf_strategy(strategy, phases, plan, *, reuse=False, folds=5):
    """Candidate must tune within this run; reference remains the default."""
    if strategy not in ('reference','m12-ledger'):
        raise InputVerificationError('Unknown RF strategy')
    if strategy == 'm12-ledger' and (not phases or phases[0] != 'validation' or reuse or folds != 5 or
        (plan is not None and any(a['status'] != 'NOT_REQUESTED' for p in plan['phases'] for a in p['analyses']))):
        raise InputVerificationError('M1.2 candidate requires validation in this run, five folds and no sensitivity or cross-run reuse')


def admit_public_strategies(rf, allocation, *, worker_mode=False, staged_disk=False, grouped_sensitivity=False, disk_reserve_mib=None):
    """Three public modes only; experimental allocation requires a guarded worker policy."""
    if (rf,allocation) not in (('reference','reference'),('m12-ledger','reference'),('m12-ledger','endpoint-reservation-v1')):
        raise InputVerificationError('Unsupported methodology combination; choose M1.1, M1.2-RF or M1.2-T')
    if rf=='m12-ledger' and grouped_sensitivity:
        raise InputVerificationError('M1.2 does not support sensitivity')
    if allocation!='reference' and (not worker_mode or staged_disk or disk_reserve_mib is None or disk_reserve_mib<512):
        raise InputVerificationError('M1.2-T requires parallel workers, full disk admission and at least 512 MiB disk reserve; staged disk not verified')
