"""Explicit R8D2A -> R8D2B numerical compatibility; not a general migration.
Legacy manifests lack producer_version. The numerical identity, exact runtime,
configuration, frozen plan and confirmed artifacts must still pass all checks.
"""
from prediktor_core import __version__, NUMERICAL_VERSION
from prediktor_core.common.exceptions import IntegrityError

SUPPORTED_PRODUCERS = frozenset((NUMERICAL_VERSION, '0.2.0.dev19', '0.2.0.dev20', '0.2.0.dev21', '0.2.0.dev22', '0.2.0.dev23', __version__))


def compatible_producer(manifest):
    producer=manifest.get('producer_version', NUMERICAL_VERSION)
    return (manifest.get('core_version') == NUMERICAL_VERSION and
            isinstance(producer,str) and producer in SUPPORTED_PRODUCERS)


def require_compatible_producer(manifest):
    if not compatible_producer(manifest):
        raise IntegrityError('Unsupported numerical or producer version; no automatic migration')


def producer_manifest(expected, previous=None):
    """Record the producing software for new ledgers, preserve old identities on resume.

    Must be followed by exact manifest-digest equality; this never edits a ledger.
    """
    result = dict(expected)
    if previous is None:
        result['producer_version'] = __version__
    else:
        require_compatible_producer(previous)
        if 'producer_version' in previous:
            result['producer_version'] = previous['producer_version']
    return result
