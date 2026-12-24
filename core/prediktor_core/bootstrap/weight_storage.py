"""Lossless, versioned bootstrap-weight encoding for JSON ledger metadata.

No RNG or numerical identities are changed. Public diagnostics stay lists.
"""
import base64
import binascii
import zlib
import json
import numpy as np
from prediktor_core.common.exceptions import IntegrityError

CODEC = 'zlib-base64-uint-le-v1'
MIN_BLOCKS = 256
DTYPES = {n: np.dtype(f'<u{n}') for n in (1, 2, 4, 8)}


def encode_weights(weights):
    w = np.asarray(weights)
    if w.ndim != 1 or w.dtype.kind not in 'iu' or not w.size or np.any(w < 0):
        raise IntegrityError('Invalid pilot weight vector')
    if w.size < MIN_BLOCKS:
        return w.tolist()
    maximum = int(w.max())
    width = next(n for n in DTYPES if maximum <= np.iinfo(DTYPES[n]).max)
    raw = w.astype(DTYPES[width], copy=False).tobytes()
    record = {'codec': CODEC, 'count': int(w.size), 'width': width,
              'data': base64.b64encode(zlib.compress(raw, level=1)).decode('ascii')}
    # The encoded representation must not exceed the compact JSON list.
    # For multinomial weights the list itself is bounded by 3*M+2 bytes.
    values = w.tolist()
    return record if len(json.dumps(record,separators=(',',':'))) < len(json.dumps(values,separators=(',',':'))) else values


def decode_weights(record, count):
    """Decode with a bound derived from the independently verified block table."""
    try:
        if isinstance(record, list):
            if len(record) != count or any(type(x) is not int or not 0 <= x <= count for x in record):
                raise ValueError('legacy vector')
            return np.asarray(record, dtype=np.int64)
        if (not isinstance(record, dict) or set(record) != {'codec', 'count', 'width', 'data'}
                or record['codec'] != CODEC or type(record['count']) is not int
                or record['count'] != count or type(record['width']) is not int
                or record['width'] not in DTYPES or not isinstance(record['data'], str)):
            raise ValueError('unknown weight encoding')
        width = record['width']
        size = count * width
        # zlib overhead is small; the generous cap also bounds base64 allocation.
        if len(record['data']) > 2 * size + 1024:
            raise ValueError('encoded length')
        packed = base64.b64decode(record['data'], validate=True)
        obj = zlib.decompressobj()
        raw = obj.decompress(packed, size + 1)
        if len(raw) != size or not obj.eof or obj.unconsumed_tail or obj.unused_data:
            raise ValueError('invalid compressed length or stream')
        w = np.frombuffer(raw, dtype=DTYPES[width])
        if np.any(w > count):
            raise ValueError('weight exceeds block count')
        return w.astype(np.int64, copy=False)
    except (ValueError, TypeError, OverflowError, KeyError, zlib.error, binascii.Error) as exc:
        raise IntegrityError('Invalid stored bootstrap weights') from exc


def verify_weights(record, expected):
    if not np.array_equal(decode_weights(record, len(expected)), expected):
        raise IntegrityError('Bootstrap replay weights mismatch')
