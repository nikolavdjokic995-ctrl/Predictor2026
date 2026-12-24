"""Lossless SQLite version metadata representation (ledger schema 2).

The scientific identity is always computed over canonical decoded JSON, never
compressed bytes. Schema 1 ledgers remain plain JSON, even during resume.
The size threshold is a technical choice, not a methodological parameter.
"""
import json
import struct
import zlib
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.inputs.identity import canonical_json_bytes

_MAGIC=b'P26Z\x01'
_MIN=1024
_MAX=64*1024**2
_HEADER=len(_MAGIC)+4


def encode_metadata(value, *, compact):
    raw=canonical_json_bytes(value)
    if compact and _MIN<=len(raw)<=_MAX:
        packed=_MAGIC+struct.pack('>I',len(raw))+zlib.compress(raw,1)
        # Avoid extra CPU/format complexity for essentially incompressible rows.
        if len(packed)*4<=len(raw)*3:return packed
    return raw.decode('ascii')


def decode_metadata(value, *, compact=True):
    try:
        if isinstance(value,bytes):
            if not compact or not value.startswith(_MAGIC) or len(value)<=_HEADER:
                raise IntegrityError('Unknown ledger metadata representation')
            n=struct.unpack('>I',value[len(_MAGIC):_HEADER])[0]
            if not _MIN<=n<=_MAX:raise IntegrityError('Invalid compressed metadata length')
            decoder=zlib.decompressobj()
            raw=decoder.decompress(value[_HEADER:],n+1)
            if len(raw)!=n or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise IntegrityError('Invalid compressed metadata stream')
            value=raw.decode('ascii')
        elif not isinstance(value,str):raise IntegrityError('Invalid ledger metadata type')
        result=json.loads(value)
        if not isinstance(result,dict):raise IntegrityError('Invalid ledger metadata object')
        return result
    except (ValueError,TypeError,zlib.error,struct.error) as exc:
        raise IntegrityError('Invalid ledger metadata encoding') from exc
