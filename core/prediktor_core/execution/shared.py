"""Read-only NPY mappings for immutable worker inputs, not mutable state."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np,uuid
from prediktor_core.inputs.identity import file_identity
from prediktor_core.common.exceptions import IntegrityError

@dataclass(frozen=True)
class SharedArray:
    path:str
    dtype:str
    shape:tuple
    sha256:str
    def open(self,*,verify=False):
        p=Path(self.path)
        if verify and file_identity(p).sha256!=self.sha256:raise IntegrityError('Shared array checksum differs')
        a=np.load(p,mmap_mode='r',allow_pickle=False)
        if a.dtype.str!=self.dtype or a.shape!=self.shape or a.flags.writeable:raise IntegrityError('Invalid shared array')
        return a


def share_array(array,directory):
    a=np.asarray(array)
    if a.dtype.hasobject:raise IntegrityError('Object arrays cannot be shared')
    p=Path(directory)/f'{uuid.uuid4().hex}.npy';np.save(p,a,allow_pickle=False);return SharedArray(str(p.resolve()),a.dtype.str,a.shape,file_identity(p).sha256)


def materialize(value):
    if isinstance(value,SharedArray):return value.open(verify=True)
    if isinstance(value,tuple):return tuple(materialize(x) for x in value)
    if isinstance(value,dict):return {k:materialize(x) for k,x in value.items()}
    return value
