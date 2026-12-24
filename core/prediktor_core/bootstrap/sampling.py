from dataclasses import dataclass
import numpy as np
from prediktor_core.common.types import immutable_array,I64,integer
from prediktor_core.common.exceptions import InvariantViolationError
from prediktor_core.rng.streams import StreamKey,Mechanism
from .blocks import BlockTable

@dataclass(frozen=True,eq=False)
class Sample:
    weights:np.ndarray
    counts:np.ndarray
    n_b:int
    distinct:int


def draw_weights(table,phase,b,*,pilot=False,experiment=0):
    b=integer(b,'bootstrap ID')
    if b<1:raise InvariantViolationError('Bootstrap ID must be positive')
    key=StreamKey(phase,Mechanism.PILOT_NBB if pilot else Mechanism.MAIN_NBB,realization=int(b),experiment=experiment,extra=(table.side,))
    return immutable_array(key.generator().multinomial(table.M,np.full(table.M,1/table.M)))


def sample_history(table,weights,*,aggregation_backend="numpy"):
    w=np.asarray(weights)
    if w.shape!=(table.M,) or w.dtype.kind not in 'iu' or np.any(w<0):raise InvariantViolationError('Invalid bootstrap weights')
    # Nonnegative weights permit an exact int64 sum if the upper bound fits.
    # Fall back to Python integers on untrusted extreme inputs (including uint64).
    M=table.M
    if M<1:raise InvariantViolationError('Invalid bootstrap weights')
    total=int(w.sum(dtype=np.int64)) if int(w.max())<=I64.max//M else sum(map(int,w))
    if total!=M:raise InvariantViolationError('Invalid bootstrap weights')
    # A valid weight is at most M, and sum(w)==M. The product sum is
    # bounded by M*max(block cell count), not by the number of pairs.
    cells=table.cell_counts
    if int(cells.max())<=I64.max//M and np.all(cells>=0):
        N=int(np.dot(w.astype(np.int64,copy=False),cells.astype(np.int64,copy=False)))
    else:
        N=sum(int(i)*int(j) for i,j in zip(w,cells))
    if N<1 or N*len(table.durations)>I64.max:raise InvariantViolationError('Bootstrap count overflow')
    if aggregation_backend == "numpy":
        labels=table.unit_transition_ids if isinstance(table,BlockTable) else None
        if labels is None:
            C=np.einsum('g,grij->rij',w.astype(np.int64),table.counts,dtype=np.int64)
        else:
            # Integer scatter, no float conversion, changed draws, or summation
            # ambiguity. With unit cells every accumulator is at most M<=I64.max.
            C=np.zeros((len(table.durations),table.K*table.K),dtype=np.int64)
            wi=w.astype(np.int64,copy=False)
            for j,indices in enumerate(labels):np.add.at(C[j],indices,wi)
            C=C.reshape(len(table.durations),table.K,table.K)
    elif aggregation_backend == "numba":
        from .compiled_aggregation import aggregate_compiled
        C=aggregate_compiled(w.astype(np.int64),table.counts)
    else:
        raise InvariantViolationError('Unknown bootstrap aggregation backend')
    if np.any(C<0) or np.any(C.sum((1,2))!=N):raise InvariantViolationError('Bootstrap count conservation failed')
    return Sample(immutable_array(w.astype(np.int64)),immutable_array(C),N,int(np.count_nonzero(w)))
