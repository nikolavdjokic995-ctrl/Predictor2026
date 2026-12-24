"""Non-overlapping origin-aligned blocks, common mask, all historical intervals."""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from prediktor_core.common.types import integer,immutable_array,I64
from prediktor_core.common.exceptions import InvariantViolationError
from prediktor_core.ctmc.generator import transition_counts
from prediktor_core.inputs.identity import configuration_digest
import hashlib

@dataclass(frozen=True,eq=False)
class BlockTable:
    side:int
    ids:np.ndarray
    cell_counts:np.ndarray
    counts:np.ndarray
    durations:tuple
    K:int
    digest:str
    @property
    def M(self):return len(self.ids)
    def diagnostics(self):
        presence=np.count_nonzero(self.counts,axis=0)
        return {'side':self.side,'M':self.M,'n_cal':self.n_cal,'full_blocks':int(np.count_nonzero(self.cell_counts==self.side**2)),
                'partial_blocks':int(np.count_nonzero(self.cell_counts<self.side**2)), 'block_cells':self.cell_counts.tolist(),
                'transition_presence_blocks':presence.tolist(),'transition_omission_probability':((1-presence/self.M)**self.M).tolist()}
    @property
    def n_cal(self):return int(self.cell_counts.sum())

    @cached_property
    def unit_transition_ids(self):
        """Bounded exact one-cell block index, never part of the scientific digest.

        Build once for immutable side=1 tables. Every historical interval has
        exactly one transition per block. For larger blocks, noncanonical
        tables or large indexes use the existing general aggregation instead.
        """
        a=self.counts; R=len(self.durations); K=self.K
        if (self.side!=1 or self.M<1 or a.shape!=(self.M,R,K,K)
                or a.dtype.kind not in 'iu' or a.flags.writeable
                or self.cell_counts.flags.writeable or not np.all(self.cell_counts==1)
                or K<1 or R<1):return None
        dtype=_count_dtype(K*K-1)
        if self.M*R*np.dtype(dtype).itemsize>8*1024**2:return None
        labels=np.empty((R,self.M),dtype=dtype)
        # Bound temporary arrays independently of the domain size.
        chunk=max(1,(1024**2)//max(1,K*K*a.dtype.itemsize))
        for j in range(R):
            for lo in range(0,self.M,chunk):
                hi=min(self.M,lo+chunk); rows=a[lo:hi,j].reshape(-1,K*K)
                if np.any(rows<0) or np.any(rows>1) or not np.all(rows.sum(axis=1,dtype=np.int64)==1):return None
                labels[j,lo:hi]=rows.argmax(axis=1)
        return immutable_array(labels)


def _count_dtype(max_cells):
    """Smallest exact storage type; all arithmetic still uses signed Int64."""
    for dtype in (np.uint8, np.uint16, np.uint32):
        if max_cells <= np.iinfo(dtype).max:
            return dtype
    return np.int64


def _legacy_data_digest(counts, ids, cells):
    """Hash the original C-order Int64 representation in bounded chunks.

    Preserve durable task identities independent of the physical storage dtype.
    """
    h = hashlib.sha256()
    row_bytes = counts.shape[1] * counts.shape[2] * counts.shape[3] * 8
    rows = max(1, (4 * 1024 * 1024) // row_bytes)
    for start in range(0, len(counts), rows):
        h.update(np.asarray(counts[start:start + rows], dtype=np.int64, order='C'))
    for values in (ids, cells):
        h.update(np.asarray(values, dtype=np.int64, order='C'))
    return h.hexdigest()


def build_block_table(maps,mask,durations,K,side):
    m=np.asarray(mask);side=integer(side,'block side');K=integer(K,'K');maps=tuple(maps);t=tuple(float(x) for x in durations)
    if side<1 or len(t)!=len(maps)-1 or any(not np.isfinite(x) or x<=0 for x in t):raise InvariantViolationError('Invalid block/duration')
    expected=transition_counts(maps,m,K);r,c=np.nonzero(m);gid=(r//side)*((m.shape[1]+side-1)//side)+c//side;ids,inverse,n=np.unique(gid,return_inverse=True,return_counts=True)
    if len(ids)<2:raise InvariantViolationError('NBB requires at least two nonempty blocks')
    if len(ids)*K*K>I64.max:raise InvariantViolationError('Block combined index overflow')
    # Every individual transition count is bounded by the number of cells
    # in its block. Never narrow the weighted sums or their conservation checks.
    a=np.empty((len(ids),len(t),K,K),_count_dtype(int(n.max())))
    for j,(x,y) in enumerate(zip(maps,maps[1:])):a[:,j]=np.bincount((inverse*K+np.asarray(x)[m].astype(np.int64))*K+np.asarray(y)[m].astype(np.int64),minlength=len(ids)*K*K).reshape(len(ids),K,K)
    if not np.array_equal(a.sum(0,dtype=np.int64),expected) or not np.array_equal(a.sum((2,3),dtype=np.int64),np.broadcast_to(n[:,None],(len(n),len(t)))):raise InvariantViolationError('Block conservation failed')
    h=_legacy_data_digest(a,ids,n);digest=configuration_digest({'data':h,'side':side,'durations':t,'K':K,'shape':m.shape})
    return BlockTable(side,immutable_array(ids),immutable_array(n),immutable_array(a),t,K,digest)


def from_verified(v,side):
    m=v.domains.calibration_mask;years=[y for y,_ in v.historical];maps=[v.classes.encode(r.values,m) for _,r in v.historical];return build_block_table(maps,m,np.diff(years),v.classes.size,side)
