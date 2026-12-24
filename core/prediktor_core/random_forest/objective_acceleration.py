"""Candidate exact-order RF objective acceleration, deliberately opt-in.

Dense fitting uses a different sklearn splitter and therefore requires
numerical acceptance on representative inputs. No new scientific parameters.
The prefix cache is transient, byte-bounded, and owned by a single RF phase.
"""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from prediktor_core.common.exceptions import ResourceError, IntegrityError
from prediktor_core.execution.resources import available_resources

MIB=1024**2
DENSE_MIN_ROWS=10000

class PrefixSums:
    def __init__(self, limit_bytes=128*MIB):
        if type(limit_bytes) is not int or limit_bytes<0:raise ValueError('Invalid prefix cache limit')
        self.limit_bytes=limit_bytes;self.bytes=0;self.data=OrderedDict()
    def clear(self):
        self.data.clear();self.bytes=0
    def get(self,key,n):
        options=[k for k in self.data if k[0]==key and k[1]<=n]
        if not options:return 0,None
        k=max(options,key=lambda k:k[1]);self.data.move_to_end(k)
        return k[1],self.data[k].copy()
    def put(self,key,n,raw):
        if n not in (100,200,500) or raw.nbytes>self.limit_bytes:return
        k=(key,n)
        if k in self.data:self.bytes-=self.data.pop(k).nbytes
        while self.bytes+raw.nbytes>self.limit_bytes:
            _,a=self.data.popitem(last=False);self.bytes-=a.nbytes
        a=raw.copy();a.flags.writeable=False;self.data[k]=a;self.bytes+=a.nbytes

@dataclass(frozen=True)
class ObjectivePlan:
    group:int
    workers:int
    estimate_bytes:int
    available_bytes:int

class ObjectiveAcceleration:
    def __init__(self, *, max_workers, reserve_bytes=768*MIB, cache_bytes=128*MIB,
                 dense=True, resource_reader=available_resources):
        if type(max_workers) is not int or max_workers<1 or type(reserve_bytes) is not int or reserve_bytes<0:
            raise ValueError('Invalid objective acceleration policy')
        self.max_workers=max_workers;self.reserve_bytes=reserve_bytes;self.dense=dense
        self.cache=PrefixSums(cache_bytes);self.resource_reader=resource_reader

    def policy_identity(self):
        return {"mode":"rf-objective-candidate-v1","dense":self.dense,"max_workers":self.max_workers,
                "reserve_bytes":self.reserve_bytes,"cache_bytes":self.cache.limit_bytes}

    def plan(self, rows, cols, K, params, remaining, *, extra_bytes=0, maximum_group=32):
        """Additional payload scenario, not a measured memory limit.

        Two copies of worst-case node payload plus thread scratch, a fixed
        margin and explicitly requested additional conversion buffers.
        """
        a=self.resource_reader()
        leaves=max(1,rows//params.min_samples_leaf)
        if params.max_depth is not None:leaves=min(leaves,1<<params.max_depth)
        tree=2*(2*leaves-1)*(64+8*K)
        thread=64*MIB+64*rows
        base=256*MIB+extra_bytes
        cpu=min(max(1,a.cpus-1),self.max_workers)
        choices=[]
        for group in range(1,min(maximum_group,remaining)+1):
            workers=min(cpu,group,max(0,(a.memory_bytes-self.reserve_bytes-base-group*tree)//thread))
            if workers>0:choices.append((workers,group,base+group*tree+workers*thread))
        if not choices:raise ResourceError('Insufficient current memory for one RF objective tree')
        workers,group,estimate=max(choices)
        return ObjectivePlan(group,workers,estimate,a.memory_bytes)

    def matrix(self,X,params,K):
        """High-density canonical Float32 CSC only, with sparse fallback.

        Preserve exact encoded values, order, training labels, class axis and
        reference sparse prediction. Conversion is never a sampling operation.
        """
        rows,cols=X.shape;size=rows*cols*4
        if (not self.dense or not sparse.isspmatrix_csc(X) or X.dtype!=np.float32
                or rows<DENSE_MIN_ROWS or cols<1 or not X.has_canonical_format
                or X.nnz<rows*cols*.5 or size>256*MIB or not np.isfinite(X.data).all()):
            return X,'sparse' if sparse.issparse(X) else 'dense-input'
        try:self.plan(rows,cols,K,params,1,extra_bytes=size)
        except ResourceError:return X,'sparse'
        return X.toarray(order='F'),'dense'

    def identity(self,fold_key,seed,K,cols,params,representation):
        if not isinstance(fold_key,str) or not fold_key:raise IntegrityError('Missing confirmed fold identity')
        return (fold_key,seed,K,cols,max(1,int(np.floor(params.alpha*cols))),params.max_depth,
                params.min_samples_split,params.min_samples_leaf,representation)
