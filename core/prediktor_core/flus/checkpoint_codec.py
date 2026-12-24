"""Lossless optional durable FLUS checkpoint encoding; legacy IDs still readable."""
import numpy as np
from prediktor_core.common.exceptions import InvariantViolationError
from prediktor_core.common.types import integer


def compact_metadata(state):
    """Use consecutive-ID runs only when they reduce the integer payload.

    Keep group order, exact ID order and certificate; never infer membership.
    Called only on internally generated checkpoints (not arbitrary imports).
    """
    out={k:v for k,v in state.items() if k!='map'}
    groups=[]
    for row in out['groups']:
        ids=row['ids'];a=np.asarray(ids,dtype=np.int64)
        cuts=np.flatnonzero(np.diff(a)!=1)+1
        if len(a) and 2*(len(cuts)+1)+1<len(a):
            starts=np.r_[0,cuts];ends=np.r_[cuts,len(a)]
            groups.append({**{k:v for k,v in row.items() if k!='ids'},'id_runs':np.column_stack((a[starts],ends-starts)).tolist(),'id_count':len(a)})
        else:groups.append(row)
    out['groups']=groups
    return out


def restore_ids(row, *, cells, remaining):
    """Bound expansion before allocating; reject ambiguous or malformed encodings."""
    if 'ids' in row:
        if 'id_runs' in row or 'id_count' in row or not isinstance(row['ids'],list) or not 0<len(row['ids'])<=remaining:
            raise InvariantViolationError('Invalid checkpoint ID list')
        return [integer(p,'global cell') for p in row['ids']]
    if 'id_runs' not in row or 'id_count' not in row:
        raise InvariantViolationError('Missing checkpoint IDs')
    n=integer(row['id_count'],'checkpoint ID count');runs=row['id_runs']
    if not isinstance(runs,list) or not 0<len(runs)<=n<=remaining:
        raise InvariantViolationError('Invalid checkpoint ID runs')
    parsed=[];total=0
    for run in runs:
        if not isinstance(run,list) or len(run)!=2:raise InvariantViolationError('Invalid checkpoint ID run')
        start,count=(integer(x,'checkpoint run') for x in run)
        if start<0 or count<1 or start+count>cells or total+count>n:raise InvariantViolationError('Invalid checkpoint ID bounds')
        parsed.append((start,count));total+=count
    if total!=n:raise InvariantViolationError('Invalid checkpoint ID count')
    ids=[]
    for start,count in parsed:ids.extend(range(start,start+count))
    return ids
