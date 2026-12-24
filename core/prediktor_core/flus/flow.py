"""Exact integer maximum flow and grouped feasibility certificate."""
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import maximum_flow
from prediktor_core.common.exceptions import NumericalError,InvariantViolationError


def _solve(cap,source,sink):
    """Sparse integral flow, verify residual optimality as well as conservation."""
    cap=csr_matrix(cap)
    if cap.shape[0]!=cap.shape[1] or cap.dtype.kind not in 'iu' or np.any(cap.data<0) or np.any(cap.data>2**31-1):raise NumericalError('Invalid flow capacities')
    cap=cap.astype(np.int64);cap.eliminate_zeros()
    if int(cap[source].sum())>2**31-1:raise NumericalError('Total source capacity exceeds solver contract')
    try:r=maximum_flow(cap,source,sink,method='dinic')
    except (ValueError,OverflowError) as exc:raise NumericalError('Max flow solver error') from exc
    signed=r.flow.astype(np.int64).tocsr();f=signed.maximum(0);f.eliminate_zeros();v=int(r.flow_value)
    balance=np.asarray(signed.sum(axis=1)).ravel();expected=np.zeros(cap.shape[0],np.int64);expected[source]=v;expected[sink]=-v
    if v<0 or (signed+signed.T).nnz or not np.array_equal(balance,expected) or ((f-cap).data>0).any():raise NumericalError('Invalid flow result')
    # Reachability in residual network proves no augmenting path remains.
    residual=(cap-signed).tocsr();residual.eliminate_zeros()
    if np.any(residual.data<0):raise NumericalError('Negative residual capacity')
    seen={source};todo=[source]
    while todo:
        u=todo.pop()
        for j in residual.indices[residual.indptr[u]:residual.indptr[u+1]]:
            j=int(j)
            if j not in seen:seen.add(j);todo.append(j)
    if sink in seen:raise NumericalError('Flow not maximal')
    return v,f


def max_flow(cap,source,sink):
    v,f=_solve(cap,source,sink);return v,f.toarray()


def _reference_groups(S,ids,a):
    groups={}
    for p in ids:
        P=tuple(np.flatnonzero(S[:,p]).tolist());inc=None if a is None or int(a[p]) in P else int(a[p]);key=(P,inc);groups.setdefault(key,[]).append(int(p))
    return groups


def _packed_groups(S,ids,a,*,block_cells=65536):
    """Experimental exact grouping; bounded cell blocks and arbitrary class axes.

    Pack Boolean support only (no floating arithmetic). An unsupported incumbent
    has its own integer key; zero encodes None. Preserve ascending global IDs
    within every group, including across blocks. The caller sorts group keys
    exactly as the reference implementation before constructing the flow graph.
    """
    K=S.shape[0];width=(K+7)//8;groups={}
    for start in range(0,len(ids),block_cells):
        cells=ids[start:start+block_cells]
        bits=np.packbits(S[:,cells].T,axis=1,bitorder='little')
        unsupported=np.zeros(len(cells),dtype='<u8')
        if a is not None:
            incumbent=a[cells]
            unsupported=np.where(S[incumbent,cells],0,incumbent+1).astype('<u8')
        # For ordinary class counts the full key fits a single integer, so
        # avoid the expensive structured-row sort. Larger axes retain the
        # collision-free general byte-row representation.
        scalar=K+K.bit_length()<=64
        if scalar:
            rows=np.zeros((len(cells),8),np.uint8);rows[:,:width]=bits
            keys=rows.view('<u8').ravel() | (unsupported << np.uint64(K))
            unique,inverse=np.unique(keys,return_inverse=True)
        else:
            rows=np.zeros((len(cells),width+8),np.uint8);rows[:,:width]=bits
            rows[:,width:]=unsupported.view(np.uint8).reshape(-1,8)
            unique,inverse=np.unique(rows,axis=0,return_inverse=True)
        inverse=inverse.ravel();order=np.argsort(inverse,kind='stable')
        ends=np.cumsum(np.bincount(inverse,minlength=len(unique)))
        begin=0
        for row,end in zip(unique,ends):
            if scalar:
                key=int(row);P=tuple(k for k in range(K) if key & (1<<k));inc=key>>K
            else:
                P=tuple(np.flatnonzero(np.unpackbits(row[:width],count=K,bitorder='little')).tolist())
                inc=int.from_bytes(row[width:].tobytes(),'little')
            groups.setdefault((P,inc-1 if inc else None),[]).extend(cells[order[begin:end]].tolist())
            begin=end
    return groups


def grouped_certificate(support,current,mask,quotas,*,packed_groups=False):
    """Keys (supported classes, optional unsupported incumbent); current None=hard.

    Sparse group network uses O(edges) capacity storage, not O(groups²).
    """
    from .contracts import require_mask,require_map,require_quotas
    m=require_mask(mask);q=require_quotas(quotas,int(m.sum()));K=len(q);S=np.asarray(support)
    if S.dtype!=bool or S.shape!=(K,*m.shape):raise InvariantViolationError('Invalid support axis')
    ids=np.flatnonzero(m);S=S.reshape(K,-1);a=None if current is None else require_map(current,m,K).ravel()
    groups=(_packed_groups if packed_groups else _reference_groups)(S,ids,a)
    keys=sorted(groups,key=lambda k:(k[0],-1 if k[1] is None else k[1]));groups={k:groups[k] for k in keys};G=len(keys);sink=G+K+1
    rows=[];cols=[];values=[]
    def edge(i,j,n):
        if n:rows.append(i);cols.append(j);values.append(n)
    for i,(P,inc) in enumerate(keys,1):
        n=len(groups[P,inc]);edge(0,i,n)
        for k in P+(() if inc is None else (inc,)):edge(i,G+1+k,n)
    for k,n in enumerate(q):edge(G+1+k,sink,int(n))
    cap=coo_matrix((np.asarray(values,np.int64),(rows,cols)),shape=(sink+1,sink+1)).tocsr()
    value,f=_solve(cap,0,sink);certificate={k:f[i,G+1:sink].toarray().ravel() for i,k in enumerate(keys,1)}
    if value==len(ids):validate_certificate(groups,certificate,q)
    return value,groups,certificate


def validate_certificate(groups,certificate,quotas):
    K=len(quotas)
    if set(groups)!=set(certificate) or not groups:raise NumericalError('Certificate group axis mismatch')
    total=np.zeros(K,np.int64)
    for (P,inc),ids in groups.items():
        v=np.asarray(certificate[P,inc]);allowed=set(P)|({inc} if inc is not None else set())
        if (tuple(sorted(set(P)))!=P or inc in P or any(not 0<=k<K for k in allowed) or not ids or v.shape!=(K,) or v.dtype.kind not in 'iu' or np.any(v<0) or sum(map(int,v))!=len(ids) or any(v[j] for j in range(K) if j not in allowed)):raise NumericalError('Invalid full certificate')
        total+=v.astype(np.int64)
    if not np.array_equal(total,quotas):raise NumericalError('Certificate quota mismatch')


def _remove_cycles(X):
    # Repeated deterministic DFS of positive directed edges. A cycle removal
    # preserves net class flows and cannot change the source-sink value.
    K=len(X)
    while True:
        state=[0]*K;stack=[];cycle=None
        def dfs(i):
            nonlocal cycle
            state[i]=1;stack.append(i)
            for j in np.flatnonzero(X[i]):
                j=int(j)
                if state[j]==1:cycle=stack[stack.index(j):]+[j];return True
                if state[j]==0 and dfs(j):return True
            stack.pop();state[i]=2;return False
        for i in range(K):
            if state[i]==0 and dfs(i):break
        if cycle is None:return X
        edges=list(zip(cycle,cycle[1:]));d=min(int(X[i,j]) for i,j in edges)
        for i,j in edges:X[i,j]-=d


def error(counts,quotas):return sum(abs(int(a)-int(b)) for a,b in zip(counts,quotas))//2


def _lowest_priority_ids(ids,priority,count):
    """Exact lexicographic subset (priority, global ID), without full sort.

    ids are ascending and unique, as produced by flatnonzero + filtering.
    The caller sorts the union by global ID, so order within this subset is
    immaterial. Partition only identifies the cutoff; ties use ascending IDs.
    """
    count=int(count)
    if count>=len(ids):return ids
    if count<=0:return ids[:0]
    values=priority[ids]
    if len(ids)<128:return ids[np.lexsort((ids,values))[:count]]
    cutoff=np.partition(values,count-1)[count-1]
    lower=ids[values<cutoff]
    tied=ids[values==cutoff][:count-len(lower)]
    return np.concatenate((lower,tied))


def hybrid_select(current,candidates,quotas,priority):
    """2D maps, candidates=-1 means absent; flattened priorities lower first."""
    from .contracts import require_mask,require_map,require_quotas
    a=np.asarray(current);m=require_mask(a>=0);quotas=require_quotas(quotas,int(m.sum()));K=len(quotas);a=require_map(a,m,K).ravel();c=np.asarray(candidates);priority=np.asarray(priority)
    if c.shape!=m.shape or c.dtype.kind not in 'iu' or np.any(c< -1) or np.any(c>=K) or np.any(c[~m]!=-1) or np.any((c>=0)&(c==a.reshape(m.shape))) or priority.shape!=(m.size,) or priority.dtype.kind not in 'iu':raise InvariantViolationError('Invalid FGDC candidates/priorities')
    c=c.ravel();ids=np.flatnonzero(c>=0);counts=np.bincount(a[a>=0],minlength=K);E=error(counts,quotas)
    if not len(ids):return ids
    C=np.bincount(a[ids]*K+c[ids],minlength=K*K).reshape(K,K);trial=counts+C.sum(0)-C.sum(1)
    if error(trial,quotas)<E:return ids
    cap=np.zeros((K+2,K+2),np.int64);cap[1:K+1,1:K+1]=C;cap[0,1:K+1]=np.maximum(counts-quotas,0);cap[1:K+1,K+1]=np.maximum(quotas-counts,0)
    F,f=max_flow(cap,0,K+1);X=_remove_cycles(f[1:K+1,1:K+1].copy());selected=[]
    for i,j in zip(*np.nonzero(X)):
        p=ids[(a[ids]==i)&(c[ids]==j)];selected.extend(_lowest_priority_ids(p,priority,X[i,j]))
    selected=np.asarray(sorted(selected),dtype=np.int64)
    if error(counts+X.sum(0)-X.sum(1),quotas)!=E-F:raise NumericalError('FGDC E-F invariant failed')
    return selected


def transfer_certificate(groups,certificate,chosen,trial,quotas):
    """Return updated certificate if all irreversible departures fit reserves.
    A None result requests the exact full-flow recheck, not infeasibility.
    """
    chosen=set(map(int,chosen));newgroups={k:list(v) for k,v in groups.items()};cert={k:v.copy() for k,v in certificate.items()};K=len(quotas)
    for (P,inc),ids in groups.items():
        if inc is None:continue
        departing=[p for p in ids if p in chosen and trial.ravel()[p]!=inc];d=len(departing)
        if d>len(ids)-int(certificate[P,inc][inc]):return None
        if not d:continue
        target=(P,None);newgroups.setdefault(target,[]).extend(departing);cert.setdefault(target,np.zeros(K,np.int64));departed=set(departing);newgroups[P,inc]=[p for p in ids if p not in departed]
        remaining=d
        for k in P:
            n=min(remaining,int(cert[P,inc][k]));cert[P,inc][k]-=n;cert[target][k]+=n;remaining-=n
        if remaining:raise NumericalError('Certificate transfer exhausted supported reserve')
    newgroups={k:sorted(ids) for k,ids in newgroups.items() if ids};cert={k:cert[k] for k in newgroups}
    validate_certificate(newgroups,cert,quotas)
    return newgroups,cert
