"""Compile M1.1 endpoint prohibitions into the existing FLUS mask contract.

Only the phase's origin class is used; no K*K*H*W spatial tensor. The
validation-only code registry check may inspect holdout class membership,
never its spatial layout for constructing the numerical masks.
"""
import hashlib
import numpy as np
from prediktor_core.common.types import immutable_array
from prediktor_core.common.exceptions import InvalidClassError
from .identity import configuration_digest


def compile_restrictions(constraints, codes, initial, sim, binary, check_project_codes, warnings):
    """Return destination masks and deterministic verification diagnostics.

    binary(raster,label) verifies complete binary coverage and records identity.
    check_project_codes(missing) returns the missing codes present elsewhere
    in the declared history, solely to reject invalid explicit selectors.
    """
    K=len(codes);idx={c:i for i,c in enumerate(codes)};phase_codes=set(codes)
    areas=sorted(constraints['restriction_areas'],key=lambda a:a['id'])
    rules=constraints['transition_rules']
    explicit={c for r in rules for side in ('from','to') if r[side]!='all' for c in r[side]}
    missing=explicit-phase_codes
    unknown=missing-check_project_codes(missing) if missing else set()
    if unknown:raise InvalidClassError(f'Unknown spatial restriction class code(s): {sorted(unknown)}')
    by_area={a['id']:set() for a in areas};canonical_rules=[];diagonal_only=set()
    for r in rules:
        sels={s:('all' if r[s]=='all' else sorted(r[s])) for s in ('from','to')}
        canonical_rules.append({'area_id':r['area_id'],**sels})
        f=phase_codes if sels['from']=='all' else phase_codes.intersection(sels['from'])
        t=phase_codes if sels['to']=='all' else phase_codes.intersection(sels['to'])
        pairs={(i,j) for i in f for j in t if i!=j};by_area[r['area_id']].update(pairs)
        if f and t and not pairs:diagonal_only.add(r['area_id'])
    for key in sorted(diagonal_only):warnings.append(f"Restriction area {key}: diagonal-only rule has no effect; persistence remains allowed")
    if missing:warnings.append(f'Spatial restriction codes not applicable to phase class axis: {sorted(missing)}')
    dest={};details=[]
    for a in areas:
        key=a['id'];mask=sim if a['scope']=='domain' else binary(a['raster'],f'restriction_area:{key}')
        pairs=sorted(by_area[key]);by_source={}
        for i,j in pairs:by_source.setdefault(i,[]).append(j)
        for i,targets in by_source.items():
            selected=mask & (initial==idx[i])
            if not selected.any():continue
            for j in targets:
                k=idx[j]
                if k not in dest:dest[k]=selected.copy()
                else:dest[k] |= selected
        if not pairs:warnings.append(f'Restriction area {key}: no applicable off-diagonal rule')
        details.append({'area_id':key,'active_cells':int(mask.sum()),'pairs':[list(p) for p in pairs]})
    # Same byte order and Boolean tensor shape as flus.contracts.hard_allowed;
    # calculate digest one plane at a time, avoiding a second full tensor.
    h=hashlib.sha256();allowed_counts=[]
    for k in range(K):
        plane=sim.copy()
        if k in dest:plane &= ~dest[k]
        h.update(memoryview(np.ascontiguousarray(plane)).cast('B'))
        allowed_counts.append(int(plane.sum()))
    unique_rules={configuration_digest(r):r for r in canonical_rules}
    canonical={'restriction_areas':areas,'transition_rules':[unique_rules[h] for h in sorted(unique_rules)]}
    meta={'contract':'endpoint_restrictions_v1','configuration':canonical,'resolved_areas':details,
          'phase_class_codes':list(codes),'inactive_codes':sorted(missing),
          'hard_allowed':{'dtype':np.dtype(bool).str,'shape':[K,*sim.shape],'sha256':h.hexdigest()},
          'allowed_cells_by_class':dict(zip(map(str,codes),allowed_counts))}
    return tuple((k,immutable_array(d)) for k,d in sorted(dest.items())),meta
