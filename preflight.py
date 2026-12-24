"""Read-only verification via the actual packaged Core; no run or output creation."""
from pathlib import Path
import hashlib


def check(project, plan, phase):
    from prediktor_core.execution.admission import load_execution_project
    from prediktor_core.m13_cli import read_plan
    from prediktor_core.inputs.verification import verify_phase
    from prediktor_core.execution.regional_scope import RegionalScope
    from prediktor_core.ctmc.report import plain
    from prediktor_core.bootstrap.blocks import from_verified
    from prediktor_core.inputs.portable import portable_root
    from prediktor_core.inputs.project_import import descriptors, _inventory
    from prediktor_core.inputs.identity import configuration_digest
    from prediktor_core.flus.contracts import hard_allowed
    if phase not in ('validation','final'):raise ValueError('Invalid phase')
    paths=[Path(p).resolve(strict=True) for p in (project,plan)]
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    hashes=[digest(p) for p in paths]
    c=load_execution_project(paths[0]);p=read_plan(paths[1]);d=c.to_dict()
    if d['schema_version']=='2.0' and (d['sensitivity'] or d['workflow'] not in ('all',phase)):
        raise ValueError('M1.3 does not implement requested workflow/sensitivity')
    # Draft copies may not qualify for the canonical portable contract; still
    # check any content-addressed managed input under the source project's tree.
    portable=portable_root(c)
    if portable is None and d['schema_version']=='2.0':
        root=paths[0].parent
        if root.name=='Run_configs':root=root.parent
        for category,row in descriptors(d):
            f=c.resolve_path(row['path']).resolve()
            if f.is_relative_to(root/'Input_data'):
                if f.parent.parent!=root/'Input_data'/category or f.parent.name!=configuration_digest({'primary':f.name,'files':_inventory(f)}):
                    raise ValueError('Managed input checksum or category differs: '+str(f))
    v=verify_phase(c,phase,strict_holdout=True)
    regional=None if p.regional is None else RegionalScope(p.regional,c,v)
    # Exercise same block and restriction construction as actual preparation.
    from_verified(v,p.block_side)
    hard_allowed(v.initial_lulc,v.domains.simulation_mask,v.classes.size,v.no_change,v.destination_masks,v.transition_allowed)
    if hashes!=[digest(x) for x in paths]:raise ValueError('Configuration changed during verification')
    return plain({'status':'PASS','phase':phase,'project':str(paths[0]),'plan':str(paths[1]),'project_sha256':hashes[0],'plan_sha256':hashes[1],
                  'origin':v.origin,'targets':v.targets,'classes':v.classes.codes,'n_cal':v.domains.n_cal,'n_sim':v.domains.n_sim,
                  'warnings':v.metadata.get('warnings',[]),'input_identity':'managed_bundle_v1' if portable is not None else 'path_bound','regional':None if regional is None else regional.metadata,
                  'quantity_cap':p.B,'spatial_member_cap':p.spatial_B,'block_side_cells':p.block_side,
                  'solver':p.solver,'bootstrap_method':p.bootstrap_method,'quantity_precision_method':p.quantity_precision_method,
                  'limits':'Input and configuration verification only; no RF fitting, CTMC calibration, allocation, memory or predictive guarantee.'})
