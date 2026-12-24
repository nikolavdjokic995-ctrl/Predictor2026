"""Experimental workload-derived planning, not a hard RAM/disk limit.

Node occupancy is an explicit stress scenario, never an estimate of the
actual tree size or a restriction on the scientific search space.
"""
from prediktor_core.common.exceptions import ResourceError, InputVerificationError
from prediktor_core.inputs.verification import verify_phase
from prediktor_core.bootstrap.npi import pilot_plan
from prediktor_core.random_forest.worker_budget import RFWorkerBudget
from .admission import load_execution_project, admit_run
from .large_domain_resources import LargeDomainResources
from .resources import estimate_ensemble_storage, available_resources

MIB = 1024**2


def phase_workload(*, rows, classes, predictors, cells, horizons, folds,
                   pilot_blocks, pilot_max, ensemble_size, node_percent):
    """Integer payload scenarios; no compression credit or assumed fold balance.

    Use all RF rows as the training-row ceiling for each fold and final model.
    The 64-byte node layout is verified for the pinned sklearn runtime in
    R10B7C; 8 bytes per class is the value array. Sparse matrix payload uses
    at most one nonzero per original predictor per row and 64-bit indices.
    RAM factors and thread scratch allowances are engineering heuristics.
    """
    values = (rows, classes, predictors, cells, horizons, folds, pilot_max, ensemble_size, node_percent)
    if any(type(x) is not int or x < 1 for x in values) or node_percent > 100:
        raise ResourceError('Invalid workload scenario')
    if any(type(b) is not int or b < 1 or b > cells for b in pilot_blocks):
        raise ResourceError('Invalid pilot block count')
    nodes = ((2*rows-1)*node_percent+99)//100
    # Max n_estimators in the unchanged RF search space, no depth cap.
    forest = 500*nodes*(64+8*classes)
    # Include a conservative per-row pointer allowance for sparse CSC even
    # if each categorical predictor has a distinct value at each row.
    fold = rows*(20*predictors+8)+16
    raw = rows*(8*predictors+24)
    probabilities = 8*rows*classes
    # Two forest payloads allow for serialization/transient copies. Not a cap.
    fixed = 128*MIB+2*forest+4*fold+3*raw+4*probabilities
    thread = 64*MIB+64*rows
    # Selected models, final model, their probabilities, encoded folds,
    # and pilot weight compact JSON bound; no compression assumed.
    rf_disk = 2*((folds+1)*forest+folds*(fold+probabilities)+raw)
    pilot_disk = sum(3*b+2 for b in pilot_blocks)*pilot_max
    ensemble = estimate_ensemble_storage(cells,classes,ensemble_size,horizons,8)
    from .durable import map_storage_dtype
    compact_width=map_storage_dtype(classes).itemsize
    compact_maps=cells*ensemble_size*horizons*compact_width
    return {'rf_rows':rows,'classes':classes,'predictors':predictors,
            'cells':cells,'node_percent':node_percent,'trees':500,
            'nodes_per_tree_scenario':nodes,'forest_payload_bytes':forest,
            'fixed_bytes':fixed,'bytes_per_thread':thread,
            'rf_disk_scenario_bytes':rf_disk,'pilot_weight_disk_upper':pilot_disk,
            'additional_phase_disk_bytes':rf_disk+pilot_disk,
            'ensemble_payload_estimate_bytes':ensemble['total_payload_estimate'],
            'terminal_map_storage_itemsize':compact_width,
            'terminal_map_payload_bytes':compact_maps,
            'terminal_map_payload_saving_vs_int64':ensemble['confirmed_maps_payload']-compact_maps}


def automatic_rf_group(reports, *, memory_reserve_bytes, available, force_group=False, max_workers=None):
    """Choose ordinary RF if its planning scenario fits, else co-plan groups and threads.

    Use the same worst-case two-copy tree payload and fixed/thread allowances
    as plan_workload/plan_rf_workers. Do not equate admitted threads with
    effective concurrency: a group cannot train more trees than it contains.
    Select the best feasible effective concurrency, prefer more admitted
    threads on ties (shallower objective groups can use them), then larger
    groups on remaining ties. No occupancy credit or new memory allowance.
    The result remains a frozen technical estimate, not an RSS quota.
    """
    if (not reports or type(available.memory_bytes) is not int or available.memory_bytes<0
            or type(available.cpus) is not int or available.cpus<1
            or (max_workers is not None and (type(max_workers) is not int or max_workers<1))):
        raise ResourceError('Invalid automatic RF resource estimate')
    fixed=max(r['fixed_bytes'] for r in reports)
    thread=max(r['bytes_per_thread'] for r in reports)
    room=available.memory_bytes-memory_reserve_bytes
    if fixed+thread<=room and not force_group:
        return None
    base=max(r['fixed_bytes']-2*r['forest_payload_bytes'] for r in reports)
    worst=max(2*(2*r['rf_rows']-1)*(64+8*r['classes']) for r in reports)
    cpu=max(1,available.cpus-1)
    if max_workers is not None:cpu=min(cpu,max_workers)
    choices=[]
    for batch in range(1,33):
        admitted=min(cpu,(room-base-batch*worst)//thread)
        if admitted>=1:choices.append((min(batch,admitted),admitted,batch))
    if not choices:raise ResourceError('Insufficient estimated memory even for one worst-case RF tree with transient copy')
    return max(choices)[2]


def plan_workload(project, *, workflow=None, profile=None, node_percent,
                  max_workers=None, disk_reserve_bytes=512*MIB,
                  memory_reserve_bytes=512*MIB, rf_group_memory_bytes=None,
                  auto_group=False, frozen_group_batch=None, available=None, grouped_sensitivity=False, staged_disk=False):
    """Read-only verification of phases, then freeze the largest scenario.

    No run created. Verified arrays are released between phases. The actual
    controller still verifies input identity and rechecks available resources.
    Neither the estimate nor passing admission guarantees sufficient resources.
    """
    if type(node_percent) is not int or not 1 <= node_percent <= 100:
        raise ResourceError('RF node occupancy scenario must be 1..100 percent')
    if rf_group_memory_bytes is not None and (type(rf_group_memory_bytes) is not int or rf_group_memory_bytes < 1):
        raise ResourceError("Invalid grouped RF tree payload budget")
    if type(auto_group) is not bool or (auto_group and rf_group_memory_bytes is not None):
        raise ResourceError('Choose automatic or explicit RF group budgeting, not both')
    if frozen_group_batch is not None and (type(frozen_group_batch) is not int or not 1<=frozen_group_batch<=32 or auto_group or rf_group_memory_bytes is not None):
        raise ResourceError('Invalid frozen RF group size')
    config = load_execution_project(project)
    profile = profile or config.reference_profile
    workflow, phases, plan = admit_run(config, workflow, profile)
    requested=plan is not None and any(a['status']!='NOT_REQUESTED' for p in plan['phases'] for a in p['analyses'])
    if type(grouped_sensitivity) is not bool or grouped_sensitivity!=requested:
        raise InputVerificationError('Requested sensitivity requires explicit grouped sensitivity resource planning')
    if grouped_sensitivity and rf_group_memory_bytes is None and frozen_group_batch is None and not auto_group:
        raise ResourceError('Grouped sensitivity requires automatic, explicit or frozen tree groups')
    if type(staged_disk) is not bool:raise ResourceError('Invalid staged disk selection')
    reports = []
    for phase in phases:
        v = verify_phase(config,phase)
        g = v.domains.grid
        pp = pilot_plan(v.domains.calibration_mask,[y for y,_ in v.historical])
        blocks = [min(v.domains.n_cal,((g.rows+s-1)//s)*((g.cols+s-1)//s)) for s in pp.sides] if pp.feasible and pp.roles[1]!=pp.roles[2] else []
        item = phase_workload(rows=sum(int(m.sum()) for _,m in v.rf_masks),
                              classes=v.classes.size,predictors=len(config.to_dict()['predictors']),
                              cells=g.rows*g.cols,horizons=len(v.targets),folds=profile.rf_folds,
                              pilot_blocks=blocks,pilot_max=max(profile.pilot_sizes),
                              ensemble_size=profile.ensemble_size,node_percent=node_percent)
        if grouped_sensitivity:
            pp=next(p for p in plan['phases'] if p['phase']==phase)
            counts={a['analysis']:len(a['alternatives']) for a in pp['analyses']}
            rows=item['rf_rows'];K=item['classes'];cells=item['cells'];H=len(v.targets);F=profile.rf_folds
            # Additional simultaneous nominal RF/report arrays, one alternative
            # at a time, and paired product scratch. Heuristics, not RSS caps.
            retained=(rows*(8*item['predictors']+24+8*K+64*(F+2))
                      + 8*K*cells*H + 128*MIB)
            paired_scratch=cells*(64*K+128)+profile.ensemble_size*(512+128*K)*H
            item['sensitivity_retained_reference_bytes']=retained
            item['sensitivity_pair_scratch_bytes']=paired_scratch
            item['fixed_bytes']+=retained+paired_scratch
            # Durable ablation stores its own samples, folds, forests, and
            # suitability. Reference maps are budgeted separately in controller.
            # Include two uncompressed suitability copies per RF scenario.
            extra_rf=counts['predictor']*(item['rf_disk_scenario_bytes']+16*K*cells*H)
            extra_products=(counts['predictor']+counts['spatial'])*H*cells*(48*K+128)
            item['sensitivity_rf_disk_scenario_bytes']=extra_rf
            item['sensitivity_product_disk_allowance']=extra_products
            item['additional_phase_disk_bytes']+=extra_rf+extra_products
            item['sensitivity_alternatives']=counts
            item['sensitivity_ensemble_payload_estimate_bytes']=(counts['predictor']+counts['spatial'])*item['ensemble_payload_estimate_bytes']
            item['all_scenarios_terminal_map_payload_saving_vs_int64']=(1+counts['predictor']+counts['spatial'])*item['terminal_map_payload_saving_vs_int64']
        # The actual NPI side is not known before the pilot. Show a side=1
        # weight-only scenario separately; do not alter frozen admission.
        from .large_domain_resources import main_weight_payload
        item['main_weight_side1_scenario']=main_weight_payload(g.rows,g.cols,v.domains.n_cal,1,profile.ensemble_size,len(v.targets))
        reports.append({'phase':phase,'pilot_block_upper':blocks,**item})
        del v
    batch = frozen_group_batch
    automatic = None
    if auto_group:
        a=available if available is not None else available_resources()
        batch=automatic_rf_group(reports,memory_reserve_bytes=memory_reserve_bytes,available=a,force_group=grouped_sensitivity or staged_disk,max_workers=max_workers)
        automatic={'mode':'grouped' if batch is not None else 'ordinary',
                   'available_memory_bytes':a.memory_bytes,'group_size':batch,
                   'reason':'staged disk or grouped sensitivity requires grouped models' if grouped_sensitivity or staged_disk else ('ordinary estimate fits' if batch is None else 'ordinary estimate exceeds available memory')}
    if rf_group_memory_bytes is not None or batch is not None:
        # The RF disk scenario is still explicit, but group RAM uses the
        # full binary-tree node ceiling, independent of assumed occupancy.
        # Two payload copies accommodate the active group and transients.
        # This is a payload budget, NOT a process RSS quota.
        worst = max(2*(2*r['rf_rows']-1)*(64+8*r['classes']) for r in reports)
        if rf_group_memory_bytes is not None:batch = min(32,rf_group_memory_bytes//worst)
        if batch < 1:
            raise ResourceError('Grouped RF budget cannot admit one worst-case tree with transient copy')
        for r in reports:
            tree = (2*r['rf_rows']-1)*(64+8*r['classes'])
            r['rf_tree_batch_size'] = batch
            r['group_tree_payload_upper'] = tree*batch
            r['group_memory_budget_bytes'] = rf_group_memory_bytes if rf_group_memory_bytes is not None else worst*batch
            r['fixed_bytes'] += 2*(tree*batch-r['forest_payload_bytes'])
            # Group publication holds scratch and confirmed files; original
            # disk scenario already includes two complete copies per model.
            # Allow additional file metadata per group, without claiming quota.
            overhead = 2*(profile.rf_folds+1)*((500+batch-1)//batch)*4096
            if grouped_sensitivity:overhead*=1+r['sensitivity_alternatives']['predictor']
            r['group_metadata_disk_allowance'] = overhead
            r['additional_phase_disk_bytes'] += overhead
    if grouped_sensitivity:
        for r in reports:
            r['phase_payload_estimate_bytes']=r['additional_phase_disk_bytes']+r['ensemble_payload_estimate_bytes']+r['sensitivity_ensemble_payload_estimate_bytes']
            # Diagnostic only: the old admission scenario counts two copies
            # of every selected forest. Owned atomic transfer removes that
            # duplicate. Retain the actual admission policy until Windows
            # acceptance and representative end-to-end disk measurements.
            duplicate=(1+r['sensitivity_alternatives']['predictor'])*(profile.rf_folds+1)*r['forest_payload_bytes']
            r['selected_forest_duplicate_scenario_bytes']=duplicate
            r['phase_payload_transfer_scenario_bytes']=r['phase_payload_estimate_bytes']-duplicate
    # These diagnostics are not a new admission policy. Sum per-phase
    # scenarios (including scratch in each phase), because prior confirmed
    # phase results remain on disk. Never present independent checks as a
    # cumulative run guarantee. Only structurally proven payload reductions
    # are credited; no assumed joblib compression ratio or node occupancy.
    for r in reports:
        scenarios=1+sum(r.get('sensitivity_alternatives',{}).get(k,0) for k in ('predictor','spatial'))
        old=r['additional_phase_disk_bytes']+scenarios*r['ensemble_payload_estimate_bytes']
        map_saving=scenarios*r['terminal_map_payload_saving_vs_int64']
        # Direct owned transfer applies only to grouped model publication.
        # Ordinary RF models are not credited with this reduction.
        duplicate=(1+r.get('sensitivity_alternatives',{}).get('predictor',0))*(profile.rf_folds+1)*r['forest_payload_bytes'] if batch is not None else 0
        main_weights=r['main_weight_side1_scenario']['weight_only_payload_upper']
        r['disk_diagnostics']={'uncompressed_phase_scenario_bytes':old,
            'compact_terminal_map_saving_bytes':map_saving,
            'owned_group_transfer_saving_bytes':duplicate,
            'adjusted_phase_payload_scenario_bytes':old-map_saving-duplicate,
            'main_weight_side1_scenario_bytes':main_weights,
            'adjusted_with_side1_weights_scenario_bytes':old-map_saving-duplicate+main_weights}
    stage_rows=[]
    if staged_disk:
        if batch is None:raise ResourceError('Staged disk admission requires grouped RF')
        for r in reports:
            # Retain the uncompressed RF scenario; no assumed compression or
            # occupancy credit. Group overhead apportioned to each RF scenario.
            counts=r.get('sensitivity_alternatives',{})
            n=counts.get('predictor',0);sp=counts.get('spatial',0)
            overhead=r.get('group_metadata_disk_allowance',0)//(1+n)
            rf=r['rf_disk_scenario_bytes']+overhead
            extra_rf=r.get('sensitivity_rf_disk_scenario_bytes',0)//n if n else 0
            products=r.get('sensitivity_product_disk_allowance',0)//(n+sp) if n+sp else 0
            ensemble=r['ensemble_payload_estimate_bytes']
            stage_rows.append((r['phase'],rf,r['pilot_weight_disk_upper'],extra_rf+overhead+ensemble+products if n else 0,ensemble+products if sp else 0))
    policy = LargeDomainResources(RFWorkerBudget(max(r['fixed_bytes'] for r in reports),
                         max(r['bytes_per_thread'] for r in reports),max_workers=max_workers,
                         memory_reserve_bytes=memory_reserve_bytes),
                         max(r['additional_phase_disk_bytes'] for r in reports),disk_reserve_bytes,rf_node_percent=node_percent,rf_tree_batch_size=batch,grouped_sensitivity=grouped_sensitivity,staged_disk=tuple(stage_rows))
    keys=('uncompressed_phase_scenario_bytes','compact_terminal_map_saving_bytes','owned_group_transfer_saving_bytes','adjusted_phase_payload_scenario_bytes','main_weight_side1_scenario_bytes','adjusted_with_side1_weights_scenario_bytes')
    cumulative={k:sum(r['disk_diagnostics'][k] for r in reports) for k in keys}
    cumulative['adjusted_with_reserve_scenario_bytes']=cumulative['adjusted_with_side1_weights_scenario_bytes']+disk_reserve_bytes
    cumulative['scope']='Sum of independent phase payload scenarios, including phase scratch and side=1 reference main weights; no compression credit, not a measured peak or hard upper bound. Excludes temporal alternatives, metadata and filesystem overhead. Does not change admission.'
    return policy, {'workflow':workflow,'phases':reports,'policy':policy.manifest(),'cumulative_disk_diagnostics':cumulative,
                    **({'automatic_rf_selection':automatic} if automatic is not None else {}),
                    'scope':'explicit RF tree-size scenario and heuristic allocations, not measured peak or guarantee; excludes other process overhead, metadata, WAL, checkpoints and filesystem overhead'}


def preview_admission(policy, report, output_path, *, available=None, free_bytes=None):
    """Inspect the existing full-phase admission scenario without making a run.

    Use the SAME frozen maximum additional-phase allowance as the controller.
    Later phases may have less free disk space; NPI-derived main weights and
    non-payload overhead are not part of this preview. No guarantees or writes.
    """
    from pathlib import Path
    import shutil
    from dataclasses import asdict
    from prediktor_core.random_forest.worker_budget import plan_rf_workers
    path=Path(output_path).resolve()
    existing=path
    while not existing.exists() and existing!=existing.parent:existing=existing.parent
    if not existing.is_dir():raise ResourceError('Output path is not a directory')
    free=shutil.disk_usage(existing).free if free_bytes is None else free_bytes
    if type(free) is not int or free<0:raise ResourceError('Invalid available disk space')
    a=available if available is not None else available_resources()
    memory={'available_bytes':a.memory_bytes,'cpus':a.cpus,'sufficient':False}
    try:
        rf=plan_rf_workers(policy.rf,available=a)
        memory.update(sufficient=True,workers=rf.workers,estimated_additional_bytes=rf.estimated_additional_bytes)
    except ResourceError as exc:memory['reason']=str(exc)
    phases=[]
    for r in report['phases']:
        ensemble=r['ensemble_payload_estimate_bytes']+r.get('sensitivity_ensemble_payload_estimate_bytes',0)
        required=ensemble+policy.additional_phase_disk_bytes+policy.disk_reserve_bytes
        if policy.staged_disk:
            stages={k:policy.stage_bytes(r['phase'],k)+policy.disk_reserve_bytes for k in ('rf','pilot','predictor','spatial')}
            stages['main_side1_scenario']=r['ensemble_payload_estimate_bytes']+r['main_weight_side1_scenario']['weight_only_payload_upper']+policy.disk_reserve_bytes
            required=max(stages.values())
        phases.append({'phase':r['phase'],'required_bytes':required,'free_bytes':free,
                       **({'stage_required_bytes':stages} if policy.staged_disk else {}),
                       'sufficient':free>=required,'shortfall_bytes':max(0,required-free)})
    return {'output_path':str(path),'checked_directory':str(existing),
            'memory':memory,'rf_tree_batch_size':policy.rf_tree_batch_size,
            'phases':phases,'current_estimates_fit':memory['sufficient'] and all(p['sufficient'] for p in phases),
            'cumulative_disk_diagnostics':report.get('cumulative_disk_diagnostics'),
            'scope':('Independent stage scenarios at current free space, including side=1 main weights; not cumulative or a guarantee. Resume may conservatively recheck an entire stage. No compression credit.' if policy.staged_disk else 'Independent per-phase checks against currently free space; not total run storage, a promise of admission, or a quota. Includes the frozen maximum additional-phase scenario and disk reserve. Excludes later main-weight and non-payload overhead.')}
