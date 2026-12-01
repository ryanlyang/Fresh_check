"""Versioned native-only provenance; old campaigns are always read-only.

Unrelated new model/docs files do not participate in this identity. Legacy
controls without this evidence require a separately reviewed compatibility
bridge or a fresh control; there is no permissive fallback.
"""
from pathlib import Path
from .config import SCOPED_NATIVE,CLASSES,recipe,COUNTS,PLATFORMS,PARITY
from . import protocol as P

def compatible(donor,expected):
    """Strict native-only bridge to the unchanged selective-depth SPORC control.

    No foreign code is imported. Shared native/data/environment contracts must
    match, and every old method-local utility must match our audited local
    depth-runtime source. A drifted/unrecognized donor is never grandfathered.
    """
    if donor==expected:return True
    strip=lambda row:{k:v for k,v in row.items() if k not in ('content_hash','scoped_source')}
    if strip(donor)!=strip(expected):return False
    before=donor.get('scoped_source',{});after=expected.get('scoped_source',{})
    old={p:h for p,h in before.items() if p.startswith('part_ev_depth_routing/')}
    new={p:h for p,h in after.items() if p.startswith('part_ev_modes/')}
    if {p.replace('part_ev_depth_routing/','') for p in old}!={
            p.replace('part_ev_modes/','') for p in new}:return False
    if {p:h for p,h in before.items() if p not in old}!={p:h for p,h in after.items() if p not in new}:return False
    local=Path(__file__).resolve().parents[1]
    return bool(old) and all((local/p).is_file() and P.sha(local/p)==h for p,h in old.items())

def identity(source,spec,initial_sha256):
    source=Path(source)
    return P.hashed(dict(schema='native_lw_state_ev_two_a100_syncbn_v1',
        scoped_source={p:P.sha(source/p) for p in SCOPED_NATIVE},
        installed_reference=spec['environment'],initial_state_sha256=initial_sha256,
        architecture='state_layerwise',parameters=COUNTS['control'],seed=101,classes=CLASSES,
        recipe=recipe(),resources=PLATFORMS['sporc'],data_config_sha256=spec['data_config_sha256'],
        data_contents_sha256=spec['data_contents_sha256'],inventory=spec['inventory'],
        execution_policy=dict(train_rng='seed101_plus_rank_after_loader_setup_then_saved_rank_rng_on_replay',
            world_size=2,global_batch=512,local_batch=256,rank_shards='native_disjoint_rank_worker_files',
            batchnorm='SyncBatchNorm',
            validation='continuous_separate_2worker_stream',selection='first_max_accuracy_50_checks',
            full_validation='native_finite_file_workers0',
            optimizer='full_ranger_v1_attempts_1M_successful_lookahead6',
            precision='fp16_native_fp32_validation_tf32_false_cudnn_benchmark_false',
            restart_policy=PARITY,checkpoint='complete_state_1000_and_pre_post_validation_v1')))

def audit(run,expected,*,recompute=False):
    run=Path(run)
    if not run.is_absolute() or run!=run.resolve(strict=True) or run.name!='seed_101':
        raise ValueError('Canonical absolute completed seed_101 control run required')
    root=run.parents[2];output=root.parent
    donor=P.checked(output/'native_control_identity.json')
    if not compatible(donor,expected):raise ValueError('Native control compatibility evidence differs; review a fresh control')
    spec=P.checked(output/'production.json')
    if spec['platform']!='sporc' or spec['resources']!=PLATFORMS['sporc']:
        raise ValueError('Control must be two same-node A100s/DDP/SyncBatchNorm')
    launch=P.checked(output/'launch.json');prepared=P.checked(output/'campaign.json')
    if P.checked(root/'campaign.json')!=spec:raise ValueError('Donor production campaign copy differs')
    for field in ('inventory','data_config_sha256','data_contents_sha256'):
        if spec[field]!=donor[field] or prepared[field]!=donor[field]:
            raise ValueError('Donor data/preprocessing provenance differs: '+field)
    if (spec['environment']!=donor['installed_reference'] or prepared['environment']!=donor['installed_reference']
            or P.digest(P.read(output/'data_contents.json'))!=donor['data_contents_sha256']
            or spec['parameters']['control']!=COUNTS['control']):
        raise ValueError('Donor environment/capacity/content provenance differs')
    manifest=P.read(output/'source_manifest.json')
    if (P.inventory(output/'source')!=manifest or P.digest(manifest)!=launch['source_sha256']
            or spec['source_sha256']!=launch['source_sha256'] or prepared['source_sha256']!=spec['source_sha256']
            or spec['campaign_sha256']!=prepared['content_hash']
            or spec['recipes']['ranger_full_v1']!=recipe()):
        raise ValueError('Donor source/preparation/execution provenance changed')
    admitted=P.checked(output/'benchmark.json')
    raw=P.checked(output/'raw/control.json')
    if (P.sha(output/'benchmark.json')!=spec['benchmark_sha256']
            or admitted['campaign_sha256']!=prepared['content_hash']
            or admitted['runtime']!=spec['runtime']
            or admitted['raw_sha256']['control']!=P.sha(output/'raw/control.json')
            or raw['arm']!='control' or raw['parameters']!=COUNTS['control'] or raw['finite_state'] is not True):
        raise ValueError('Donor native benchmark admission provenance changed')
    task=next(t for t in spec['tasks'] if t['architecture']=='control')
    if task!=P.task('control'):raise ValueError('Control task/seed/recipe identity differs')
    if run!=root/'runs'/task['run_id']/'seed_101':raise ValueError('Control run path/task mismatch')
    from part_ev_state_fullscale.reporting import validate_training
    from part_ev_message_study.controls import validate_evaluation,runtime_identity
    from .engine import expected_runtime
    from .metrics import classification_metrics
    trained=validate_training(root,spec,task,runtime_identity(expected_runtime(spec)))
    state=trained['training']
    if (state.get('successful_updates')!=1000000-state['amp_skipped_steps']
            or state.get('train_batches_consumed')!=1000000 or state.get('validation_batches_consumed')!=125000
            or not 0<=state['amp_skipped_steps']<50000):raise ValueError('Control exposure/restart counters differ')
    if any(c.get('campaign_sha256')!=spec['content_hash'] or c.get('task')!=task for c in trained['validation_checks']):
        raise ValueError('Control validation provenance differs')
    row,labels=validate_evaluation(root,spec,task,trained,
        recompute=classification_metrics if recompute else None)
    # Decode the selected whole checkpoint once and enforce exact native keys.
    from part_ev_fullscale.checkpoint import trusted_load
    from .model import deployment
    from .native import build_native
    from part_ev_fullscale.checkpoint import seed_everything
    seed_everything(101);base=build_native(trim=False)
    exported=trusted_load(run/'best_model_val.pt');selected=exported['model']
    if exported.get('deployment')!=deployment('control'):raise ValueError('Control deployment metadata differs')
    from .runtime import finite_state
    if not finite_state(selected):raise ValueError('Nonfinite reused weights')
    base.load_state_dict(selected,strict=True)
    files={str(root/p):h for p,h in row['artifact_sha256'].items()}
    files.update({str(output/n):P.sha(output/n) for n in
        ('native_control_identity.json','production.json','launch.json','source_manifest.json','campaign.json',
         'benchmark.json','raw/control.json')})
    files[str(output/'data_contents.json')]=P.sha(output/'data_contents.json')
    for p,h in donor['scoped_source'].items():
        if manifest.get(p)!=h or P.sha(output/'source'/p)!=h:raise ValueError('Donor scoped source changed')
    # All its submission attempts must have unambiguous accounting before reuse.
    from .submission import job_states,journal
    jobs=[]
    for path in [output/'production_submissions.json',*sorted(output.glob('resume_*_submissions.json'))]:
        rows=P.read(path)
        for r in rows:
            if not r.get('phase','').endswith('_control'):continue
            if r.get('status')!='recorded' or not r.get('job','').isdecimal():
                raise ValueError('Uncertain native control submission history')
            jobs.append(r['job'])
    states=job_states(set(jobs)) if jobs else {}
    if not states or any(s not in ('COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY',
        'NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED','SPECIAL_EXIT') for s in states.values()):
        raise ValueError('Donor accounting incomplete/active; reuse blocked')
    return P.hashed(dict(run=str(run),identity_sha256=donor['content_hash'],files=files,
        production_sha256=spec['content_hash'],result=row,accounting=states)),labels

def verify(audit):
    for path,checksum in audit['files'].items():
        if P.sha(path)!=checksum:raise ValueError('Reused control artifact changed: '+path)
