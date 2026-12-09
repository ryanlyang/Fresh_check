"""Standard-library provenance; donor science and its probe remain read-only."""
from pathlib import Path
from part_ev_depth_identity.protocol import canonical,checked,digest,read,sha,verify_inventory,write_new

SCHEMA='covariance_sporc_continuation_diagnostic_v1'
POLICY=dict(default_partition='tier3',allowed_partitions=['tier3','debug'],walltime_seconds=7200,
    shutdown_margin_seconds=300,gpus=2,gpu_type='a100',cpus=8,host_memory_gib=128,threads=2,
    local_batch=256,global_batch=512,workers=1,seed=101,prefix_updates=3,continuation_updates=3,
    maximum_optimizer_attempts_per_rank=54,
    instrumentation=['low','projection_gradients_step_states'],
    trials=['uninterrupted','same_model_memory','rebuilt_memory','rebuilt_disk','fresh_uninterrupted'],
    retained_probe='optional_read_only_supplemental_reference_and_repeat_not_original_uninterrupted',
    retained_traced_followup='bounded_two_trials_only_if_any_low_retained_comparison_fails_original_rules',
    durable_core_report='authenticated_low_and_traced_before_optional_retained',
    threshold=.99,threshold_dtype='torch.float64',max_threshold_examples=32,
    checkpoint_budget_bytes=128*2**20,json_file_budget_bytes=32*2**20,
    output_budget_bytes=512*2**20,maximum_files=96,
    root_split='train_only',data_payloads_saved=False,independent_test_opened=False,
    authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,
    changes_comparison_rules=False,exact_restore_required=True)
FILES=('part_ev_covariance_continuation/__init__.py','part_ev_covariance_continuation/protocol.py',
    'part_ev_covariance_continuation/comparison.py','part_ev_covariance_continuation/trace.py',
    'part_ev_covariance_continuation/engine.py','scripts/diagnose_part_ev_covariance_continuation.py',
    'scripts/submit_part_ev_covariance_continuation.py','sbatch/run_part_ev_covariance_continuation.sh',
    'sbatch/submit_part_ev_covariance_continuation.sh',
    'part_ev_depth_identity/__init__.py','part_ev_depth_identity/protocol.py')


def donor(campaign):
    campaign=canonical(campaign)
    spec=checked(campaign/'campaign.json');launch=checked(campaign/'launch.json');r=launch.get('resources',{})
    if (spec.get('schema')!='part_ev_readouts_sporc_v1' or launch.get('schema')!=spec['schema']
        or spec.get('method')!='covariance' or launch.get('method')!='covariance'
        or launch.get('platform')!='sporc' or launch.get('output')!=str(campaign)
        or spec.get('launch_sha256')!=launch['content_hash']
        or spec.get('parameters')!=dict(control=2327462,candidate=2450769)
        or spec.get('environment')!=launch.get('environment') or spec.get('authorizes_training') is not False
        or any(r.get(k)!=v for k,v in dict(machine='x86_64',gpus=2,gpu='a100',local_batch=256,
            workers=1,threads=2,batchnorm='SyncBatchNorm').items())
        or set(spec.get('inventory',{}).get('splits',{}))!={'train','val'}):
        raise ValueError('Need the prepared frozen two-A100 SPORC covariance readouts campaign')
    inventory=read(campaign/'source_manifest.json');verify_inventory(campaign/'source',inventory)
    if spec.get('source_sha256')!=digest(inventory) or launch.get('source_sha256')!=digest(inventory):
        raise ValueError('Donor source digest differs')
    required={'part_ev_readouts_sporc/context.py','part_ev_readouts_sporc/runtime.py',
        'part_ev_readouts_sporc/restart.py','part_ev_readouts_sporc/benchmark.py',
        'part_ev_covariance/head.py','part_ev_covariance/observations.py','part_ev_covariance/restart.py'}
    if not required<=inventory.keys():raise ValueError('Missing frozen donor continuation source')
    artifacts={name:sha(campaign/name) for name in ('campaign.json','launch.json','source_manifest.json')}
    if (campaign/'benchmark.json').exists():
        benchmark=checked(campaign/'benchmark.json')
        if benchmark.get('campaign_sha256')!=spec['content_hash'] or benchmark.get('source_sha256')!=spec['source_sha256']:
            raise ValueError('Donor benchmark identity changed')
        artifacts['benchmark.json']=sha(campaign/'benchmark.json')
    probe=campaign/'probes/actual_root_resume.pt'
    if probe.exists():
        if probe.is_symlink() or probe.resolve()!=probe.absolute() or not 0<probe.stat().st_size<=POLICY['checkpoint_budget_bytes']:
            raise ValueError('Invalid retained donor probe')
        artifacts['probes/actual_root_resume.pt']=sha(probe)
    return spec,launch,artifacts


def load_plan(output,*,verify_donor=True):
    output=canonical(output);row=checked(output/'plan.json')
    if (row.get('schema')!=SCHEMA or row.get('policy')!=POLICY or row.get('output')!=str(output)
        or row.get('partition') not in POLICY['allowed_partitions']
        or any(row.get(k) is not False for k in ('authorizes_training','authorizes_benchmark_retry','changes_tolerances','changes_comparison_rules'))
        or set(row.get('diagnostic_source',{}))!=set(FILES)):
        raise ValueError('Diagnostic policy, source or authority changed')
    verify_inventory(output/'source',row['diagnostic_source'])
    if verify_donor:
        spec,launch,artifacts=donor(Path(row['campaign']))
        if (artifacts!=row['artifacts'] or spec['content_hash']!=row['campaign_sha256']
            or launch['python']!=row['python']):raise ValueError('Donor artifacts changed since diagnostic submission')
    return row


def write_result(output,name,row):
    """Bounded JSON, never tensor/input dumps or silent truncation."""
    import json
    import os
    import time
    output=canonical(output)
    if '/' in name or '\\' in name or not name.endswith('.json'):raise ValueError('Owned JSON filename required')
    row=dict(row,content_hash=digest(row))
    data=json.dumps(row,indent=2,allow_nan=False).encode('utf8')+b'\n'
    if len(data)>POLICY['json_file_budget_bytes']:raise OSError('Diagnostic JSON budget exceeded; report not truncated')
    lock=output/'.writer.lock';deadline=time.monotonic()+15
    while True:
        try:fd=os.open(str(lock),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);break
        except FileExistsError:
            if time.monotonic()>=deadline:raise TimeoutError('Diagnostic writer lock busy/stale; never force-unlocked')
            time.sleep(.03)
    try:
        files=[p for p in output.rglob('*') if p.is_file()]
        if len(files)>=POLICY['maximum_files'] or sum(p.stat().st_size for p in files)+len(data)>POLICY['output_budget_bytes']:
            raise OSError('Diagnostic output budget exceeded')
        with (output/name).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    finally:os.close(fd);lock.unlink()


def review(output):
    plan=load_plan(output);output=canonical(output);report=checked(output/'report.json')
    if (report.get('schema')!=SCHEMA or report.get('campaign_sha256')!=plan['campaign_sha256']
        or report.get('policy')!=POLICY or report.get('complete') is not True
        or any(report.get(k) is not False for k in ('authorizes_training','authorizes_benchmark_retry','changes_tolerances','changes_comparison_rules'))):
        raise ValueError('Diagnostic report identity changed')
    if [r.get('rank') for r in report.get('ranks',[])]!=[0,1]:raise ValueError('Both actual rank reports required')
    def verify(ref):
        name=ref['file']
        if Path(name).name!=name or not name.endswith('.json') or sha(output/name)!=ref['sha256']:
            raise ValueError('Diagnostic evidence file/hash changed')
        row=checked(output/name)
        if any(row.get(k) is not False for k in ('authorizes_training','authorizes_benchmark_retry','changes_tolerances','changes_comparison_rules')):
            raise ValueError('Diagnostic evidence must never claim admission authority')
        return row
    for rank in report['ranks']:
        row=verify(rank)
        if (row.get('rank')!=rank['rank'] or row.get('world_size')!=2 or row.get('complete') is not True
            or 'A100' not in row.get('runtime',{}).get('gpu',{}).get('name','')
            or row.get('runtime',{}).get('gpu',{}).get('capability')!=[8,0]
            or [p.get('phase') for p in row.get('phases',[])]!=['low','traced']):
            raise ValueError('Incomplete actual two-A100 diagnostic coverage')
        for phase in row['phases']:
            if [t.get('trial') for t in phase.get('trials',[])]!=POLICY['trials']:
                raise ValueError('Incomplete continuation trial inventory')
            for trial in phase['trials']:verify(trial)
        if row.get('retained'):
            for trial in row['retained']['trials']:verify(trial)
            required=row['retained'].get('traced_followup_required')
            if type(required) is not bool or bool(row['retained'].get('traced_followup'))!=required:
                raise ValueError('Conditional retained tracing coverage changed')
            if row['retained'].get('traced_followup'):
                for trial in row['retained']['traced_followup']['trials']:verify(trial)
    return report


def review_core(output):
    """Authenticate finished mandatory phases without blessing optional work."""
    plan=load_plan(output);output=canonical(output);report=checked(output/'core_report.json')
    if (report.get('schema')!=SCHEMA or report.get('campaign_sha256')!=plan['campaign_sha256']
        or report.get('policy')!=POLICY or report.get('complete') is not False or report.get('core_complete') is not True
        or any(report.get(k) is not False for k in ('authorizes_training','authorizes_benchmark_retry','changes_tolerances','changes_comparison_rules'))
        or [r.get('rank') for r in report.get('ranks',[])]!=[0,1]):
        raise ValueError('Incomplete/mismatched core diagnostic report')
    def verify(ref):
        name=ref['file']
        if Path(name).name!=name or not name.endswith('.json') or sha(output/name)!=ref['sha256']:
            raise ValueError('Core evidence file/hash changed')
        row=checked(output/name)
        if any(row.get(k) is not False for k in ('authorizes_training','authorizes_benchmark_retry','changes_tolerances','changes_comparison_rules')):
            raise ValueError('Core evidence must never grant admission')
        return row
    for rank in report['ranks']:
        row=verify(rank)
        if (row.get('rank')!=rank['rank'] or row.get('world_size')!=2 or row.get('complete') is not False
            or row.get('core_complete') is not True or 'A100' not in row.get('runtime',{}).get('gpu',{}).get('name','')
            or row.get('runtime',{}).get('gpu',{}).get('capability')!=[8,0]
            or [p.get('phase') for p in row.get('phases',[])]!=['low','traced']):
            raise ValueError('Incomplete actual two-A100 core diagnostic')
        for phase in row['phases']:
            if [t.get('trial') for t in phase.get('trials',[])]!=POLICY['trials']:
                raise ValueError('Incomplete core continuation trial inventory')
            for trial in phase['trials']:
                leaf=verify(trial)
                if leaf.get('rank')!=rank['rank'] or leaf.get('phase')!=phase['phase'] or leaf.get('trial')!=trial['trial']:
                    raise ValueError('Core trial identity changed')
    return report
