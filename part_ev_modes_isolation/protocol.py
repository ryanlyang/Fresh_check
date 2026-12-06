"""CPU-light frozen-controller and read-only failed-donor authentication."""
from pathlib import Path
from part_ev_depth_identity.protocol import canonical,checked,digest,read,sha,verify_inventory,write_new
from part_ev_modes_identity.protocol import donor as identity_donor

SCHEMA='modes_head_checkpoint_isolation_v1'
POLICY=dict(partition='debug',walltime_seconds=3600,shutdown_margin_seconds=300,
    gpus=2,gpu_type='a100',cpus=8,host_memory_gib=128,threads=2,
    fixtures=[dict(global_batch=4,particles=3),dict(global_batch=4,particles=65)],
    precisions=['fp32','amp'],variants=dict(A=['production',True],B=['production',False],
        C=['oracle',True],D=['oracle',False]),
    warmups_per_variant=1,measured_repeats=2,head_precisions=['incoming','fp32','fp64'],
    loss='unscaled_ten_class_cross_entropy_matching_failed_active_probe',
    instrumentation=['classifier_input_only','forward_stage_trace_primary_fixture'],
    replay_gradient='A_first_measured_dCE_dz_same_values_dtype_and_shape_for_all_paths',
    optimizer_steps=0,root_data_opened=False,output_budget_bytes=256*2**20,
    authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False)
FILES=('part_ev_modes_isolation/__init__.py','part_ev_modes_isolation/protocol.py',
    'part_ev_modes_isolation/engine.py','scripts/diagnose_part_ev_modes_isolation.py',
    'scripts/submit_part_ev_modes_isolation.py','sbatch/run_part_ev_modes_isolation.sh',
    'sbatch/submit_part_ev_modes_isolation.sh','part_ev_depth_identity/__init__.py',
    'part_ev_depth_identity/protocol.py','part_ev_modes_identity/__init__.py',
    'part_ev_modes_identity/protocol.py')


def donor(campaign):
    campaign=canonical(campaign);spec,launch,artifacts=identity_donor(campaign)
    inventory=read(campaign/'source_manifest.json')
    required={'part_ev_modes/active_probe.py','part_ev_modes/oracles.py',
        'part_ev_modes/restart.py','part_ev_screen/precision.py','part_ev_state_compare/model.py',
        'part_ev_fullscale/checkpoint.py','part_ev_state_speed/model.py','part_ev_message_study/model.py'}
    if not required<=inventory.keys():raise ValueError('Need the failed restored-active-probe modes snapshot')
    if spec.get('active_probe_policy',{}).get('version')!='sporc_modes_active_restored_repeat_v1':
        raise ValueError('Unrecognized modes active-probe contract')
    failure=checked(campaign/'benchmark_failure.json')
    if failure.get('complete') is not False or (campaign/'benchmark.json').exists():
        raise ValueError('Use the failed modes benchmark, not an admitted or incomplete campaign')
    artifacts['benchmark_failure.json']=sha(campaign/'benchmark_failure.json')
    for rank in (0,1):
        name=f'active_probes/modes/amp/probe_rank_{rank}.json';row=read(campaign/name)
        if (row.get('rank')!=rank or row.get('world_size')!=2 or row.get('amp') is not True
                or row.get('arm')!='modes' or row.get('passed') is not False):
            raise ValueError('Missing failed AMP evidence on both donor ranks')
        artifacts[name]=sha(campaign/name)
    return spec,launch,artifacts


def load_plan(output,*,verify_donor=True):
    output=canonical(output);row=checked(output/'plan.json')
    if (row.get('schema')!=SCHEMA or row.get('policy')!=POLICY or row.get('output')!=str(output)
            or any(row.get(k) is not False for k in ('authorizes_training','authorizes_benchmark_retry','changes_tolerances'))
            or set(row.get('diagnostic_source',{}))!=set(FILES)):
        raise ValueError('Isolation diagnostic policy/location changed')
    if output.parent!=Path(row['repo'])/'checkpoints/part_ev_modes_isolation':
        raise ValueError('Unexpected diagnostic registry')
    campaign=canonical(row['campaign'])
    if output==campaign or output.is_relative_to(campaign) or campaign.is_relative_to(output):
        raise ValueError('Diagnostic and donor must be disjoint')
    verify_inventory(output/'source',row['diagnostic_source'])
    if verify_donor:
        spec,launch,artifacts=donor(campaign)
        if (artifacts!=row['artifacts'] or spec['content_hash']!=row['campaign_sha256']
                or launch['python']!=row['python']):raise ValueError('Donor evidence changed after isolation submission')
    return row
