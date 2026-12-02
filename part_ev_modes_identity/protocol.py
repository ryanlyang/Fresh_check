"""Standard-library-only provenance for the frozen modes feature diagnostic."""
from pathlib import Path
from part_ev_depth_identity.protocol import (
    canonical, checked, digest, read, sha, verify_inventory, write_new,
)

SCHEMA='modes_native_feature_identity_diagnostic_v1'
POLICY=dict(partition='debug',walltime_seconds=3600,shutdown_margin_seconds=300,
    gpus=2,gpu_type='a100',cpus=8,host_memory_gib=128,threads=2,
    global_fixture_batch=8,particles=11,precisions=['fp32','amp'],
    instrumentation=['low','stage_and_batchnorm_trace'],
    trials=['native_a','modes_a','native_b','modes_b','fresh_native_a','fresh_native_b'],
    probe_loss='common_native_z_float_square_mean_not_classifier_ce',
    optimizer_steps=0,root_data_opened=False,output_budget_bytes=256*2**20,
    authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False)
ARTIFACTS=('campaign.json','launch.json','source_manifest.json')
FILES=('part_ev_modes_identity/__init__.py','part_ev_modes_identity/protocol.py',
    'part_ev_modes_identity/engine.py','scripts/diagnose_part_ev_modes_identity.py',
    'scripts/submit_part_ev_modes_identity.py','sbatch/run_part_ev_modes_identity.sh',
    'sbatch/submit_part_ev_modes_identity.sh',
    # Reuse unchanged, source-frozen hashing and bounded error-summary helpers.
    'part_ev_depth_identity/__init__.py','part_ev_depth_identity/protocol.py',
    'part_ev_depth_identity/engine.py')


def donor(campaign):
    campaign=canonical(campaign)
    spec=checked(campaign/'campaign.json');launch=checked(campaign/'launch.json')
    resources=launch.get('resources',{})
    if (spec.get('schema')!='part_ev_modes_v1' or launch.get('schema')!=spec['schema']
            or launch.get('platform')!='sporc' or launch.get('output')!=str(campaign)
            or spec.get('launch_sha256')!=launch['content_hash']
            or resources.get('gpus')!=2 or resources.get('gpu')!='a100'
            or resources.get('local_batch')!=256 or resources.get('batchnorm')!='SyncBatchNorm'
            or resources.get('machine')!='x86_64' or resources.get('threads')!=2
            or spec.get('parameters')!=dict(control=2327462,modes=2331303)
            or spec.get('environment')!=launch.get('environment')
            or spec.get('authorizes_training') is not False):
        raise ValueError('Need the prepared frozen SPORC two-A100 multiple-modes campaign')
    inventory=read(campaign/'source_manifest.json');verify_inventory(campaign/'source',inventory)
    if spec.get('source_sha256')!=digest(inventory) or launch.get('source_sha256')!=digest(inventory):
        raise ValueError('Donor source digest differs')
    required={'part_ev_modes/verification.py','part_ev_modes/model.py','part_ev_modes/head.py',
        'part_ev_modes/runtime.py','part_ev_modes/config.py','part_ev_modes/protocol.py'}
    if not required<=inventory.keys():raise ValueError('Missing frozen donor model/runtime source')
    return spec,launch,{name:sha(campaign/name) for name in ARTIFACTS}


def load_plan(output,*,verify_donor=True):
    output=canonical(output);row=checked(output/'plan.json')
    if (row.get('schema')!=SCHEMA or row.get('policy')!=POLICY or row.get('output')!=str(output)
            or row.get('authorizes_training') is not False or set(row.get('diagnostic_source',{}))!=set(FILES)):
        raise ValueError('Diagnostic policy or identity changed')
    verify_inventory(output/'source',row['diagnostic_source'])
    if verify_donor:
        spec,launch,files=donor(Path(row['campaign']))
        if (files!=row['artifacts'] or spec['content_hash']!=row['campaign_sha256'] or launch['python']!=row['python']):
            raise ValueError('Donor artifacts changed since submission')
    return row
