"""Standard-library provenance for one diagnostic, never benchmark admission."""
import hashlib
import json
from pathlib import Path

SCHEMA='depth_initial_identity_diagnostic_v1'
POLICY=dict(partition='debug',walltime_seconds=3600,shutdown_margin_seconds=300,
    gpus=2,gpu_type='a100',cpus=8,host_memory_gib=128,threads=2,
    global_fixture_batch=8,particles=11,precisions=['fp32','amp'],
    instrumentation=['low','batchnorm_trace'],
    trials=['native_a','routing_a','native_b','routing_b','fresh_native_a','fresh_native_b'],
    optimizer_steps=0,root_data_opened=False,output_budget_bytes=2**30,
    authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False)
ARTIFACTS=('campaign.json','launch.json','source_manifest.json')
FILES=('part_ev_depth_identity/__init__.py','part_ev_depth_identity/protocol.py',
    'part_ev_depth_identity/engine.py','scripts/diagnose_part_ev_depth_identity.py',
    'scripts/submit_part_ev_depth_identity.py','sbatch/run_part_ev_depth_identity.sh',
    'sbatch/submit_part_ev_depth_identity.sh')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def sha(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(8*2**20),b''):checksum.update(part)
    return checksum.hexdigest()

def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')

def checked(path):
    row=read(path)
    if row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):
        raise ValueError('Artifact content hash changed: '+str(path))
    return row

def canonical(path):
    path=Path(path)
    if not path.is_absolute() or path.absolute()!=path.resolve():raise ValueError('Canonical absolute path required')
    return path

def verify_inventory(source,expected):
    actual={}
    for path in Path(source).rglob('*'):
        if path.is_symlink():raise ValueError('Source symlinks forbidden')
        if path.is_file():actual[path.relative_to(source).as_posix()]=sha(path)
    if not actual or actual!=expected:raise ValueError('Frozen source inventory/content changed')

def donor(campaign):
    campaign=canonical(campaign)
    spec=checked(campaign/'campaign.json');launch=checked(campaign/'launch.json')
    resources=launch.get('resources',{})
    if (spec.get('schema')!='part_ev_depth_routing_v1' or launch.get('schema')!=spec['schema']
            or launch.get('platform')!='sporc' or launch.get('output')!=str(campaign)
            or spec.get('launch_sha256')!=launch['content_hash']
            or resources.get('gpus')!=2 or resources.get('gpu')!='a100'
            or resources.get('local_batch')!=256 or resources.get('batchnorm')!='SyncBatchNorm'
            or resources.get('machine')!='x86_64' or resources.get('threads')!=2
            or spec.get('parameters')!=dict(control=2327462,routing=2501270)
            or spec.get('environment')!=launch.get('environment')
            or spec.get('authorizes_training') is not False):
        raise ValueError('Need the prepared frozen SPORC two-A100 depth-routing campaign')
    inventory=read(campaign/'source_manifest.json');verify_inventory(campaign/'source',inventory)
    if spec.get('source_sha256')!=digest(inventory) or launch.get('source_sha256')!=digest(inventory):
        raise ValueError('Donor source digest differs')
    required={'part_ev_depth_routing/verification.py','part_ev_depth_routing/model.py',
        'part_ev_depth_routing/runtime.py','part_ev_depth_routing/config.py'}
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
