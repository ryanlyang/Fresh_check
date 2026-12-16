"""Stdlib-only, non-admitting declaration and archived-source authentication."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

SCHEMA='relational_gh200_fixed_scaling_diagnostic_v1'
CASES=('ordinary','mixed_multiplicity','seam_tails','slack_extreme','near_symmetric')
DECLARATION=dict(schema=SCHEMA,model_seed=101,global_batch=512,particles=128,
    cases=list(CASES),warmup=10,windows=[10,10,10],profile_cases=['ordinary','mixed_multiplicity'],
    activation='frozen_verification.activate_on_CPU_seed101_before_device_transfer',
    normalization={'1':'native_BatchNorm','2':'SyncBatchNorm'},
    layout={'1':'one_node_one_GH200','2':'two_nodes_one_GH200_each_local_rank_zero'},
    local_batch={'1':512,'2':256},trimming=False,checkpointed=True,
    profile_output='all_key_averages_CPU_and_device_totals_no_shapes_stacks_or_tensor_payloads',
    per_rank_json_limit_bytes=32*2**20,diagnostic_budget_bytes=512*2**20,
    objective='original_unweighted_CE',optimizer='original_complete_Ranger',
    learning_rate='original_attempt_clock_no_scaling',precision='frozen_native_FP16_relation_FP64',
    real_data_opened=False,checkpoint_payloads_opened=False,independent_test_opened=False,
    authorizes_training=False,production_submission=False,
    note='Disposable active-model synthetic compute/scaling probe; not real-stream timing or production admission')


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):value.update(block)
    return value.hexdigest()


def checked(path):
    require(not path.is_symlink(),'Diagnostic metadata symlink forbidden')
    value=json.loads(path.read_text(encoding='utf-8'))
    require(value.get('content_hash')==digest({k:v for k,v in value.items() if k!='content_hash'}),'Changed archived metadata: '+str(path))
    return value


def authenticate(campaign):
    campaign=Path(campaign)
    require(not any(p.is_symlink() for p in (campaign,*campaign.parents)),'Canonical archived campaign required')
    campaign=campaign.resolve(strict=True);source=campaign/'source'
    require(source.is_dir() and not source.is_symlink(),'Archived source required')
    path=campaign/'source_manifest.json';require(not path.is_symlink(),'Manifest symlink forbidden')
    manifest=json.loads(path.read_text(encoding='utf-8'));actual={}
    for item in source.rglob('*'):
        require(not item.is_symlink(),'Archived source symlink forbidden')
        if item.is_file():actual[item.relative_to(source).as_posix()]=sha(item)
    require(actual and actual==manifest,'Archived source changed')
    launch=checked(campaign/'launch.json');spec=checked(campaign/'campaign.json');bench=checked(campaign/'benchmark.json')
    require(launch['schema']==spec['schema']==bench['schema']=='part_ev_relational_template_v1','Original Tigris relational family required')
    require(launch['platform']=='tigris' and launch['resources']['machine']=='aarch64'
        and launch['resources']['gpus']==1 and launch['resources']['gpu']=='gh200','Original single-GH200 source required')
    require(launch['source_sha256']==spec['source_sha256']==bench['source_sha256']==digest(manifest)
        and spec['launch_sha256']==bench['launch_sha256']==launch['content_hash']
        and bench['campaign_sha256']==spec['content_hash']
        and launch['science_sha256']==spec['science_sha256']==bench['science_sha256']
        and bench['environment_sha256']==digest(spec['environment']) and launch['environment']==spec['environment'],
        'Archived source/science/environment identity mismatch')
    require(bench['complete'] is True and bench['runtime']['platform']=='tigris'
        and 'GH200' in bench['runtime']['gpu']['name'],'Complete original GH200 benchmark required, without admitting it')
    files={name:sha(campaign/name) for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json')}
    return dict(campaign=campaign,source=source,launch=launch,spec=spec,benchmark=bench,
        evidence_sha256=digest(files),evidence_files_sha256=files,manifest_sha256=sha(path))


def write_new(path,value):
    path=Path(path);require(not any(p.is_symlink() for p in (path,*path.parents)),'Diagnostic output symlink forbidden')
    if path.exists():raise FileExistsError('Never overwrite diagnostic evidence: '+str(path))
    encoded=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode('utf-8')
    require(len(encoded)<=DECLARATION['per_rank_json_limit_bytes'],'Diagnostic JSON exceeds declared bound')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        os.link(temporary,path)
        if os.name!='nt':
            directory=os.open(str(path.parent),os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(directory)
            finally:os.close(directory)
    finally:Path(temporary).unlink(missing_ok=True)
