"""CPU-light controller contracts; never rewrite the passed benchmark."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

SCHEMA='part_ev_decay_candidate_v1'
ARM='decay'
TASK=dict(architecture=ARM,run_id='DECAY_HYPOTHESES_STATE_EV_LAYERWISE',seed=101,recipe='ranger_full_v1')
PARAMETERS=2788358
RESOURCES=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
SOURCE_PACKAGES=('part_ev_decay_hypotheses','part_ev_fullscale','part_ev_screen',
    'part_ev_message_study','part_ev_state_speed','part_ev_state_compare',
    'part_layerwise_screen','part_ev_state_fullscale','part_ev_gpu_scaling','part_ev_workspace',
    'part_screen_common')
EXTRA_SOURCES=('scripts/run_part_ev_screen.py',
    'particle_transformer/data/JetClass/JetClass_full.yaml')
RESERVE=4*2**30


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()
def hashed(row):
    if 'content_hash' in row:raise ValueError('Already hashed')
    return dict(row,content_hash=digest(row))
def checked(path):
    row=read(path)
    if not isinstance(row,dict) or row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):
        raise ValueError('Controller artifact checksum changed: '+str(path))
    return row
def write(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(descriptor,'w',encoding='utf-8') as stream:
            json.dump(row,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def inventory(source):
    source=Path(source);files={}
    for path in source.rglob('*'):
        if path.is_symlink():raise ValueError('Frozen source symlinks forbidden')
        if path.is_file():files[path.relative_to(source).as_posix()]=sha(path)
    if not files:raise ValueError('Empty source inventory')
    return files


def verify_snapshot(output):
    output=Path(output);saved=read(output/'source_manifest.json')
    if inventory(output/'source')!=saved:raise ValueError('Controller frozen source changed')
    return digest(saved)


def canonical(path):
    path=Path(path)
    if not path.is_absolute() or path!=path.resolve():raise ValueError('Canonical absolute path required: '+str(path))
    return path


def locations(repo,benchmark,output):
    repo,benchmark,output=map(canonical,(repo,benchmark,output))
    if benchmark.parent!=repo/'checkpoints/part_ev_decay_hypotheses':raise ValueError('Use an original Tigris decay benchmark')
    if output.parent!=repo/'checkpoints/part_ev_decay_candidate':raise ValueError('Use a separate decay-only output')
    if benchmark==output:raise ValueError('Passed benchmark must remain read-only')


def interpreter_matches(python):
    # Conda commonly exposes bin/python as a symlink to bin/python3.10.
    # Keep the donor's recorded spelling; require the same resolved executable,
    # as the unchanged donor verify_host and frozen worker checks already do.
    return (isinstance(python,str) and bool(python)
        and Path(python).resolve()==Path(RESOURCES['python']).resolve())


def load_launch(output):
    output=canonical(output).resolve(strict=True);row=checked(output/'launch.json')
    locations(row['repo'],row['benchmark'],output)
    if (row.get('schema')!=SCHEMA or row.get('output')!=str(output) or row.get('resources')!=RESOURCES
            or row.get('platform')!='tigris' or not interpreter_matches(row.get('python'))
            or row.get('task')!=TASK or row.get('production_arms')!=[ARM]
            or row.get('authorizes_control_training') is not False or row.get('reviewed') is not True
            or not re.fullmatch(r'[1-9][0-9]*',row.get('summary_job',''))
            or row.get('pending',{}).get('summary_job')!=row.get('summary_job')
            or row.get('source_sha256')!=verify_snapshot(output)):
        raise ValueError('Decay-only authority, location or controller source changed')
    return row


def budget():
    # Latest/temporary states, worst-case selected weights, 5M prediction output,
    # frozen controller, logs and margin. No second training and no training cache.
    return 51*(8*PARAMETERS+2**20)+3*(24*PARAMETERS+16*2**20)+5_000_000*48+64*2**20+2**30


def storage(output):
    output=Path(output);used=0
    for path in output.rglob('*'):
        try:
            if path.is_file() and not path.is_symlink():used+=path.stat().st_size
        except FileNotFoundError:
            # Atomic checkpoint replacements may disappear while enumerating.
            # Not crediting a vanished file is conservative for headroom.
            continue
    parent=output
    while not parent.exists():parent=parent.parent
    needed=RESERVE+max(0,budget()-used)
    if shutil.disk_usage(parent).free<needed:raise OSError(f'Need {needed/2**30:.2f} GiB owned headroom including reserve; nothing deleted')
    return needed
