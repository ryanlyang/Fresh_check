"""Stdlib-only, non-admitting records for the failed benchmark's exact prefix."""
from contextlib import contextmanager,ExitStack
from functools import wraps
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

SCHEMA='relational_compiled_sporc_prefix_diagnostic_v1'
FILES=('part_ev_relational_prefix_policy.py','diagnose_part_ev_relational_prefix.py',
       'submit_part_ev_relational_prefix.py')
CHECKS=('math','identity_fp32','identity_amp','active_fp32','active_amp','execution','failures')
DECLARATION=dict(schema=SCHEMA,authorizes_training=False,production_submission=False,
    world_size=2,partition='tier3',gpu='a100',cpus=8,memory_gib=128,walltime_minutes=30,
    threads_per_rank=2,stack_interval_seconds=60,diagnostic_bytes=256*2**20,reserve_bytes=4*2**30,
    scope='startup_and_exact_archived_independent_checks_only',checks=list(CHECKS),
    inputs='original_synthetic_fixtures_no_dataset_event_payloads',
    computation='unchanged_arguments_results_RNG_precision_tolerances_and_per_rank_collectives',
    admission='no_benchmark_json_no_production_chain_no_training_admission',
    evidence='rank_local_progress_stacks_and_prefix_proofs_not_a_full_benchmark')


def require(value,message):
    if not value:raise ValueError(message)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def strict_json(text):
    def pairs(items):
        row={}
        for k,v in items:
            require(k not in row,'Duplicate JSON key');row[k]=v
        return row
    return json.loads(text,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def checked(path):
    row=strict_json(Path(path).read_text(encoding='utf-8'))
    require(isinstance(row,dict) and row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Changed hashed authority')
    return row


def write(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    blob=json.dumps(row,sort_keys=True,allow_nan=False,indent=2).encode()+b'\n'
    require(len(blob)<=32*2**20,'Diagnostic JSON exceeds bounded size')
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(blob);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def hashed(row):return dict(row,content_hash=digest(row))


def space(root):
    total=0
    for path in Path(root).rglob('*'):
        require(not path.is_symlink(),'Diagnostic output symlink forbidden')
        if path.is_file():total+=path.stat().st_size
    require(total<=DECLARATION['diagnostic_bytes'],'Diagnostic storage bound exceeded; preserve existing files')
    return total


def canonical(path,*,exists=True):
    path=Path(path)
    require(not any(p.is_symlink() for p in (path,*path.parents)),'Diagnostic/campaign symlink forbidden')
    return path.resolve(strict=exists)


def authenticate(campaign):
    campaign=canonical(campaign);source=campaign/'source'
    manifest_path=campaign/'source_manifest.json'
    expected=strict_json(manifest_path.read_text(encoding='utf-8'));actual={}
    for path in source.rglob('*'):
        require(not path.is_symlink(),'Archived source symlink forbidden')
        if path.is_file():actual[path.relative_to(source).as_posix()]=sha(path)
    require(actual and actual==expected,'Archived source inventory changed')
    launch=checked(campaign/'launch.json');spec=checked(campaign/'campaign.json')
    schema='part_ev_relational_compiled_sporc_v1'
    require(launch['schema']==spec['schema']==schema,'Prepared compiled two-A100 campaign required')
    require(launch['platform']=='sporc' and launch['output']==str(campaign)
        and launch['resources']['machine']=='x86_64' and launch['resources']['gpus']==2
        and launch['resources']['gpu']=='a100','Original same-node two-A100 authority required')
    require(launch['source_sha256']==spec['source_sha256']==digest(expected)
        and spec['launch_sha256']==launch['content_hash']
        and launch['science_sha256']==spec['science_sha256']
        and launch['environment']==spec['environment'],'Archived preparation identities differ')
    require(sha(campaign/'input_quality.json')==spec['input_quality_sha256'],'Input-quality metadata changed')
    # A completed benchmark is deliberately not required: this diagnoses its
    # missing output. Neither summary flags nor previous partial scores admit it.
    return dict(campaign=str(campaign),source=str(source),launch=launch,
        authority=dict(campaign=str(campaign),source_sha256=digest(expected),
            launch_sha256=launch['content_hash'],campaign_sha256=spec['content_hash'],
            manifest_sha256=sha(manifest_path),input_quality_sha256=spec['input_quality_sha256']))


def validate_bundle(output,identity):
    output=canonical(output);row=checked(output/'request.json')
    require(row['schema']==SCHEMA and row['declaration']==DECLARATION
        and row['authority']==identity['authority'] and row['output']==str(output)
        and row['authorizes_training'] is False and row['production_submission'] is False,'Diagnostic request changed')
    for name in (*FILES,'worker.sh'):
        path=output/name
        require(not path.is_symlink() and sha(path)==row['sources_sha256'][name],'Diagnostic source changed: '+name)
    require(set(row['sources_sha256'])==set(FILES)|{'worker.sh'},'Diagnostic source closure changed')
    return row


class Trace:
    """No collective, CUDA query, tensor access or random draw in progress I/O."""
    def __init__(self,output,rank,job,authority,*,watchdog=True):
        require(type(rank) is int and rank in (0,1) and re.fullmatch(r'[1-9][0-9]*|local',job),'Invalid trace identity')
        self.root=Path(output);self.rank=rank;self.job=job;self.authority=authority
        self.watchdog=watchdog;self.start=time.monotonic();self.events=[];self.active=[];self.stack=None
        self.path=self.root/f'rank_{rank}_progress.json'

    def record(self,event,stage,**extra):
        require(len(self.events)<512,'Bounded diagnostic stage inventory exhausted')
        space(self.root)
        row=dict(event=event,stage=stage,rank=self.rank,job_id=self.job,
            elapsed_seconds=time.monotonic()-self.start,wall_time_unix=time.time(),**extra)
        self.events.append(row)
        write(self.path,hashed(dict(schema=SCHEMA,authorizes_training=False,production_submission=False,
            authority=self.authority,job_id=self.job,rank=self.rank,active=list(self.active),events=self.events)))
        print(json.dumps(row,sort_keys=True,allow_nan=False),flush=True)

    def __enter__(self):
        self.root.mkdir(parents=True,exist_ok=True)
        require(not self.path.exists(),'Existing rank progress must be preserved; choose a fresh diagnostic output')
        if self.watchdog:
            self.stack=(self.root/f'rank_{self.rank}_stacks.log').open('x',encoding='utf-8')
            faulthandler.dump_traceback_later(DECLARATION['stack_interval_seconds'],repeat=True,file=self.stack,exit=False)
        self.record('begin','worker');return self

    @contextmanager
    def stage(self,name):
        self.active.append(name);start=time.monotonic();self.record('begin',name)
        try:yield
        except BaseException as error:
            self.record('failed',name,error=type(error).__name__+': '+str(error)[:4096],duration_seconds=time.monotonic()-start)
            raise
        else:self.record('end',name,duration_seconds=time.monotonic()-start)
        finally:self.active.pop()

    def __exit__(self,kind,value,tb):
        try:
            self.record('failed' if kind else 'end','worker',error=None if value is None else type(value).__name__+': '+str(value)[:4096])
        finally:
            if self.stack is not None:faulthandler.cancel_dump_traceback_later();self.stack.close()


def independent(trace,verification,R,device,rank,world,**kwargs):
    """Call the exact archived entry point, observing its seven all_call scopes."""
    original=R.all_call;position=0
    def observed(action,actual_world):
        nonlocal position
        require(position<len(CHECKS) and actual_world==world,'Independent call inventory/world changed')
        name=CHECKS[position];position+=1
        with trace.stage('independent.'+name):return original(action,actual_world)
    # Math cases preserve every original argument/result and give useful
    # progress inside the first, potentially long, independent check.
    import importlib
    from unittest.mock import patch
    module=importlib.import_module(verification.V.math_checks.__module__)
    with ExitStack() as stack:
        def observer(name,fn):
            @wraps(fn)
            def wrapped(*args,**kw):
                suffix='.'+str(args[0]) if name in ('algebra_case','finite_case') and args else ''
                if name=='finite_case':suffix+='.'+str(kw.get('dtype','default'))
                with trace.stage('math.'+name+suffix):return fn(*args,**kw)
            return wrapped
        for name in ('algebra_case','finite_case','surrogate_checks','tiny_global','longer_local',
                     'mechanism_checks','derivative_checks','view_checks','cancellation_checks'):
            stack.enter_context(patch.object(module,name,observer(name,getattr(module,name))))
        stack.enter_context(patch.object(R,'all_call',observed))
        result=verification.independent(device,rank,world,R,**kwargs)
    require(position==len(CHECKS),'Incomplete independent diagnostic prefix')
    require(list(result['checks'])==list(CHECKS),'Archived independent check order changed')
    return result
