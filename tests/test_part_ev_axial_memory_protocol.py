from copy import deepcopy
from pathlib import Path
import json
import os
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
from part_ev_axial_memory import protocol as P,policy as K,cli

ROOT=Path(__file__).resolve().parents[1]

def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),'-c','user.name=Local test','-c','user.email=local@example.invalid',*args],text=True).strip()

def base_metadata(root,*,full=False):
    root.mkdir(parents=True)
    if full:
        from part_ev_measurement_axial_sporc.context import context
        c=context();native=c.protocol
        names=set(native.SOURCE_FILES)|{p.relative_to(ROOT).as_posix() for package in native.SOURCE_PACKAGES for p in (ROOT/package).rglob('*.py')}
        for name in names:
            target=root/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    else:
        (root/'source').mkdir();(root/'source/old.txt').write_text('synthetic source identity only')
    manifest=P.inventory(root/'source')
    launch=P.sealed(dict(schema='part_ev_measurement_axial_sporc_v1',platform='sporc',output=str(root.resolve()),
        source_sha256=K.digest(manifest),science_sha256='s'*64,python=sys.executable,
        account='fixture',qos='fixture',qos_preflight={'cluster':'sporc'}))
    campaign=P.sealed(dict(schema=launch['schema'],authorizes_training=False,source_sha256=launch['source_sha256'],
        launch_sha256=launch['content_hash'],science_sha256=launch['science_sha256'],environment={}))
    benchmark=P.sealed(dict(schema=launch['schema'],complete=True,job_id='22252922',source_sha256=launch['source_sha256'],
        launch_sha256=launch['content_hash'],science_sha256=campaign['science_sha256'],campaign_sha256=campaign['content_hash']))
    for name,row in [('launch.json',launch),('campaign.json',campaign),('benchmark.json',benchmark),('source_manifest.json',manifest)]:P.write(root/name,row)
    return launch

def overlay_repo(root):
    root.mkdir();git(root,'init')
    for name in P.FILES:
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    git(root,'add','.');git(root,'commit','-m','synthetic isolated diagnostic')

def test_actual_additive_freeze_and_corruption_rejection(tmp_path):
    base=tmp_path/'base';base_metadata(base);repo=tmp_path/'repo';overlay_repo(repo);out=tmp_path/'diagnostic'
    before={p.relative_to(base):P.sha(p) for p in base.rglob('*') if p.is_file()}
    row=P.prepare(base,out,repo);assert row['authorizes_training'] is False
    assert P.load(out)[0]==row
    assert before=={p.relative_to(base):P.sha(p) for p in base.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError):P.prepare(base,out,repo)
    file=out/'source/part_ev_axial_memory/model.py';file.write_bytes(file.read_bytes()+b'\nchanged')
    with pytest.raises(ValueError,match='frozen diagnostic'):P.load(out)

def test_dirty_dependency_and_incomplete_benchmark_fail_before_creation(tmp_path):
    base=tmp_path/'base';base_metadata(base);repo=tmp_path/'repo';overlay_repo(repo);out=tmp_path/'diag'
    p=repo/'part_ev_axial_memory/model.py';p.write_bytes(p.read_bytes()+b'\n# dirty')
    with pytest.raises(ValueError,match='Commit/synchronize'):P.prepare(base,out,repo)
    assert not out.exists()
    p=base/'benchmark.json';b=P.checked(p);b.pop('content_hash');b['complete']=False;p.unlink();P.write(p,P.sealed(b))
    with pytest.raises(ValueError,match='benchmark binding'):P.prepare(base,out,repo)
    assert not out.exists()

def test_full_dependency_closure_in_a_cold_process(tmp_path):
    base=tmp_path/'base';base_metadata(base,full=True);repo=tmp_path/'repo';overlay_repo(repo);out=tmp_path/'diag'
    P.prepare(base,out,repo);before={p.relative_to(out):P.sha(p) for p in out.rglob('*') if p.is_file()}
    code='''
from pathlib import Path
import sys
from part_ev_axial_memory import protocol as P
from part_ev_axial_memory.cli import context
from part_ev_axial_memory.runtime import ExecutionContext
p=Path(sys.argv[1]);P.load(p);c=context(p)
import part_ev_axial_memory.coordinator, part_ev_axial_memory.evidence, part_ev_axial_memory.worker
x=ExecutionContext(c,'half');m=x.model.build_model(trim=False)
assert len(list(m.parameters()))==595 and x.runtime is not c.runtime
assert all(Path(v.__file__).resolve().is_relative_to(p/'source') for n,v in sys.modules.items()
    if n.startswith('part_ev_') and getattr(v,'__file__',None))
print('Cold archive-only model/runtime imports passed')
'''
    env=dict(os.environ,PYTHONPATH=str(out/'source'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    result=subprocess.run([sys.executable,'-B','-c',code,str(out)],cwd=tmp_path,env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert before=={p.relative_to(out):P.sha(p) for p in out.rglob('*') if p.is_file()}

@pytest.fixture
def scheduler(tmp_path,monkeypatch):
    from part_ev_measurement_axial_sporc.context import context
    c=context();S=c.port('submission');out=tmp_path/'diagnostic';out.mkdir();calls=[]
    launch=dict(python=sys.executable,account='fixture',qos='fixture',qos_preflight={'cluster':'sporc'})
    prepared={'environment':{'synthetic':True}}
    req=P.sealed({'synthetic':True});monkeypatch.setattr(P,'load',lambda *a:(req,launch,prepared,{}))
    monkeypatch.setattr(c.protocol,'runtime_environment',lambda:prepared['environment'])
    monkeypatch.setattr(cli,'context',lambda *a:c);monkeypatch.setattr(P,'reserve',lambda *a:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None);monkeypatch.setattr(S,'environment',lambda *a:{})
    def command(args,**kw):calls.append(args);return '901;sporc'
    monkeypatch.setattr(S,'command',command)
    return SimpleNamespace(out=out,c=c,S=S,launch=launch,req=req,calls=calls)

def test_one_diagnostic_job_and_idempotent_repeat(scheduler):
    f=scheduler;row=cli.submit(f.out)
    assert row['job']=='901' and row['authorizes_training'] is False
    assert cli.submit(f.out)['status']=='already_submitted' and len(f.calls)==1
    args=f.calls[0]
    assert '--time=120' in args and '--gres=gpu:a100:2' in args and '--signal=B:TERM@900' in args
    assert not any('dependency' in a for a in args)

def test_environment_preflight_failure_creates_no_submission_intent(scheduler,monkeypatch):
    f=scheduler;monkeypatch.setattr(f.c.protocol,'runtime_environment',lambda:{'changed':True})
    with pytest.raises(ValueError,match='before submission'):cli.submit(f.out)
    assert not f.calls and not (f.out/'submission.json').exists()

@pytest.mark.parametrize('reply',['','garbled','901;foreign'])
def test_unknown_acknowledgement_never_creates_duplicate(scheduler,monkeypatch,reply):
    f=scheduler;calls=[];monkeypatch.setattr(f.S,'command',lambda *a,**kw:calls.append(a) or reply)
    with pytest.raises(ValueError,match='Unknown'):cli.submit(f.out)
    with pytest.raises(ValueError,match='Unknown'):cli.submit(f.out)
    assert len(calls)==1 and P.checked(f.out/'submission.json')['status']=='unknown'

def test_actual_slurm_identity_reconstruction_rejects_changed_command_and_resources(scheduler,monkeypatch):
    f=scheduler;cli.submit(f.out);corrupt=[False];gpus=[2]
    monkeypatch.setattr(f.S,'scheduler_user',lambda:'fixture_owner')
    def account(args,**kw):
        argv=cli.request(f.out,f.launch)
        if corrupt[0]:argv=[x if not x.startswith('--time=') else '--time=30' for x in argv]
        option=lambda key:next(x.split('=',1)[1] for x in argv if x.startswith(key+'='))
        tres=f'cpu=8,node=1,mem=128G,gres/gpu={gpus[0]},gres/gpu:a100={gpus[0]}'
        return ' | '.join(('901','fixture_owner','fixture','tier3','fixture','evaxial_memory_diag','COMPLETED','0:0',
            tres,tres,shlex.join(argv),option('--output'),option('--error')))
    monkeypatch.setattr(f.S,'command',account)
    assert cli.authenticate_job(f.out)['job']=='901'
    corrupt[0]=True
    with pytest.raises(ValueError,match='command'):cli.authenticate_job(f.out)
    corrupt[0]=False;gpus[0]=4
    with pytest.raises(ValueError,match='resource allocation'):cli.authenticate_job(f.out)

def test_wrappers_have_lf_and_valid_bash_syntax():
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else shutil.which('bash')
    for name in ('run','submit'):
        p=ROOT/'sbatch'/(name+'_part_ev_axial_memory.sh');assert b'\r' not in p.read_bytes()
        result=subprocess.run([bash,'-n',str(p)],capture_output=True,text=True)
        assert result.returncode==0,result.stderr

def test_pending_unknown_ack_can_be_reconciled_without_claiming_allocation(scheduler,monkeypatch):
    f=scheduler;monkeypatch.setattr(f.S,'command',lambda *a,**kw:'ambiguous')
    with pytest.raises(ValueError):cli.submit(f.out)
    monkeypatch.setattr(f.S,'scheduler_user',lambda:'fixture_owner')
    args=cli.request(f.out,f.launch);option=lambda key:next(x.split('=',1)[1] for x in args if x.startswith(key+'='))
    line='|'.join(('901','fixture_owner','fixture','tier3','fixture','evaxial_memory_diag','PENDING','0:0','',
        'cpu=8,node=1,mem=128G,gres/gpu=2,gres/gpu:a100=2',shlex.join(args),option('--output'),option('--error')))
    monkeypatch.setattr(f.S,'command',lambda *a,**kw:line)
    assert cli.authenticate_job(f.out,required_state=None,job='901',allow_unknown=True)['state']=='PENDING'
    with pytest.raises(ValueError,match='Unknown submission'):cli.authenticate_job(f.out,required_state='RUNNING',job='901')
