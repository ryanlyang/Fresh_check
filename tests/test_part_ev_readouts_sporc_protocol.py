from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from part_ev_readouts_sporc.context import Context
from part_ev_readouts_sporc.config import ALLOCATION,REGISTRY
from part_ev_readouts_sporc import artifacts as A
from part_ev_readouts_sporc.retention import CheckpointStore

ROOT=Path(__file__).resolve().parents[1]


def replace_closure(monkeypatch,fn,name,value):
    cell=fn.__closure__[fn.__code__.co_freevars.index(name)];monkeypatch.setattr(cell,'cell_contents',value)


def launch_fixture(tmp_path,method='origin'):
    ctx=Context(method);cfg=ctx.config;output=tmp_path/'checkpoints/part_ev_readouts_sporc'/method
    (output/'source').mkdir(parents=True);(output/'source/fixture.py').write_text('# synthetic authority test only\n')
    manifest=A.inventory(output/'source');A.write(output/'source_manifest.json',manifest)
    row=A.hashed(dict(schema=cfg.SCHEMA,method=method,science_sha256=cfg.science_hash(),output=str(output.resolve()),repo=str(tmp_path.resolve()),
        platform='sporc',resources=cfg.RESOURCES,policy=cfg.POLICY,tasks=[cfg.TASK],allocation=cfg.ALLOCATION,source_sha256=A.digest(manifest),
        storage_policy='owned_remaining_no_foreign_reservations_v1',auto_production=True,max_evaluate_hours=24,
        python=cfg.RESOURCES['python'],environment={},data=str(tmp_path/'data'),account='reu-aisocial'))
    A.write(output/'launch.json',row);return ctx,output,row


@pytest.mark.parametrize('method',REGISTRY)
def test_location_source_allocation_authority_and_no_test_split(tmp_path,method):
    ctx,output,row=launch_fixture(tmp_path,method);P=ctx.protocol
    assert P.load_launch(output)==row
    assert len(P.data_records({'splits':{s:{'files':[]} for s in ('train','val')}}))==0
    with pytest.raises(ValueError):P.data_records({'splits':{s:{'files':[]} for s in ('train','val','test')}})
    bad=deepcopy(row);bad.pop('content_hash');bad['allocation']=dict(ALLOCATION,train_hours=190)
    A.write(output/'launch.json',A.hashed(bad))
    with pytest.raises(ValueError,match='changed'):P.load_launch(output)
    A.write(output/'launch.json',row);(output/'source/fixture.py').write_text('# changed\n')
    with pytest.raises(ValueError,match='Frozen source'):P.load_launch(output)


def test_live_tigris_and_foreign_outputs_never_enter_owned_source():
    from part_ev_readouts_sporc.protocol import source_allowed
    assert not source_allowed('scripts/run_part_ev_reference_frames.py')
    assert not source_allowed('sbatch/submit_part_ev_covariance.sh')
    assert not source_allowed('checkpoints/part_ev_reference_frames/old/campaign.json')


@pytest.mark.parametrize('method',REGISTRY)
def test_prepare_keeps_native_seed_capacity_and_sealed_inventory(monkeypatch,tmp_path,method):
    import part_ev_fullscale.data as data
    ctx,output,launch=launch_fixture(tmp_path,method);P=ctx.protocol
    launch=dict(launch,environment={'torch_cuda':'fixture-metadata-not-GPU-evidence'})
    replace_closure(monkeypatch,P.prepare,'load_launch',lambda *a,**kw:launch)
    replace_closure(monkeypatch,P.prepare,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(A,'runtime_environment',lambda:launch['environment'])
    if method=='grammar':
        from part_ev_shower_grammar.backend import OracleBackend
        backend=OracleBackend();backend.identity=dict(content_hash='1'*64,diagnostic_only=True)
        monkeypatch.setattr(ctx.source('backend'),'prepare',lambda *a:(backend,{}))
    calls=[]
    def inspect(root,**kw):calls.append(kw);return {'splits':{s:{'files':[]} for s in ('train','val')}}
    monkeypatch.setattr(data,'inspect_dataset',inspect)
    import part_ev_readouts_sporc.preparation as prepared
    monkeypatch.setattr(prepared,'prepare',lambda *a,**kw:dict(prepared_evidence_sha256='a'*64))
    row=P.prepare(output)
    assert calls==[dict(include_test=False,check_entries=True)]
    assert row['parameters']==ctx.config.COUNTS and row['recipes']['ranger_full_v1']['total_steps']==1000000
    assert row['allocation']['train_hours']==ctx.config.ALLOCATION['train_hours'] and row['authorizes_training'] is False
    assert len(row['model_inventories']['candidate'])>len(row['model_inventories']['control'])
    assert set(row['initial_parameter_sha256'])=={'control','candidate'}


@pytest.mark.parametrize('method',REGISTRY)
def test_snapshot_dependency_closure_imports_without_live_checkout(tmp_path,method):
    ctx=Context(method);P=ctx.protocol;source=tmp_path/'source'
    names=list(P.SOURCE_FILES)
    for package in P.SOURCE_PACKAGES:
        names.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/package).rglob('*') if p.is_file() and P.source_allowed(p.relative_to(ROOT).as_posix()))
    for name in sorted(set(names)):
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    code="""
from pathlib import Path
import sys,torch
from part_ev_readouts_sporc.context import Context
torch.set_num_threads(1)
ctx=Context(sys.argv[1])
if ctx.config.method=='grammar':
    from part_ev_shower_grammar.backend import OracleBackend
    ctx.backend=OracleBackend()
r=ctx.runtime
base,model,opt,scaler=r.fresh('candidate',torch.device('cpu'),1,trim=False)
xs,y=r.tensors(r.fixed_batch(4,3),torch.device('cpu'))
r.step(base,model,opt,scaler,xs,y,0,1,audit=True)
ctx.model.close(base)
for name,module in list(sys.modules.items()):
    if name.split('.')[0] in ctx.protocol.SOURCE_PACKAGES and getattr(module,'__file__',None):
        assert Path(module.__file__).resolve().is_relative_to(Path.cwd()/'source'),name
print('FROZEN_CPU_IMPORT_AND_BACKWARD_OK')
"""
    result=subprocess.run([sys.executable,'-B','-c',code,method],env=env,cwd=tmp_path,text=True,capture_output=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'FROZEN_CPU_IMPORT_AND_BACKWARD_OK' in result.stdout


def test_submitting_ambiguous_ack_records_unknown_and_never_blindly_retries(tmp_path,monkeypatch):
    ctx,output,launch=launch_fixture(tmp_path);S=ctx.submission;calls=[]
    def ambiguous(argv,**kw):calls.append(argv);return 'not-an-ack'
    replace_closure(monkeypatch,S.submit_one,'command',ambiguous)
    with pytest.raises(ValueError,match='Ambiguous'):S.submit_one(output,launch,'prepare',prefix='pipeline')
    with pytest.raises(ValueError,match='Unknown'):S.submit_one(output,launch,'prepare',prefix='pipeline')
    assert len(calls)==1 and A.read(output/'pipeline_submissions.json')[0]['status']=='unknown'


def terminal_fixture(tmp_path,monkeypatch,method='origin'):
    ctx,output,launch=launch_fixture(tmp_path,method);P=ctx.protocol;S=ctx.submission
    plan=A.hashed(dict(authorizes_training=True,tasks=[ctx.config.TASK],allocation=ctx.config.ALLOCATION,
        recommendation=dict(train_hours=ctx.config.ALLOCATION['train_hours'],evaluate_hours=4)))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'load_production',lambda *a,**kw:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(ctx.engine,'audit_resume',lambda *a,**kw:True)
    store=CheckpointStore(P.run_directory(output),plan['content_hash'])
    store.publish(dict(state=ctx.engine.initial_state()))
    intent=dict(status='recorded',phase='train',request=['fixture'],cluster='sporc',launch_sha256=launch['content_hash'],job='123')
    intent['intent_sha256']=A.digest({k:intent[k] for k in ('phase','request','cluster','launch_sha256')})
    A.write(output/'production_submissions.json',[intent]);calls=[]
    replace_closure(monkeypatch,S.resume,'preflight',lambda *a,**kw:None)
    replace_closure(monkeypatch,S.resume,'job_states',lambda ids:{i:'FAILED' for i in ids})
    def submit(output,launch,phase,**kw):
        calls.append(S.request(output,launch,phase,plan=kw['plan'],dependency=kw['dependency']));return str(124+len(calls))
    replace_closure(monkeypatch,S.resume,'submit_one',submit)
    return ctx,output,plan,calls


@pytest.mark.parametrize('method',REGISTRY)
def test_reviewed_continuation_submits_one_chain_with_frozen_allocation(monkeypatch,tmp_path,method):
    ctx,output,plan,calls=terminal_fixture(tmp_path,monkeypatch,method)
    row=ctx.submission.resume(output)
    hours=156 if method=='radiation' else 192
    assert row['train_allocation_hours']==hours and len(calls)==3
    assert '--time='+str(hours*60) in calls[0] and '--gres=gpu:a100:2' in calls[0]
    assert any(x.startswith('--dependency=afterok:') for x in calls[1])


def test_live_job_or_health_failure_blocks_duplicate_continuation(monkeypatch,tmp_path):
    ctx,output,plan,calls=terminal_fixture(tmp_path,monkeypatch)
    replace_closure(monkeypatch,ctx.submission.resume,'job_states',lambda ids:{i:'RUNNING' for i in ids})
    with pytest.raises(ValueError,match='terminal'):ctx.submission.resume(output)
    replace_closure(monkeypatch,ctx.submission.resume,'job_states',lambda ids:{i:'FAILED' for i in ids})
    A.write(ctx.protocol.run_directory(output)/'health_failure.json',{'failure':True})
    with pytest.raises(ValueError,match='health failure'):ctx.submission.resume(output)
    assert not calls


def test_budget_does_not_aggregate_foreign_campaign_reservations(monkeypatch,tmp_path):
    ctx,output,launch=launch_fixture(tmp_path);policy=ctx.config.POLICY
    foreign=tmp_path/'checkpoints/other_campaign';foreign.mkdir();A.write(foreign/'launch.json',{'reservation_bytes':10**20})
    needed=ctx.config.budget()+policy['reserve_bytes']-policy['source_bytes']
    monkeypatch.setattr(shutil,'disk_usage',lambda _:type('Disk',(),{'free':needed+1})())
    assert ctx.protocol.check_storage(launch)['required_bytes']==needed
    monkeypatch.setattr(shutil,'disk_usage',lambda _:type('Disk',(),{'free':needed-1})())
    with pytest.raises(OSError,match='Nothing deleted'):ctx.protocol.check_storage(launch)
    assert foreign.exists()
