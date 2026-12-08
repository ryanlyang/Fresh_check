"""Synthetic legacy memory records plus executed full-manybody CPU checks."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from part_ev_frontier_sporc import artifacts as A,memory_review as M,memory_lifecycle as L
from part_ev_frontier_sporc.context import Context
from scripts import submit_part_ev_frontier_sporc as cli

torch.set_num_threads(1)


def gib(n):return int(n*2**30)


def raw_fixture():
    """Synthetic values inspired by the old template pattern, NOT manybody measurements."""
    capacity=gib(39.516)
    def memory(a,r):return [dict(rank=0,allocated=gib(a),reserved=gib(r)),dict(rank=1,allocated=gib(a),reserved=gib(20.4))]
    def timing():return [dict(rank=i,windows=[dict(allocated_after=gib(12.),reserved_after=gib(20.1))]) for i in range(2)]
    return dict(complete=True,runtime=dict(gpu=dict(name='SYNTHETIC A100 fixture',capability=[8,0],total_memory=capacity)),
        verification_memory=memory(18.,20.7),models={arm:dict(memory=memory(18.,35.8),training=timing(),stress=timing()) for arm in ('control','candidate')})


@pytest.fixture
def campaign(tmp_path):
    root=tmp_path/'old_manybody';source=root/'source';source.mkdir(parents=True)
    (source/'frozen.py').write_text('# synthetic frozen source; never imported\n')
    inventory=A.inventory(source);A.write(root/'source_manifest.json',inventory)
    common=dict(schema='part_ev_frontier_sporc_v1',method='manybody',source_sha256=A.digest(inventory),science_sha256='a'*64)
    resources=dict(machine='x86_64',gpu='a100',gpus=2,local_batch=256,batchnorm='SyncBatchNorm')
    environment={'fixture':'unchanged'}
    launch=A.hashed(dict(common,output=str(root),platform='sporc',resources=resources,environment=environment));A.write(root/'launch.json',launch)
    spec=A.hashed(dict(common,launch_sha256=launch['content_hash'],parameters=M.COUNTS,
        authorizes_training=False,environment=environment,data_contents_sha256='d'*64));A.write(root/'campaign.json',spec)
    raw=raw_fixture();raw.update(common,launch_sha256=launch['content_hash'],campaign_sha256=spec['content_hash'],parameters=M.COUNTS,
        data_contents_sha256='d'*64,environment_sha256=A.digest(environment))
    raw['runtime'].update(platform='sporc',resources=resources,world_size=2,global_batch=512)
    A.write(root/'benchmark.json',A.hashed(raw))
    A.write(root/'summary.json',A.hashed(dict(schema=common['schema'],method='manybody',passed=False,complete=True,
        authorizes_training=False,failures=['ValueError: Actual allocated/reserved GPU headroom'])))
    return root


def files(root):return {p.relative_to(root).as_posix():A.sha(p) for p in root.rglob('*') if p.is_file()}


def test_authenticated_report_is_readonly_and_not_admission(campaign):
    before=files(campaign);r=M.inspect(campaign)
    assert r['status']=='reserved_peak_only_headroom_violation' and r['fresh_boundary_retry_has_plausible_rationale']
    assert len(r['peaks'])==6 and len(r['sampled_windows'])==8
    assert r['authorizes_training'] is False and r['authorizes_benchmark_retry'] is False
    assert r['fragmentation_proven'] is False and r['requires_fresh_benchmark']
    assert before==files(campaign)
    assert 'cached_bytes' not in json.dumps(r)
    assert r['saved_summary']['passed'] is False


@pytest.mark.parametrize('case',('live','verification','sustained','incomplete','missing_rank','missing_windows','bad_window',
    'bad_peak','inconsistent_peak','policy_no_trace','already_corrected','within_ceiling'))
def test_unsafe_or_unknown_pattern_never_gets_retry_rationale(case):
    r=raw_fixture()
    if case=='live':r['models']['candidate']['memory'][0].update(allocated=gib(36.),reserved=gib(37.))
    elif case=='verification':r['verification_memory'][0]['reserved']=gib(36.)
    elif case=='sustained':r['models']['candidate']['training'][0]['windows'][0]['reserved_after']=gib(35.7)
    elif case=='incomplete':r['complete']=False
    elif case=='missing_rank':r['models']['candidate']['memory'].pop()
    elif case=='missing_windows':r['models']['candidate']['stress'][0]['windows']=[]
    elif case=='bad_window':r['models']['candidate']['stress'][0]['windows']=[None]
    elif case=='bad_peak':r['models']['candidate']['memory'][0]['allocated']=None
    elif case=='inconsistent_peak':r['models']['candidate']['training'][0]['windows'][0]['allocated_after']=gib(19.)
    elif case=='policy_no_trace':r['runtime']['memory_lifecycle']=deepcopy(L.POLICY)
    elif case=='already_corrected':
        r['runtime']['memory_lifecycle']=deepcopy(L.POLICY)
        r['models']['candidate']['memory_trace']=[]
    elif case=='within_ceiling':
        for model in r['models'].values():model['memory'][0]['reserved']=gib(20.4)
    result=M.describe(r)
    assert result['fresh_boundary_retry_has_plausible_rationale'] is False
    assert result['authorizes_training'] is False
    if case=='live':assert result['status']=='live_allocation_headroom_violation'
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('case',('checksum','source','campaign_link','science','environment','contents','gpu','model'))
def test_stale_tampered_or_wrong_source_metadata_cannot_be_inspected_as_manybody(case,campaign):
    if case=='source':(campaign/'source/frozen.py').write_text('# changed')
    else:
        row=A.read(campaign/'benchmark.json');row.pop('content_hash')
        if case=='campaign_link':row['campaign_sha256']='0'*64
        elif case=='science':row['science_sha256']='0'*64
        elif case=='environment':row['environment_sha256']='0'*64
        elif case=='contents':row['data_contents_sha256']='0'*64
        elif case=='gpu':row['runtime']['gpu']['name']='GH200'
        elif case=='model':row['method']='frames'
        changed=A.hashed(row)
        if case=='checksum':changed['complete']=False
        A.write(campaign/'benchmark.json',changed)
    with pytest.raises(ValueError):M.inspect(campaign)


def test_memory_cli_never_constructs_model_or_calls_slurm(campaign,monkeypatch,capsys):
    monkeypatch.setattr(cli,'Context',lambda *a:pytest.fail('Read-only memory mode must not construct a context'))
    before=files(campaign)
    cli.launch(cli.parse(['--mode','memory','--model','manybody','--output',str(campaign)]))
    assert files(campaign)==before
    assert json.loads(capsys.readouterr().out)['method']=='manybody'
    with pytest.raises(SystemExit):cli.parse(['--mode','memory','--model','frames','--output',str(campaign)])
    with pytest.raises(SystemExit):cli.parse(['--mode','memory','--output',str(campaign),'--reviewed'])


def test_memory_cli_needs_no_torch_numpy_or_root_packages(campaign,tmp_path):
    root=Path(__file__).resolve().parents[1]
    code=r'''
import builtins,sys
original=builtins.__import__
def block(name,*a,**kw):
    if name.split('.')[0] in ('torch','numpy','uproot','weaver'):raise RuntimeError('GPU/data package imported: '+name)
    return original(name,*a,**kw)
builtins.__import__=block
from scripts import submit_part_ev_frontier_sporc as S
S.launch(S.parse(['--mode','memory','--model','manybody','--output',sys.argv[1]]))
'''
    env=dict(os.environ,PYTHONPATH=str(root),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run([sys.executable,'-B','-c',code,str(campaign)],cwd=tmp_path,env=env,text=True,capture_output=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    assert json.loads(result.stdout)['authorizes_training'] is False


def test_real_manybody_populated_ranger_rng_buffers_and_cursors_unchanged_by_boundary():
    from part_ev_reference_frames.observations import empty_counts,add_counts
    ctx=Context('manybody');R=ctx.runtime;S=ctx.restart
    base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1)
    try:
        state=ctx.engine.initial_state()
        for i in range(7):
            xs,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
            row=R.step(base,model,opt,scaler,xs,y,i,1)
            state.update(step=i+1,successful_updates=i+1,train_batches_consumed=i+1)
            state['physical_train']=add_counts(state['physical_train'],row['physical_counts'])
        private={name:torch.Generator().manual_seed(391).get_state() for name in ('train','val')};auth={'probe':'manybody_memory_lifecycle_cpu_fixture'}
        before=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=1)
        with L.Phase('validation',base,torch.device('cpu')) as phase:pass
        after=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=1)
        S.compare(after,before,exact=True)
        assert sum(p.numel() for p in base.parameters())==2449014
        assert opt.step_counter==1 and all(p.grad is None for p in base.parameters())
        assert phase['enter']['gradients_cleared'] and phase['leave']['gradients_cleared']
    finally:ctx.model.close(base)


def test_actual_full_manybody_streaming_validation_uses_shared_production_boundaries(monkeypatch):
    ctx=Context('manybody');R=ctx.runtime
    base=ctx.model.build_model('candidate',trim=False);ctx.source('verification').activate(base)
    before=L.boundary;calls=[]
    def observe(*a,**kw):calls.append(True);return before(*a,**kw)
    monkeypatch.setattr(L,'boundary',observe)
    try:
        result=ctx.engine.validate(base,iter([R.fixed_batch(512,7)]),torch.device('cpu'),0,1,512)
        assert result['physical_counts']['jets']==512 and len(calls)==2
        assert result['seconds']>=result['memory_phase'][0]['seconds']
        assert result['memory_phase'][0]['passed']
        assert result['memory_phase'][0]['finish']['device_type']=='cpu'  # Never GPU admission.
    finally:ctx.model.close(base)


@pytest.mark.parametrize('arm',('control','candidate'))
@pytest.mark.parametrize('fault',('missing_trace','peak','reset_policy','missing_rank','missing_full_validation'))
def test_manybody_admission_still_rejects_missing_or_hidden_memory_violations(arm,fault):
    from part_ev_frontier_sporc.memory_evidence import validate
    from tests._sporc_memory_fixture import attach
    model=dict(memory=[dict(rank=i,allocated=gib(1),reserved=gib(2)) for i in (0,1)],
        validation={},inference={k:{} for k in ('throughput','latency','full_validation')})
    attach(model,'manybody',arm);validate(model,'manybody',arm,gib(39.516))
    if fault=='missing_trace':del model['memory_trace']
    elif fault=='peak':model['memory_trace'][0]['phases'][0]['finish']['peak_reserved']=gib(35.697)
    elif fault=='reset_policy':model['memory_trace'][0]['policy']['phase_peak_resets']=True
    elif fault=='missing_rank':model['memory_trace'].pop()
    elif fault=='missing_full_validation':del model['inference']['full_validation']['memory_phase']
    with pytest.raises((KeyError,ValueError)):validate(model,'manybody',arm,gib(39.516))


def test_manybody_inference_keeps_all_original_full_capacity_cases(monkeypatch):
    from contextlib import contextmanager
    from tests.test_part_ev_frontier_sporc_memory import Toy
    ctx=Context('manybody');base=Toy();native=ctx.source('runtime');fixed=native.fixed_batch;calls=[]
    @contextmanager
    def audit(*a,**kw):yield dict(passed=True)
    monkeypatch.setattr(ctx.precision,'audit_precision',audit)
    def fixture(batch,n):calls.append((batch,n));return fixed(batch,n)
    monkeypatch.setattr(native,'fixed_batch',fixture)
    result=ctx.benchmark.inference(base,torch.device('cpu'))
    assert calls==[(256,128),(1,128),(512,128)]
    for name,warm,steps in (('throughput',10,20),('latency',10,100),('full_validation',1,3)):
        assert result[name]['warmup']==warm and result[name]['steps']==steps
        assert result[name]['memory_phase']['scope']=='root_only' and result[name]['memory_phase']['passed']
