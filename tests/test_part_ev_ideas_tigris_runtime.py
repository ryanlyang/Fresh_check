import copy
from importlib import import_module
import math
from pathlib import Path
import pytest
import torch
from part_ev_ideas_tigris.context import Context
from part_ev_ideas_tigris.config import REGISTRY
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_state_compare.identity import state_inventory

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_exact_original_model_capacity_weights_outputs_and_gradients(method):
    ctx=Context(method);cfg=ctx.config;source=import_module(cfg.source_package+'.model')
    torch.manual_seed(101);original=source.build_model(cfg.source_arm,trim=False)
    torch.manual_seed(101);candidate=ctx.model.build_model('candidate',trim=False)
    ctx.restart.compare(original.state_dict(),candidate.state_dict(),exact=True)
    assert sum(p.numel() for p in candidate.parameters())==cfg.COUNTS['candidate']
    assert import_module(cfg.source_package+'.config').PLATFORMS.keys()=={'sporc'}
    native=ctx.model.build_model('control',trim=False)
    keys={n for n in native.state_dict() if not (method=='modes' and n.startswith('mod.fc.'))}
    assert state_inventory(candidate,keys)==state_inventory(native,keys)
    values,_=ctx.runtime.tensors(ctx.runtime.fixed_batch(4,7),torch.device('cpu'))
    records=[]
    ctx.local_verification.activate(original);candidate.load_state_dict(original.state_dict())
    for model in (original,candidate):
        model.eval();model.zero_grad(set_to_none=True);torch.manual_seed(123)
        out=model(*values);out.square().mean().backward()
        records.append((out,{n:p.grad.clone() for n,p in model.named_parameters()}))
    ctx.restart.compare(records[0],records[1],exact=True)


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_fixed_restored_initial_identity_and_active_gradient_reference(method):
    ctx=Context(method);device=torch.device('cpu')
    proof=ctx.verification.initial_identity(device,0,1)
    if method=='routing':
        assert proof['optimizer_steps']==proof['retries']==0
        assert len(proof['comparisons'])==4 and proof['warmups_per_model']==1
    else:
        from part_ev_ideas_tigris.identity_probe import validate_probe
        base=ctx.model.build_model('control');layout=state_inventory(base,{n for n in base.state_dict() if not n.startswith('mod.fc.')})
        validate_probe(proof['identity_probe'],dict(identity_probe_policy=ctx.config.PROBE_POLICY,identity_inventory=layout),amp=False)
        assert proof['compares_logits'] is False and proof['identity_probe']['local_events']==8
    for arm in ctx.config.COUNTS:
        active=ctx.verification.active_parity(arm,device,0,1)
        assert active['gradients']==len(dict(ctx.model.build_model(arm).named_parameters()))


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_sixteen_updates_full_ranger_restart_and_detached_diagnostics(method,tmp_path):
    ctx=Context(method);R,S=ctx.runtime,ctx.restart;device=torch.device('cpu')
    base,model,opt,scaler,proof=ctx.verification.learning('candidate',device,0,1)
    assert proof['successful_updates']==16 and proof['changes'] and all(v>0 for v in proof['changes'].values())
    result=S.probe(base,model,opt,scaler,device,0,1,tmp_path)
    assert result['full_state'] and len(result['trials'])==4
    state=S.cpu_copy(base.state_dict());rng=capture_rank_state(base)
    assert ctx.diagnostics.sample(base,device)['finite']
    S.compare(base.state_dict(),state,exact=True);S.compare(capture_rank_state(base),rng,exact=True)
    io=ctx.benchmark.checkpoints(base,opt,scaler,tmp_path,'candidate',device,0,1)
    assert io['strict_whole_candidate_reload'] and io['exact_complete_roundtrip']


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_actual_method_profiler_stages_keep_their_original_names(method):
    ctx=Context(method)
    for arm in ctx.config.COUNTS:
        profiles=ctx.diagnostics.profile(arm,torch.device('cpu'),0,1)
        assert len(profiles)==2
        for profile in profiles:
            assert profile['events']==2 and profile['particles']==17
            assert set(profile['stages'])==ctx.diagnostics.expected_scopes(arm,profile['training'])
            assert all(s.startswith(method+'.') for s in profile['stages'])


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_world_and_mask_contract_and_context_independence(method):
    ctx=Context(method);R=ctx.runtime;device=torch.device('cpu')
    with pytest.raises(ValueError):R.fresh('candidate',device,2)
    with pytest.raises(ValueError):R.fresh('candidate',device,1,training_world=2)
    xs,y=R.tensors(R.fixed_batch(2,7),device)
    for dtype in (torch.bool,torch.float32,torch.int64):
        values=list(xs);values[-1]=xs[-1].to(dtype);R.input_health(values,device,1)
    for invalid in (float('nan'),.5,-1.,2.):
        values=list(xs);values[-1]=xs[-1].float();values[-1][0,0,0]=invalid
        with pytest.raises(ValueError):R.input_health(values,device,1)
    values=list(xs);values[-1]=xs[-1].clone();values[-1][0]=False
    with pytest.raises(ValueError):R.input_health(values,device,1)
    other=Context(method);R.STOP=True
    assert R.stopped() and not other.runtime.stopped()
    assert other.engine.initial_state('candidate')['task']['run_id']==ctx.config.TASKS[1]['run_id']
    for function in (ctx.engine.train,ctx.engine.evaluate):
        with pytest.raises(ValueError,match='candidate'):
            function(None,{},'control',device,*((0,1) if function==ctx.engine.train else ()))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()!=1,reason='requires one actual GH200; real admission runs in benchmark')
def test_actual_gpu_is_gh200():
    assert 'GH200' in torch.cuda.get_device_name(0)


@pytest.mark.parametrize('method',['routing','modes'])
def test_enabled_cpu_scaler_exercises_real_controlled_overflow_and_next_update(method,monkeypatch):
    ctx=Context(method);R=ctx.runtime;real=R.fresh
    def fresh(*a,**kw):
        base,model,opt,_=real(*a,**kw)
        return base,model,opt,torch.amp.GradScaler('cpu',enabled=True,init_scale=128.)
    monkeypatch.setattr(R,'fresh',fresh)
    result=ctx.verification.rejection('candidate',torch.device('cpu'),0,1)
    assert result['overflow']==dict(tested=True,passed=True,successful_after=True,rank_local=True)
    assert result['degenerate_head']==(method=='modes')
    assert result['stop'] and not R.STOP


