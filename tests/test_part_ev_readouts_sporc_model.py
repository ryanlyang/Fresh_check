"""CPU model/Ranger checks; these do not claim A100 SyncBN/CUDA evidence."""
from copy import deepcopy
from contextvars import ContextVar
from pathlib import Path
import pytest
import torch
from part_ev_readouts_sporc.context import Context
from part_ev_readouts_sporc.config import REGISTRY,head_key
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load

torch.set_num_threads(1)


@pytest.fixture
def context(request):
    ctx=Context(request.param)
    if request.param=='grammar':
        from part_ev_shower_grammar.backend import OracleBackend
        ctx.backend=OracleBackend()  # Explicit diagnostics only, never production admission.
    return ctx


@pytest.mark.parametrize('context',tuple(REGISTRY),indirect=True)
def test_capacity_full_native_and_zero_extension_identity(context):
    ctx=context;R=ctx.runtime
    R.seed_everything(101);native=ctx.model.build_model('control',trim=False)
    R.seed_everything(101);model=ctx.model.build_model(trim=False)
    try:
        assert sum(p.numel() for p in model.parameters())==ctx.config.COUNTS['candidate']
        assert sum(p.numel() for p in native.parameters())==2327462
        assert {n for n,_ in model.named_parameters() if head_key(ctx.config.method,n)}=={n for n,_ in model.named_parameters() if ctx.model.head_key(n)}
        native.eval();model.eval();xs,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
        with torch.no_grad():
            a=native(*xs);b=model(*xs)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        ctx.model.assert_clear(model)
    finally:ctx.model.close(native);ctx.model.close(model)


@pytest.mark.parametrize('context',tuple(REGISTRY),indirect=True)
def test_actual_forward_backward_precision_and_global_population(context):
    ctx=context;R=ctx.runtime;base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    try:
        ctx.source('verification').activate(base)
        xs,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
        row=R.step(base,model,opt,scaler,xs,y,0,1,audit=True)
        assert row['skipped']==0 and row['lookahead']==1 and row['physical_counts']['jets']==4
        assert row['precision']['passed'] and row['gradient_norm']>0
        assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in base.parameters())
        ctx.model.assert_clear(base)
    finally:ctx.model.close(base)


@pytest.mark.parametrize('context',tuple(REGISTRY),indirect=True)
def test_cpu_fixed_restored_identity_proof_is_not_two_rank_gpu_admission(context):
    proof=context.verification.identity(torch.device('cpu'),0,1)
    assert proof['passed'] and proof['world_size']==1 and proof['maximum_ratio']<=1
    assert proof['control_dtype']==proof['candidate_dtype']=='torch.float32'


@pytest.mark.parametrize('context',tuple(REGISTRY),indirect=True)
@pytest.mark.parametrize('n',(1,2,9))
def test_degenerate_graph_has_explicit_gradients(context,n):
    ctx=context;R=ctx.runtime;base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    try:
        ctx.source('verification').activate(base)
        xs,y=R.tensors(R.fixed_batch(4,n),torch.device('cpu'));R.step(base,model,opt,scaler,xs,y,0,1,amp=False)
        assert all(p.grad is not None for p in base.parameters())
    finally:ctx.model.close(base)


@pytest.mark.parametrize('context',tuple(REGISTRY),indirect=True)
def test_real_populated_ranger_exact_disk_restore_and_corruption(context,tmp_path):
    ctx=context;R=ctx.runtime;S=ctx.restart;base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    try:
        state=ctx.engine.initial_state();auth={'fixture':'CPU_complete_state'}
        for i in range(7):
            xs,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'));row=R.step(base,model,opt,scaler,xs,y,i,1)
            state.update(step=i+1,successful_updates=i+1,train_batches_consumed=i+1)
            state['physical_train']['jets']+=4
        generators={s:torch.Generator().manual_seed(123).get_state() for s in ('train','val')}
        saved=S.snapshot(base,opt,scaler,state,auth,loader_generators=generators,world=1)
        path=tmp_path/'complete.pt';atomic_torch_save(saved,path);loaded=trusted_load(path)
        S.compare(saved,loaded,exact=True)
        assert S.validate_payload(loaded,base,auth,world=1)
        with torch.no_grad():next(base.parameters()).add_(1)
        restored=S.restore(loaded,base,opt,scaler,auth,rank=0,world=1,apply_rng=True)
        S.exact_loaded(loaded,base,opt,scaler,restored,auth,generators,1)
        for key in ('rng','scaler','modes','loader_generators'):
            bad=deepcopy(loaded);del bad['rank_states'][0][key]
            with pytest.raises(ValueError):S.validate_payload(bad,base,auth,world=1)
        bad=deepcopy(loaded);bad['state']['step']+=1
        with pytest.raises(ValueError):S.validate_payload(bad,base,auth,world=1)
    finally:ctx.model.close(base)


@pytest.mark.parametrize('context',tuple(REGISTRY),indirect=True)
def test_cpu_seven_updates_validation_transaction_not_gpu_admission(context,tmp_path):
    ctx=context;device=torch.device('cpu')
    base,model,opt,scaler,proof=ctx.verification.learning(device,0,1)
    try:
        result=ctx.verification.continuation(base,model,opt,scaler,device,0,1,tmp_path,proof)
        assert result['passed'] and result['world_size']==1  # Production gate requires world=2.
        assert result['production_interval_unchanged']==20000
        assert all(t['exact_restore'] and t['validation_transaction'] for t in result['trials'])
        assert all([r['validated_checks'] for r in t['updates']]==[0,0,0,1,1,1,1] for t in result['trials'])
    finally:ctx.model.close(base)


def test_root_thread_preserves_backend_context(monkeypatch):
    import part_ev_readouts_sporc.runtime as module
    from types import SimpleNamespace
    from concurrent.futures import ThreadPoolExecutor
    key=ContextVar('explicit_native_backend',default=None)
    def old(ctx):
        def call(action,rank,world):
            with ThreadPoolExecutor(1) as pool:return pool.submit(action).result()
        return SimpleNamespace(root_call=call)
    monkeypatch.setattr(module,'distributed_runtime',old)
    r=module.create(Context('origin'));token=key.set('admitted-x86-backend')
    try:assert r.root_call(key.get,0,2)=='admitted-x86-backend'
    finally:key.reset(token)
