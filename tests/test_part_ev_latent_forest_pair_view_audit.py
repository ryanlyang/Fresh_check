"""Real full-model CPU reproduction and observer parity, never GPU admission."""
from contextlib import contextmanager
from copy import deepcopy
import pytest
import torch
from part_ev_latent_forest import shape_audit as A,precision as NP,runtime as NR,restart as S
from part_ev_latent_forest_sporc import precision as DP,runtime as DR
from part_ev_latent_forest_sporc.context import Context

torch.set_num_threads(2)


def attempt(platform,*,audit=True):
    device=torch.device('cpu');captured={}
    if platform=='sporc':
        ctx=Context();R=ctx.runtime
        base,model,opt,scaler=R.fresh('candidate',device,1,trim=False)
        run=lambda xs,y:R.step(base,model,opt,scaler,xs,y,0,1,audit=audit,amp=False)
        module=DR
    else:
        R=NR;base,opt,scaler=R.fresh('forest',device,trim=False)
        run=lambda xs,y:R.step(base,opt,scaler,xs,y,0,audit=audit,amp=False)
        module=NR
    original=module.audit_precision
    @contextmanager
    def observe(*args,**kwargs):
        with original(*args,**kwargs) as row:
            captured['trace']=row
            yield row
    module.audit_precision=observe
    raw=R.fixed_batch(3,128);xs,y=R.tensors(raw,device);R.seed_everything(101)
    try:
        result=run(xs,y)
        gradients={n:None if p.grad is None else p.grad.clone() for n,p in base.named_parameters()}
        return dict(result=result,trace=captured.get('trace'),gradients=gradients,
                    state=S.snapshot(base,opt,scaler,{'probe':'local_observer_parity'},{}))
    finally:module.audit_precision=original


@pytest.fixture(scope='module',params=['native','sporc'])
def traced(request):
    return request.param,attempt(request.param)


def test_large_native_bias_view_is_accounted_without_raising_forest_bound(traced):
    platform,proof=traced;row=proof['trace'];view=row['native_pair_views'][0]
    assert view['shape']==[24,128,128] and view['elements']==393216
    assert view['operator']=='aten.view.default' and view['storage_alias_exact'] and view['input_identity_exact']
    bound=max(512*512,3*128*128,3*128*128,3*238)
    assert view['elements']>bound and max(w['elements'] for w in row['largest'].values())<=bound
    assert proof['state']['optimizer']['inner']['state']
    (DP if platform=='sporc' else NP).validate(row,'torch.float32',candidate=True,backward=True)


def test_audit_changes_neither_values_gradients_ranger_scaler_modes_nor_rng(traced):
    platform,proof=traced;plain=attempt(platform,audit=False)
    for key in ('loss','skipped','scale','growth_tracker','lookahead','learning_rate','gradient_norm'):
        assert proof['result'][key]==plain['result'][key]
    S.compare(proof['gradients'],plain['gradients'],exact=True)
    S.compare(proof['state'],plain['state'],exact=True)


@pytest.mark.parametrize('platform',['native','sporc'])
def test_legacy_scope_logic_reproduces_failure_before_any_ranger_update(monkeypatch,platform):
    original=A.NativeProvenance.classify
    # Preserve the old module/ancestor behavior, disabling only the new exact
    # view path. This is a local reproducer of the old observer, not an overlay
    # installed into any campaign or a relaxation of the production guard.
    def legacy(self,phase,**kwargs):return original(self,phase)
    monkeypatch.setattr(A.NativeProvenance,'classify',legacy)
    with pytest.raises(ValueError,match='Forbidden forest tensor allocation.*393216'):
        attempt(platform)


@pytest.mark.parametrize('fault',['clone','detach','head','recompute','other_operator','wrong_shape','wrong_storage','wrong_dtype'])
def test_only_exact_native_output_identity_and_alias_receive_provenance(fault):
    from part_ev_latent_forest.model import build_model
    model=build_model(trim=False);a=A.NativeProvenance(model);a.geometry=(3,128)
    pair=torch.ones(3,8,128,128);a.capture_pair_output(None,None,pair)
    source=pair;result=pair.view(24,128,128);operator=torch.ops.aten.view.default;phase='forward'
    if fault=='clone':source=pair.clone();result=source.view(24,128,128)
    elif fault=='detach':source=pair.detach();result=source.view(24,128,128)
    elif fault=='head':a.head_active=True
    elif fault=='recompute':phase='recompute'
    elif fault=='other_operator':operator=torch.ops.aten.clone.default
    elif fault=='wrong_shape':result=pair.view(3,8,128,128)
    elif fault=='wrong_storage':result=result.clone()
    elif fault=='wrong_dtype':result=result.double()
    if fault.startswith('wrong_'):
        with pytest.raises(ValueError,match='exact shape/dtype/storage identity'):
            a.classify(phase,operator=operator,args=(source,[-1,128,128]),result=result)
    else:assert a.classify(phase,operator=operator,args=(source,[-1,128,128]),result=result) is None
    assert not a.pair_views


@pytest.mark.parametrize('fault',['missing','identity','alias','operator','dtype','source_shape','target_shape','count','phase','geometry','policy','head_maximum'])
def test_controller_rejects_missing_forged_view_and_real_head_overallocation(traced,fault):
    platform,proof=traced;row=deepcopy(proof['trace']);view=row['native_pair_views'][0]
    if fault=='missing':row.pop('native_pair_views')
    elif fault=='identity':view['input_identity_exact']=False
    elif fault=='alias':view['storage_alias_exact']=False
    elif fault=='operator':view['operator']='aten.clone.default'
    elif fault=='dtype':view['dtype']='torch.bfloat16'
    elif fault=='source_shape':view['source_shape']=[3,16,128,128]
    elif fault=='target_shape':view['shape']=[3,8,128,128]
    elif fault=='count':view['elements']-=1
    elif fault=='phase':view['phase']='recompute'
    elif fault=='geometry':view['batch']=4
    elif fault=='policy':row['shape_accounting']='registered_native_scopes_and_logits_ancestors_v1'
    elif fault=='head_maximum':row['largest']['forward']={k:deepcopy(view[k]) for k in ('shape','elements','dtype','operator')}
    with pytest.raises((ValueError,KeyError)):
        (DP if platform=='sporc' else NP).validate(row,'torch.float32',candidate=True,backward=True)
