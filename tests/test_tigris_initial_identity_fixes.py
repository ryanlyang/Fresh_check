import copy
import importlib
import json
from pathlib import Path
import pytest
import torch
from part_ev_transport import verification as TV,runtime as TR,identity_probe as TP
from part_ev_transport.observations import NATIVE
from part_ev_transport.config import IDENTITY_POLICY,IDENTITY_PROBE_POLICY,PARITY
from part_ev_state_compare.identity import validate_post_forward_state
from tests.tigris_identity_fixtures import inventory,transport_repeat


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('package',['part_ev_class_hypothesis','part_ev_decay_hypotheses'])
@pytest.mark.parametrize('change',['bn_small','bn_large','parameter','counter'])
def test_only_bounded_registered_postforward_bn_statistics_may_differ(package,change,monkeypatch):
    V=importlib.import_module(package+'.verification');original=V.post_forward_state
    def perturb(actual,expected,layout,policy):
        if change.startswith('bn_'):key=next(n for n in layout['batchnorm_running_stats'] if n.endswith('running_mean'))
        elif change=='parameter':key=next(n for n,m in layout['tensors'].items() if m['role']=='parameter')
        else:key=next(n for n in layout['tensors'] if n.endswith('num_batches_tracked'))
        actual[key].view(-1)[0]+=1e-7 if change=='bn_small' else 1
        return original(actual,expected,layout,policy)
    monkeypatch.setattr(V,'post_forward_state',perturb)
    if change=='bn_small':
        row=V.initial_identity(torch.device('cpu'))
        assert row['base_state_initial_exact'] and row['rng_exact']
        errors=row['post_forward_state']['batchnorm_errors']
        assert any(not e['exact'] for e in errors.values())
        assert all(e['max_tolerance_ratio']<=1 for e in errors.values())
    else:
        with pytest.raises(ValueError):V.initial_identity(torch.device('cpu'))


@pytest.mark.parametrize('package,arm',[('part_ev_class_hypothesis','hypothesis'),('part_ev_decay_hypotheses','decay')])
def test_batchnorm_initialization_is_still_exact(package,arm,monkeypatch):
    V=importlib.import_module(package+'.verification');fresh=V.R.fresh
    def changed(kind,*a,**kw):
        result=fresh(kind,*a,**kw)
        if kind==arm:
            with torch.no_grad():next(m for m in result[0].modules() if isinstance(m,torch.nn.BatchNorm1d)).running_mean.add_(1e-7)
        return result
    monkeypatch.setattr(V.R,'fresh',changed)
    with pytest.raises(ValueError,match='Exact tensor changed'):V.initial_identity(torch.device('cpu'))


def test_embedded_transport_probe_has_fixed_restored_trials_and_exact_cleanup(tmp_path,monkeypatch):
    fresh=TR.fresh;models=[];observed={};handles=[];original_hooks={}
    def record(arm,*a,**kw):
        result=fresh(arm,*a,**kw);base=result[0];models.append(base);observed[arm]=[]
        original_hooks[arm]={n:set(m._forward_hooks) for n,m in base.named_modules()}
        def before(model,_):
            assert all(p.grad is None for p in model.parameters())
            observed[arm].append(copy.deepcopy(model.state_dict()))
        handles.append(base.register_forward_pre_hook(before));return result
    monkeypatch.setattr(TR,'fresh',record)
    try:proof=TV.initial_identity(torch.device('cpu'),diagnostic_directory=tmp_path)
    finally:
        for h in handles:h.remove()
    raw=json.loads((tmp_path/'probe.json').read_text());assert raw==proof['native_repeat']
    assert raw['passed'] and raw['optimizer_steps']==0 and raw['retries']==0
    assert [t['name'] for t in raw['trials']]==IDENTITY_PROBE_POLICY['warmup_trials']+IDENTITY_PROBE_POLICY['measured_trials']
    assert set(raw['comparisons'])==set(IDENTITY_PROBE_POLICY['comparisons'])
    TP.validate({'identity_inventory':raw['identity_inventory']},raw,amp=False)
    for arm,base in zip(('control','transport'),models):
        assert len(observed[arm])==3
        for state in observed[arm][1:]:
            for name,value in observed[arm][0].items():assert torch.equal(state[name],value)
        for name,value in observed[arm][0].items():assert torch.equal(base.state_dict()[name],value)
        assert all(p.grad is None for p in base.parameters())
        assert {n:set(m._forward_hooks) for n,m in base.named_modules()}==original_hooks[arm]
    assert NATIVE.get() is False


def test_transport_discrepancy_still_blocks_and_saves_detailed_failure(tmp_path,monkeypatch):
    fresh=TR.fresh;handles=[];models=[];original_hooks=[]
    def changed(arm,*a,**kw):
        result=fresh(arm,*a,**kw);models.append(result[0])
        original_hooks.append({n:set(m._forward_hooks) for n,m in result[0].named_modules()})
        if arm=='transport':handles.append(result[0].mod.blocks[4].register_forward_hook(lambda m,a,out:out+.01))
        return result
    monkeypatch.setattr(TR,'fresh',changed)
    try:
        with pytest.raises(ValueError,match='tensor bound'):TV.initial_identity(torch.device('cpu'),diagnostic_directory=tmp_path)
    finally:
        for h in handles:h.remove()
    raw=json.loads((tmp_path/'probe.json').read_text())
    assert raw['passed'] is False and raw['error']['stage']=='admission'
    assert set(raw['comparisons'])==set(IDENTITY_PROBE_POLICY['comparisons'])
    assert raw['largest_errors'][0]['max_tolerance_ratio']>1
    assert any(r['mismatched_elements']>0 for r in raw['comparisons']['native_vs_candidate']['features'].values())
    assert NATIVE.get() is False and all(p.grad is None for base in models for p in base.parameters())
    for base,hooks in zip(models,original_hooks):assert {n:set(m._forward_hooks) for n,m in base.named_modules()}==hooks


@pytest.mark.parametrize('bad',[
    lambda r:r.update(retries=1),lambda r:r.update(warmups_per_model=2),
    lambda r:r.update(optimizer_steps=False),lambda r:r.update(warmups_per_model=True),
    lambda r:r.update(retries=False),
    lambda r:r['trials'].pop(),lambda r:r['trials'][2].update(exact_restore=False),
    lambda r:r['trials'][3].update(gradients_cleared=False),
    lambda r:r['comparisons'].pop('native_repeat'),
    lambda r:r['comparisons']['native_repeat']['features']['particle_0'].update(max_tolerance_ratio=1.01),
    lambda r:r['comparisons']['native_repeat']['features']['particle_0'].update(atol=1.),
    lambda r:r['comparisons']['native_vs_candidate']['gradients'].pop('x'),
    lambda r:r['comparisons']['native_vs_candidate']['features'].pop('particle_7'),
    lambda r:r['comparisons']['candidate_repeat'].update(rng_exact=False),
    lambda r:r['comparisons']['native_repeat']['post_forward_state']['exact_keys'].remove('bn.num_batches_tracked'),
    lambda r:r['comparisons']['native_repeat']['post_forward_state']['batchnorm_errors']['bn.running_mean'].update(max_abs_error=.1,max_tolerance_ratio=2.,exact=False),
])
def test_embedded_evidence_cannot_waive_repeats_bounds_or_exact_state(bad):
    layout=inventory();pipeline={'trimmer','embedding','pairs','classifier','class_0','class_1',*[f'particle_{i}' for i in range(8)]}
    row=transport_repeat(layout,pipeline,amp=False);bad(row)
    with pytest.raises((ValueError,KeyError)):TP.validate({'identity_inventory':layout},row,amp=False)


@pytest.mark.parametrize('stem',['class_hypothesis','decay_hypotheses','transport'])
@pytest.mark.parametrize('change',['missing','wrong_inventory','excess_error','wrong_policy'])
def test_complete_benchmark_rechecks_typed_identity_evidence(stem,change):
    fixture=importlib.import_module('tests.test_part_ev_'+stem+'_protocol')
    spec,row,launch=fixture.evidence();proof=row['models'][0]['correctness'][0]['checks']['initial_identity']
    state=(proof['native_repeat']['comparisons']['native_repeat']['post_forward_state'] if stem=='transport' else proof['post_forward_state'])
    if change=='missing':state['batchnorm_errors'].clear()
    elif change=='wrong_inventory':state['inventory']['tensors']['x']['role']='buffer'
    elif change=='wrong_policy':state['policy']['atol']=1.
    else:state['batchnorm_errors']['bn.running_mean'].update(max_abs_error=.1,max_tolerance_ratio=2.,exact=False)
    with pytest.raises((ValueError,KeyError)):fixture.validate(spec,row,launch)


@pytest.mark.parametrize('stem',['class_hypothesis','decay_hypotheses','transport'])
def test_short_cpu_summary_has_no_checkpoint_warning_signal(stem,tmp_path):
    S=importlib.import_module('part_ev_'+stem+'.submission');C=importlib.import_module('part_ev_'+stem+'.config')
    launch=dict(platform='tigris',resources=C.PLATFORMS['tigris'],account='fixture')
    for phase in ('summary','dispatch','report'):
        assert not any(a.startswith(('--signal=','--gres=')) for a in S.request(tmp_path,launch,phase))
    assert any(a.startswith('--signal=') for a in S.request(tmp_path,launch,'benchmark'))


@pytest.mark.parametrize('stem',['class_hypothesis','decay_hypotheses','transport'])
def test_preparation_binds_real_model_registration_and_rejects_policy_drift(stem,tmp_path,monkeypatch):
    P=importlib.import_module('part_ev_'+stem+'.protocol');C=importlib.import_module('part_ev_'+stem+'.config')
    control=importlib.import_module('part_ev_'+stem+'.control')
    env={'torch_cuda':'fixture-no-GPU-access'}
    launch=dict(content_hash='launch',environment=env,data='metadata fixture',source_sha256='source',control_mode='fresh')
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'runtime_environment',lambda:dict(env));monkeypatch.setattr(P,'check_storage',lambda *a:0)
    monkeypatch.setattr('part_ev_fullscale.data.inspect_dataset',lambda *a,**kw:{'splits':{'train':{},'val':{}}})
    monkeypatch.setattr('part_ev_message_study.controls.verify_data_contents',lambda *a:{'synthetic_metadata':True})
    monkeypatch.setattr(control,'identity',lambda source,spec,checksum:P.hashed(dict(initial_state_sha256=checksum)))
    monkeypatch.setattr(P,'verify_data',lambda *a:None)
    prepared=P.prepare(tmp_path)  # Actual constructors/registration; no ROOT, CUDA or Slurm access.
    assert prepared['identity_policy']==C.IDENTITY_POLICY
    layout=prepared['identity_inventory']
    assert layout['batchnorm_running_stats']
    assert {n for n,m in layout['tensors'].items() if m['role']=='parameter'}==set(prepared['model_inventories']['control'])
    assert P.load(tmp_path)==prepared
    changed=copy.deepcopy(prepared);changed.pop('content_hash');changed['identity_policy']['atol']=1.
    P.write(tmp_path/'campaign.json',P.hashed(changed))
    with pytest.raises(ValueError,match='contract changed'):P.load(tmp_path)
