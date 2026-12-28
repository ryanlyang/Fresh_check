"""Per-forward proofs and the actual inference loop, using explicit CPU fixtures."""
from copy import deepcopy
from importlib import import_module
import json
import threading
from types import MethodType
import pytest
import torch
from part_ev_reciprocal_v2_fp32_sporc.context import context


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def inputs(c):return c.runtime.tensors(c.source('fixtures').batch(2,7),torch.device('cpu'))[0]


@pytest.fixture(scope='module')
def repeated_row():
    torch.set_num_threads(2);c=context();model=c.model.build_model(trim=False).eval();xs=inputs(c)
    with torch.no_grad(),c.precision.audit_precision(model) as row:
        model(*xs);model(*xs)
    return row,c.precision.inventory(model)


def test_repeated_fp32_forwards_are_six_each_and_twelve_in_the_observed_total(repeated_row):
    row,inventory=repeated_row;c=context();P=c.source('precision')
    c.precision.validate(row,'torch.float32',inventory=inventory,candidate=True,forwards=2)
    with pytest.raises(ValueError,match='Complete measured forward'):
        c.precision.validate(row,'torch.float32',inventory=inventory,candidate=True)
    assert row['passed'] and row['forward_calls']==2 and len(row['forward_evidence'])==2
    assert row['backward_boundary_thread'] is None
    for frame in row['forward_evidence']:
        assert set(frame['observed_activations'].values())=={'torch.float32'}
        for scope in P.LEARNED:
            counts=[v for k,v in frame['functional'].items() if k.startswith('forward:refinement.'+scope+':')
                and any(op in k for op in ('aten.mm.','aten.addmm.','aten.bmm.'))]
            assert sum(counts)==6
    for scope in P.LEARNED:
        assert sum(v for k,v in row['functional'].items() if k.startswith('forward:refinement.'+scope+':')
            and any(op in k for op in ('aten.mm.','aten.addmm.','aten.bmm.')))==12
    # The old diagnostic's single-forward rule remains intact; it cannot
    # reinterpret two forwards as one and has not been globally relaxed.
    old=import_module('part_ev_reciprocal_fp32_core.precision')
    with pytest.raises(ValueError,match='All six FP32'):
        old.validate(dict(row,policy='diagnostic_fp32_macros_amp_elsewhere_v1'),
            'torch.float32',inventory,recomputed=False)


@pytest.mark.parametrize('fault',['missing_frame','wrong_count','wrong_order','extra_frame_field',
    'compensating_counts','half_contraction','missing_module','missing_statistics','global_mismatch'])
def test_each_forward_and_its_binding_to_the_observed_total_fail_closed(repeated_row,fault):
    row,inventory=repeated_row;row=deepcopy(row);frame=row['forward_evidence'][0]
    key=next(k for k in frame['functional'] if k.startswith('forward:refinement.projection:') and 'aten.mm.' in k)
    if fault=='missing_frame':row['forward_evidence'].pop()
    elif fault=='wrong_count':row['forward_calls']=1
    elif fault=='wrong_order':frame['index']=2
    elif fault=='extra_frame_field':frame['passed']=True
    elif fault=='compensating_counts':
        frame['functional'][key]-=1;row['forward_evidence'][1]['functional'][key]+=1
        # The aggregate is still twelve; each individual forward must be six.
    elif fault=='half_contraction':
        value=frame['functional'].pop(key);frame['functional'][key.replace('torch.float32','torch.float16')]=value
    elif fault=='missing_module':frame['observed_activations'].pop(next(iter(frame['observed_activations'])))
    elif fault=='missing_statistics':
        frame['functional']={k:v for k,v in frame['functional'].items() if not k.startswith('forward:refinement.statistics:')}
    else:row['functional'][key]+=1
    with pytest.raises(ValueError):
        context().precision.validate(row,'torch.float32',inventory=inventory,candidate=True,forwards=2)


def test_two_forwards_cannot_substitute_for_a_single_training_backward_proof(repeated_row):
    row,inventory=repeated_row;row=deepcopy(row);row['backward_boundary_thread']=1
    # Reuse real single-call training evidence for the backward operations so
    # rejection is specifically about the wrong forward population.
    c=context();model=c.model.build_model(trim=False).train();xs=inputs(c)
    with c.precision.audit_precision(model) as training:model(*xs).square().sum().backward()
    row['functional'].update({k:v for k,v in training['functional'].items() if k.startswith('backward:')})
    with pytest.raises(ValueError,match='Single training forward'):
        c.precision.validate(row,'torch.float32',inventory=inventory,candidate=True,backward=True)


def test_actual_second_forward_with_half_precision_core_is_rejected():
    c=context();model=c.model.build_model(trim=False).eval();xs=inputs(c)
    macro=model.mod.macros[0];original=macro.pure
    from part_ev_reciprocal_refinement.refinement import RefinementMacro
    def half(self,*args,**kwargs):
        with torch.autocast('cpu',dtype=torch.float16):return RefinementMacro.pure(self,*args,**kwargs)
    with pytest.raises(ValueError,match='All six FP32') as error:
        with torch.no_grad(),c.precision.audit_precision(model) as row:
            model(*xs)
            macro.pure=MethodType(half,macro)
            try:model(*xs)
            finally:macro.pure=original
    evidence=error.value.precision_evidence
    assert not evidence['passed'] and evidence['forward_calls']==1
    assert evidence['failed_forward']['index']==2


@pytest.mark.parametrize('arm',['candidate','control'])
def test_full_native_inference_loop_keeps_all_windows_and_validates_each_forward(monkeypatch,arm):
    c=context();R=c.runtime;native=c.source('runtime');model=c.model.build_model(arm,trim=False);calls=[]
    before=deepcopy(model.state_dict());rng=torch.get_rng_state().clone();amp=model.mod.use_amp
    def compact(batch,particles):
        calls.append((batch,particles))
        return c.source('fixtures').batch(1 if batch==1 else 2,7)
    monkeypatch.setattr(native,'fixed_batch',compact)
    monkeypatch.setattr(R,'STOP',False);monkeypatch.setattr(R,'DEADLINE',float('inf'))
    result=c.benchmark.inference(model,torch.device('cpu'))
    assert calls==[(256,128),(1,128),(512,128)]
    spec={'linear_inventories':{arm:c.precision.inventory(model)}};E=c.port('evidence')
    for name,warm,steps in (('throughput',10,20),('latency',10,100),('full_validation',1,3)):
        value=result[name];row=value['precision']
        assert (value['warmup'],value['steps'],value['particles'])==(warm,steps,128)
        assert row['passed'] and row['forward_calls']==steps and len(row['forward_evidence'])==steps
        E.precision(row,'torch.float32',arm,spec,forwards=steps)
        with pytest.raises(ValueError,match='Complete measured forward'):
            E.precision(row,'torch.float32',arm,spec,forwards=steps-1)
        assert len(json.dumps(row))<2*2**20
        assert value['memory_phase']['passed'] and value['memory_phase']['scope']=='root_only'
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    assert torch.equal(rng,torch.get_rng_state()) and model.mod.use_amp is amp
    assert all(p.grad is None for p in model.parameters())
    # Compact tensors exercise the real loop/validators; this is no N128 CUDA
    # throughput, allocator or production-admission claim.


@pytest.mark.parametrize('batch,particles',[(1,7),(1,128),(2,128)])
def test_real_batch_one_and_capacity_shapes_keep_per_forward_precision(batch,particles):
    c=context();model=c.model.build_model(trim=False).eval()
    xs,_=c.runtime.tensors(c.source('fixtures').batch(batch,particles),torch.device('cpu'))
    with torch.no_grad():expected=model(*xs)
    with torch.no_grad(),c.precision.audit_precision(model) as row:
        first=model(*xs);second=model(*xs)
    assert row['forward_calls']==2 and row['passed']
    assert torch.equal(first,expected) and torch.equal(second,expected)
    c.precision.validate(row,'torch.float32',candidate=True,inventory=c.precision.inventory(model),forwards=2)


def test_observed_forward_ledger_has_a_fixed_bound(monkeypatch):
    c=context();P=c.source('precision');model=c.model.build_model(trim=False).eval();xs=inputs(c)
    monkeypatch.setattr(P,'MAX_FORWARDS',2)
    with pytest.raises(ValueError,match='bounded window'):
        with torch.no_grad(),c.precision.audit_precision(model):
            model(*xs);model(*xs);model(*xs)


def test_audit_does_not_change_no_grad_results_rng_parameters_or_hooks():
    c=context();model=c.model.build_model(trim=False).eval();xs=inputs(c)
    before=deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    hooks=[(m,len(m._forward_pre_hooks),len(m._forward_hooks)) for m in model.modules()]
    with torch.no_grad():expected=model(*xs)
    with torch.no_grad(),c.precision.audit_precision(model):actual=model(*xs)
    assert torch.equal(expected,actual) and torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    assert all(len(m._forward_pre_hooks)==pre and len(m._forward_hooks)==post for m,pre,post in hooks)


def test_profile_precheck_runs_on_the_root_helper_thread_and_cpu_cannot_claim_cuda():
    c=context();R=c.runtime;outer=threading.get_ident();calls=[]
    # The real root_call uses the caller for world=1. Run its action in a
    # helper explicitly, mirroring the world=2 path without fake GPU claims.
    def helper(action,rank,world):
        from concurrent.futures import ThreadPoolExecutor
        def recorded():calls.append(threading.get_ident());return action()
        with ThreadPoolExecutor(max_workers=1) as pool:return pool.submit(recorded).result()
    from unittest.mock import patch
    with patch.object(R,'root_call',side_effect=helper):row=c.benchmark.profile(torch.device('cpu'),0,1)
    proof=row['inference_precision_precheck']
    assert calls and all(t!=outer for t in calls) and proof['forwards']==2 and proof['precision']['forward_calls']==2
    spec={'linear_inventories':{'candidate':c.precision.inventory(c.model.build_model())}}
    with pytest.raises(ValueError,match='Actual root helper-thread'):
        c.port('evidence').validate_inference_precheck([dict(row,rank=i) for i in (0,1)],spec)


@pytest.mark.parametrize('fault',[None,'missing','scope','world','device','population','calls','peer'])
def test_admission_requires_complete_identical_root_precheck(repeated_row,fault):
    row,inventory=repeated_row;row=deepcopy(row)
    # CUDA is a synthetic metadata label here, used only to exercise this
    # validator; no allocation/full benchmark or hardware proof is supplied.
    proof=dict(passed=True,scope='rank0_helper_thread',world_size=2,device_type='cuda',
        events=4,particles=17,forwards=2,precision=row)
    rows=[dict(rank=i,inference_precision_precheck=deepcopy(proof)) for i in (0,1)]
    if fault=='missing':rows[0].pop('inference_precision_precheck')
    elif fault=='scope':rows[0]['inference_precision_precheck']['scope']='ordinary_forward'
    elif fault=='world':rows[0]['inference_precision_precheck']['world_size']=1
    elif fault=='device':rows[0]['inference_precision_precheck']['device_type']='cpu'
    elif fault=='population':rows[0]['inference_precision_precheck']['events']=8
    elif fault=='calls':rows[0]['inference_precision_precheck']['forwards']=1
    elif fault=='peer':rows[1]['inference_precision_precheck']['precision']['phase_context_mismatches']['fixture']=1
    E=context().port('evidence');spec={'linear_inventories':{'candidate':inventory}}
    if fault is None:E.validate_inference_precheck(rows,spec)
    else:
        with pytest.raises(ValueError):E.validate_inference_precheck(rows,spec)
