"""Real CPU inference on reduced synthetic inputs; never GPU/capacity evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_particle_field_stem_classifier import benchmark as B,evidence as E,precision as P,runtime as R
from part_ev_particle_field_stem_classifier.model import build_model

torch.set_num_threads(2)


def test_two_forwards_in_one_record_reproduce_the_reported_strict_failure():
    model=build_model(trim=False,checkpointed=False).eval()
    xs,_=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    with pytest.raises(ValueError,match='Exactly one actual GEMM'):
        with torch.no_grad(),P.audit_precision(model,expected_dtype=torch.float32) as row:
            model(*xs);model(*xs)
    assert len(row['linear_gemms']['forward'])==77
    assert all(list(v.values())==[2] for v in row['linear_gemms']['forward'].values())


@pytest.fixture(scope='module',params=['candidate','control'])
def measured(request):
    arm=request.param;model=build_model(arm,trim=False,checkpointed=False).eval()
    before=R.parameter_digest(model);rng=torch.get_rng_state().clone();requests=[];calls=[]
    small=R.fixed_batch(2,3)
    spec={'linear_inventories':{arm:sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))}}
    def reduced(batch,particles):
        requests.append((batch,particles));return small
    handle=model.register_forward_hook(lambda *a:calls.append(None))
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(R,'fixed_batch',reduced)
            rows=B.inference(model,torch.device('cpu'))
    finally:handle.remove()
    assert requests==[(256,128),(1,128),(512,128)]
    assert len(calls)==(10+20)+(10+100)+(1+3)
    assert R.parameter_digest(model)==before and torch.equal(torch.get_rng_state(),rng)
    assert all(v.grad is None for v in model.parameters())
    return arm,rows,spec


def test_every_measured_inference_forward_has_a_complete_strict_proof(measured):
    arm,rows,spec=measured
    assert set(rows)=={'throughput','latency','full_validation'}
    for key,batch,warm,steps in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]:
        row=rows[key]
        E.validate_inference(row,batch=batch,warmup=warm,steps=steps,arm=arm,spec=spec)
        assert row['precision_schema']==P.INFERENCE_PROOF_SCHEMA
        assert len(row['precision_trials'])==steps
        assert row['precision']==row['precision_trials'][0]['precision']
        if arm=='candidate':
            for trial in row['precision_trials']:
                named=trial['precision']['linear_gemms']['forward']
                assert len(named)==77 and all(list(v.values())==[1] for v in named.values())
                # These are deliberately reduced CPU inputs; no full-shape or
                # scheduler authority is inferred from the timing-policy labels.
                assert trial['precision']['shapes']['forward']['basis']==[[2,3,8,33]]


@pytest.mark.parametrize('fault',['missing_schema','old_schema','missing_trials','short','extra','order','duplicate_index','boolean_index','bad_last','missing_last_map','forged_representative','changed_steps'])
def test_missing_or_forged_trial_cannot_be_hidden_by_a_green_first_record(measured,fault):
    arm,rows,spec=measured;row=deepcopy(rows['throughput'])
    if fault=='missing_schema':row.pop('precision_schema')
    elif fault=='old_schema':row['precision_schema']='aggregate_many_forwards'
    elif fault=='missing_trials':row.pop('precision_trials')
    elif fault=='short':row['precision_trials'].pop()
    elif fault=='extra':row['precision_trials'].append(deepcopy(row['precision_trials'][-1]))
    elif fault=='order':row['precision_trials'].reverse()
    elif fault=='duplicate_index':row['precision_trials'][-1]['step']=1
    elif fault=='boolean_index':row['precision_trials'][0]['step']=True
    elif fault=='bad_last':row['precision_trials'][-1]['precision']['passed']=False
    elif fault=='missing_last_map':row['precision_trials'][-1]['precision']['observed_activations']['forward'].pop(next(iter(row['precision_trials'][-1]['precision']['observed_activations']['forward'])))
    elif fault=='forged_representative':row['precision']=dict(row['precision'],passed=False)
    else:row['steps']=19
    with pytest.raises(ValueError):E.validate_inference(row,batch=256,warmup=10,steps=20,arm=arm,spec=spec)


def test_multiple_gemms_remain_forbidden_in_an_individual_inference_trial(measured):
    arm,rows,spec=measured
    if arm!='candidate':return
    row=deepcopy(rows['throughput'])
    named=row['precision_trials'][-1]['precision']['linear_gemms']['forward']['classifier2']
    named[next(iter(named))]=2
    with pytest.raises(ValueError,match='Exactly one actual GEMM'):
        E.validate_inference(row,batch=256,warmup=10,steps=20,arm=arm,spec=spec)
