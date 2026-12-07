import pytest
import torch
from part_ev_shower_grammar import runtime as R
from part_ev_shower_grammar.precision import audit_precision,validate,SENSITIVE
from part_ev_shower_grammar.model import build_model

torch.set_num_threads(2)

@pytest.mark.parametrize('arm',['control','grammar'])
def test_complete_actual_linear_and_direct_contraction_observations(arm):
    model,opt,scaler=R.fresh(arm,torch.device('cpu'),trim=False)
    values,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    record=R.step(model,opt,scaler,values,y,0,audit=True,amp=False)['precision']
    expected={n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))}
    assert set(record['observed_activations'])==expected
    assert len([n for n in expected if n.endswith('.out_proj')])==10
    if arm=='grammar':assert record['sensitive']=={k:['torch.float32'] for k in SENSITIVE}
    validate(record,'torch.float32',candidate=arm=='grammar')


def test_actual_validation_observes_all_blocks_and_no_precision_leak():
    model=build_model(trim=False).eval();values,_=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    with torch.no_grad(),audit_precision(model,expected_dtype=torch.float32) as row:model(*values)
    assert row['passed'] and len(row['observed_activations'])==len([m for m in model.modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))])
    assert set(row['sensitive'])==SENSITIVE
    assert model.mod.use_amp is False


def test_accounted_overflow_on_diagnostic_boundary_is_json_safe():
    import json
    model,opt,_=R.fresh('grammar',torch.device('cpu'),trim=False)
    scaler=torch.amp.GradScaler('cpu',enabled=True)
    parameter=model.mod.shower_grammar.output.weight
    hook=parameter.register_hook(lambda g:torch.full_like(g,float('inf')))
    values,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    try:result=R.step(model,opt,scaler,values,y,999,amp=False)
    finally:hook.remove()
    assert result['skipped']==1 and opt.step_counter==0
    assert any(v is None for v in result['diagnostics']['gradient_norms'].values())
    json.dumps(result,allow_nan=False)


@pytest.fixture(scope='module',autouse=True)
def explicit_local_diagnostic_backend():
    from part_ev_shower_grammar.backend import ACTIVE_BACKEND,OracleBackend
    token=ACTIVE_BACKEND.set(OracleBackend())
    yield
    ACTIVE_BACKEND.reset(token)
