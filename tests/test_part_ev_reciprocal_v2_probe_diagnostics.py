"""Thread-aware observation and adopted v2 core qualification, unchanged bounds."""
import copy
import threading
import pytest
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
from part_ev_fullscale.checkpoint import seed_everything
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_reciprocal_refinement import precision as original, runtime as R
from part_ev_reciprocal_refinement.restart import compare as exact_compare
from part_ev_reciprocal_refinement_v2 import core_probe as CP,verification as V,precision as P,probe_runtime as PR
from part_ev_reciprocal_refinement_v2.model import build_model,nonzero_clone
from part_ev_reciprocal_refinement_v2.diagnostic import all_checks


def test_worker_thread_does_not_relabel_backward_as_forward():
    torch.set_num_threads(2);model=torch.nn.Sequential(torch.nn.Linear(3,4));x=torch.randn(2,3)
    errors=[]
    with P.audit_precision(model) as row:
        y=model(x);loss=y.square().sum();modes=_get_current_dispatch_mode_stack()
        def worker():
            try:
                assert original.PHASE.get()=='forward'  # parent ContextVar was not propagated
                with modes[-2],modes[-1]:loss.backward()
            except BaseException as error:errors.append(error)
        with original.backward_phase():
            thread=threading.Thread(target=worker);thread.start();thread.join(timeout=30)
            assert not thread.is_alive()
    assert not errors,errors
    assert row['passed'] and row['backward_boundary_thread']!=row['forward_thread']
    assert row['phase_context_mismatches'].get('backward:context=forward',0)>0
    assert any(k.startswith('backward:') and '.mm.' in k for k in row['functional'])
    original.validate(row,'torch.float32',candidate=False,inventory=original.linear_inventory(model),backward=True)


def test_all_six_recomputations_and_unchanged_precision_rejections():
    torch.set_num_threads(2);model=nonzero_clone(build_model(trim=False),618).train()
    xs=V.values(V.base.fixtures.batch(2,65),torch.device('cpu'))
    with P.audit_precision(model,expected_dtype=torch.float16) as row:
        with V.precision(model,torch.device('cpu'),'fp16'):out=model(*xs)
        with original.backward_phase():(out.float().square().sum()*256).backward()
    inventory=original.linear_inventory(model)
    P.validate(row,'torch.float16',inventory=inventory,backward=True)
    for phase in ('forward','backward'):
        for scope in ('projection','return','direction_analysis','direction_return'):
            keys=[k for k in row['functional'] if k.startswith(phase+':refinement.'+scope+':')
                and any(op in k for op in ('aten.mm.','aten.addmm.','aten.bmm.'))]
            assert sum(row['functional'][k] for k in keys)==6
            for kind in ('missing','duplicate','wrong_dtype'):
                bad=copy.deepcopy(row)
                if kind=='missing':bad['functional'][keys[0]]-=1
                elif kind=='duplicate':bad['functional'][keys[0]]+=6
                else:
                    value=bad['functional'].pop(keys[0]);bad['functional'][keys[0].rsplit(':',1)[0]+':torch.float32']=value
                with pytest.raises(ValueError):P.validate(bad,'torch.float16',inventory=inventory,backward=True)


def test_failed_audit_retains_raw_observations_and_removes_hooks():
    model=torch.nn.Sequential(torch.nn.Linear(3,4));row=None
    with pytest.raises(ValueError) as error:
        with P.audit_precision(model,expected_dtype=torch.float16) as row:model(torch.ones(2,3))
    assert error.value.precision_evidence is row and row['passed'] is False
    assert row['observed_activations'] and row['functional']
    assert not model._forward_hooks and not model[0]._forward_hooks


def test_observer_only_step_change_matches_original_populated_ranger_and_rng():
    torch.set_num_threads(2);seed_everything(101)
    model=nonzero_clone(build_model(trim=False),618);other=copy.deepcopy(model)
    a=build_optimizer(model,V.recipe());b=build_optimizer(other,V.recipe())
    sa=torch.amp.GradScaler('cpu',enabled=False);sb=torch.amp.GradScaler('cpu',enabled=False)
    xs,y=R.tensors(V.base.fixtures.learning_batch(),torch.device('cpu'))
    for i in range(7):  # includes the populated Lookahead boundary at call six
        rng=torch.get_rng_state().clone()
        left=R.step(model,a,sa,xs,y,i,audit=i==0,amp=False);after=torch.get_rng_state().clone()
        torch.set_rng_state(rng);right=PR.step(other,b,sb,xs,y,i,audit=i==0,amp=False)
        assert torch.equal(after,torch.get_rng_state())
        exact_compare(model.state_dict(),other.state_dict(),exact=True)
        exact_compare(a.state_dict(),b.state_dict(),exact=True);exact_compare(sa.state_dict(),sb.state_dict(),exact=True)
        exact_compare(V.gradients(model),V.gradients(other),exact=True)
        exact_compare({k:v for k,v in left.items() if k!='precision'},
            {k:v for k,v in right.items() if k!='precision'},exact=True)
    assert right['lookahead']==1 and a.state_dict()['inner']['state']


@pytest.mark.parametrize('case',[(2,2409,0.),(3,2409,.001),(3,2409,.01),(128,4291,1000.)])
def test_adopted_core_keeps_every_leaf_and_original_units(case):
    torch.set_num_threads(2);raw=CP.run_case(case,torch.device('cpu'))
    assert all_checks(CP.comparisons(raw))
    # The legacy force/output/gradient comparisons themselves still pass on
    # these original-unit arrays; no new error bound substitutes for them.
    CP.FB.check_result(raw['roles'])
    for change in ('scale','gradient','missing','nonfinite','truncated_force','wrong_leaf_shape'):
        bad=copy.deepcopy(raw);role=bad['roles']['analytic_amp']
        if change=='scale':bad['loss_scale']=1.
        elif change=='gradient':
            value=role['gradients'][0].view(-1)
            value[0]=torch.nextafter(value[0],torch.full_like(value[0],float('inf')))
        elif change=='missing':role['gradients'].pop()
        elif change=='truncated_force':role['force']=role['force'][:1]
        elif change=='wrong_leaf_shape':role['scaled_gradients'][3]=role['scaled_gradients'][3].reshape(-1)
        else:role['scaled_gradients'][0].view(-1)[0]=float('inf')
        try:checks=CP.comparisons(bad)
        except ValueError:continue
        assert not all_checks(checks)


def test_scalar_oracle_internal_grad_runs_outside_autocast(monkeypatch):
    xs,valid=CP.FB.operands((3,2409,.01),torch.device('cpu'))
    original_grad=torch.autograd.grad;observed=[]
    def grad(*args,**kwargs):
        observed.append(torch.is_autocast_enabled('cpu'));return original_grad(*args,**kwargs)
    monkeypatch.setattr(torch.autograd,'grad',grad)
    with torch.autocast('cpu',dtype=torch.float16):CP.scalar_force(*xs[:3],valid,*xs[3:])
    assert observed==[False]


def test_independent_reconstruction_rejects_consistently_forged_green_arrays():
    torch.set_num_threads(2);raw=CP.run_case((3,2409,.01),torch.device('cpu'))
    assert all_checks(CP.reconstruct_case(raw))
    forged=copy.deepcopy(raw)
    for row in forged['roles'].values():
        for key in ('force','output'):row[key].zero_()
        for key in ('gradients','scaled_gradients'):
            for value in row[key]:value.zero_()
    # Mutual agreement and exact unscaling can be forged together. The scalar
    # program must be regenerated from deterministic operands to reject this.
    assert all_checks(CP.comparisons(forged))
    with pytest.raises(ValueError,match='independent scalar reconstruction'):CP.reconstruct_case(forged)
    wrong=copy.deepcopy(raw);wrong['policy']=CP.QUALIFICATION['predecessor']
    with pytest.raises(ValueError,match='adopted v2 core'):CP.reconstruct_case(wrong)


def bank_row(records):
    return dict(policy=CP.POLICY,qualification_policy=copy.deepcopy(CP.QUALIFICATION),loss_scale=CP.LOSS_SCALE,
        case_count=80,cases=records,dtype='torch.float16',device='cuda',passed=True,
        replaces_original_gate=True,authorizes_training=False)


def test_bank_requires_complete_cases_and_adopted_metadata_before_loading(tmp_path):
    records=[dict(case=list(case),raw={},passed=True) for case in CP.cases()]
    good=bank_row(records)
    for change in ('truncated','duplicate','reordered','policy','scale','cpu','legacy','qualification','count'):
        row=copy.deepcopy(good)
        if change=='truncated':row['cases'].pop()
        elif change=='duplicate':row['cases'][-1]=copy.deepcopy(row['cases'][0])
        elif change=='reordered':row['cases'].reverse()
        elif change=='policy':row['policy']=CP.QUALIFICATION['predecessor']
        elif change=='scale':row['loss_scale']=1.
        elif change=='cpu':row['device']='cpu'
        elif change=='legacy':row['replaces_original_gate']=False
        elif change=='count':row['case_count']=79
        else:row['qualification_policy']['cases'].pop()
        with pytest.raises(ValueError):CP.reconstruct_bank(row,tmp_path)


def test_bank_authenticates_packet_bytes_and_case_identity(tmp_path):
    from part_ev_reciprocal_refinement_v2 import protocol
    raw=CP.run_case(CP.cases()[0],torch.device('cpu'));ref=protocol.save(tmp_path,'core.pt',raw)
    records=[dict(case=list(case),raw=ref,passed=True) for case in CP.cases()]
    # Reusing a valid first packet for a different case cannot satisfy the bank.
    with pytest.raises(ValueError,match='case identity changed'):CP.reconstruct_bank(bank_row(records),tmp_path)
    with (tmp_path/ref['file']).open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='Changed raw tensor packet'):CP.reconstruct_bank(bank_row(records),tmp_path)
