"""Instrumentation regressions; CPU evidence does not claim CUDA qualification."""
from contextvars import Context
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from part_ev_reciprocal_v2_fp32_sporc.context import context
from part_ev_reciprocal_v2_fp32_source.profiler import ProfiledFP32CoreMacro
from part_ev_reciprocal_fp32_core.intervention import FP32CoreMacro
from part_ev_reciprocal_refinement.precision import PHASE


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def macro_run(cls,*,inherited=False,fail_recompute=False):
    model=cls(0).train()
    state=deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    g=torch.Generator().manual_seed(123)
    x=torch.randn(2,7,128,generator=g,requires_grad=True)
    anchor=torch.randn(2,7,128,generator=g,requires_grad=True)
    bias=torch.randn(2,8,7,7,generator=g,requires_grad=True)
    valid=torch.ones(2,7,dtype=torch.bool)
    original=model.pure;entries=[];labels=[]
    def isolated(*args,**kwargs):
        def call():
            backward=torch._C._current_autograd_node() is not None
            entries.append((backward,PHASE.get()))
            if fail_recompute and backward:
                previous=PHASE.get()
                try:
                    with patch('part_ev_reciprocal_refinement.refinement.two_steps',side_effect=RuntimeError('injected recompute failure')):
                        return original(*args,**kwargs)
                finally:assert PHASE.get()==previous
            return original(*args,**kwargs)
        # Reproduce a worker with no inherited ContextVars on real checkpoint
        # backward; autograd's current-node identity survives Context().run.
        return call() if inherited else Context().run(call)
    model.pure=isolated
    before=PHASE.get()
    record_function=torch.profiler.record_function
    def record(name,*args,**kwargs):
        if name=='refinement.recompute':labels.append(torch._C._current_autograd_node() is not None)
        return record_function(name,*args,**kwargs)
    try:
        with patch('torch.profiler.record_function',side_effect=record),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            out=model(x,anchor,bias,valid)
            assert not labels,'Ordinary forward was mislabeled as recomputation'
            token=PHASE.set('backward') if inherited else None
            try:
                if fail_recompute:
                    with pytest.raises(RuntimeError,match='injected recompute failure'):out.square().sum().backward()
                    assert PHASE.get()==('backward' if inherited else before)
                    return
                grads=torch.autograd.grad(out.square().sum(),(*model.parameters(),x,anchor,bias))
            finally:
                if token is not None:PHASE.reset(token)
        counts={r.key:r.count for r in prof.key_averages()}
        assert PHASE.get()==before and torch.equal(rng,torch.get_rng_state())
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in state.items())
        return out.detach(),grads,counts,entries,labels
    finally:assert PHASE.get()==before


@pytest.mark.parametrize('inherited',[False,True])
def test_real_checkpoint_recompute_uses_engine_phase_without_changing_math_rng_or_forward_labels(inherited):
    old=macro_run(FP32CoreMacro,inherited=inherited)
    new=macro_run(ProfiledFP32CoreMacro,inherited=inherited)
    assert torch.equal(old[0],new[0])
    assert all(torch.equal(a,b) for a,b in zip(old[1],new[1]))
    assert new[2]['refinement.recompute']==1
    assert old[2].get('refinement.recompute',0)==int(inherited)
    assert any(backward for backward,phase in new[3])
    if not inherited:assert all(phase=='forward' for backward,phase in new[3])
    assert new[4]==[True]


def test_recompute_exception_restores_phase_context():
    macro_run(ProfiledFP32CoreMacro,fail_recompute=True)


def test_profile_missing_labels_expose_partial_scope_evidence(monkeypatch):
    c=context();required=c.C.PROFILE_SCOPES;missing='refinement.recompute'
    monkeypatch.setattr(c.C,'PROFILE_SCOPES',required|{'nonexistent.required.scope'})
    with pytest.raises(ValueError,match='nonexistent.required.scope') as error:
        c.benchmark.profile(torch.device('cpu'),0,1)
    row=error.value.profile_evidence
    assert row['passed'] is False and row['missing_scopes']==['nonexistent.required.scope']
    assert set(row['stages'])==required and row['stages'][missing]['calls']==3
    assert row['required_scopes']==sorted(required|{'nonexistent.required.scope'})


def test_benchmark_profiles_first_and_retains_both_rank_failure_rows(tmp_path,monkeypatch):
    c=context();B=c.port('benchmark');P=c.protocol;R=c.runtime;stages=[]
    class Sampler:
        def start(self):return self
        def stop(self):return {}
    def incomplete(*args):
        error=ValueError('missing test scope')
        error.profile_evidence=dict(rank=0,world_size=2,passed=False,stages={},missing_scopes=['refinement.recompute'])
        raise error
    monkeypatch.setenv('SLURM_JOB_ID','fixture')
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda *_:None)
    monkeypatch.setattr(R,'DEADLINE',float('inf'))
    monkeypatch.setattr(R,'root_call',lambda f,*_:f())
    monkeypatch.setattr(R,'all_call',lambda f,*_:f())
    def gather(row,*_):return [row,dict(row,rank=1)]
    monkeypatch.setattr(R,'gather',gather)
    monkeypatch.setattr(R,'log',lambda event,**row:stages.append(row['phase']))
    monkeypatch.setattr(P,'check_storage',lambda _:dict(required_bytes=1,available_bytes=2))
    monkeypatch.setattr(c.benchmark,'profile',incomplete)
    monkeypatch.setattr(c.verification,'independent',lambda *a,**k:pytest.fail('Expensive bank started before profiling'))
    spec={k:'fixture' for k in ('content_hash','source_sha256','science_sha256','data_contents_sha256')};spec['environment']={}
    with patch('part_ev_transformer_sporc.diagnostics.HostSampler',Sampler):
        with pytest.raises(ValueError,match='by rank'):
            B.run(tmp_path,spec,dict(content_hash='fixture'),torch.device('cpu'),0,2,{})
    row=P.checked(tmp_path/'benchmark.json')
    assert row['complete'] is False and row['models']=={} and stages==['storage_preflight','profile']
    assert [r['rank'] for r in row['checks']['profile']]==[0,1]
    assert all(r['missing_scopes']==['refinement.recompute'] for r in row['checks']['profile'])


def _profile_worker(rank,uri,root):
    from datetime import timedelta
    import torch.distributed as dist
    torch.set_num_threads(2)
    dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=120))
    try:
        c=context();row=c.benchmark.profile(torch.device('cpu'),rank,2)
        (Path(root)/f'profile_rank{rank}.json').write_text(json.dumps(row))
        # Exercise a real one-root precheck failure before the expensive bank.
        from contextlib import contextmanager
        original_audit=c.precision.audit_precision
        @contextmanager
        def broken_eval(model,**kwargs):
            if not model.training:raise ValueError('injected inference precheck failure')
            with original_audit(model,**kwargs) as value:yield value
        c.runtime.DEADLINE=float('inf')
        spec={k:'fixture' for k in ('content_hash','source_sha256','science_sha256','data_contents_sha256')};spec['environment']={}
        class Sampler:
            def start(self):return self
            def stop(self):return {}
        with patch.dict('os.environ',SLURM_JOB_ID='fixture'),patch.object(c.protocol,'check_storage',return_value={}),patch.object(torch.cuda,'reset_peak_memory_stats'),patch(
            'part_ev_transformer_sporc.diagnostics.HostSampler',Sampler),patch.object(c.precision,'audit_precision',broken_eval),patch.object(
            c.verification,'independent',side_effect=AssertionError('Independent bank must not start')):
            with pytest.raises(RuntimeError,match='injected inference precheck failure'):
                c.port('benchmark').run(Path(root)/'precheck_failed',spec,dict(content_hash='fixture'),torch.device('cpu'),rank,2,{})
        # Only rank one misses a required label. Exercise the actual run's
        # collectives and error publication, rather than two independent calls.
        if rank==1:c.C.PROFILE_SCOPES=c.C.PROFILE_SCOPES|{'nonexistent.required.scope'}
        c.runtime.DEADLINE=float('inf')
        spec={k:'fixture' for k in ('content_hash','source_sha256','science_sha256','data_contents_sha256')};spec['environment']={}
        class Sampler:
            def start(self):return self
            def stop(self):return {}
        with patch.dict('os.environ',SLURM_JOB_ID='fixture'),patch.object(c.protocol,'check_storage',return_value={}),patch.object(torch.cuda,'reset_peak_memory_stats'),patch(
            'part_ev_transformer_sporc.diagnostics.HostSampler',Sampler),patch.object(c.verification,'independent',
            side_effect=AssertionError('Independent bank must not start')):
            with pytest.raises(ValueError,match='nonexistent.required.scope'):
                c.port('benchmark').run(Path(root)/'failed',spec,dict(content_hash='fixture'),torch.device('cpu'),rank,2,{})
        (Path(root)/f'rejected_rank{rank}.json').write_text(json.dumps(dict(rejected=True)))
    finally:dist.destroy_process_group()


def test_actual_two_rank_ddp_profile_keeps_all_thirteen_scopes(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_profile_worker,args=((tmp_path/'store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
    rows=[json.loads((tmp_path/f'profile_rank{i}.json').read_text()) for i in (0,1)]
    assert all(r['passed'] and r['world_size']==2 and not r['missing_scopes']
        and set(r['stages'])==context().C.PROFILE_SCOPES for r in rows)
    assert all(r['stages']['refinement.recompute']['calls']==3 for r in rows)
    prechecks=[r['inference_precision_precheck'] for r in rows]
    assert prechecks[0]==prechecks[1] and prechecks[0]['precision']['forward_calls']==2
    assert prechecks[0]['scope']=='rank0_helper_thread' and prechecks[0]['world_size']==2
    stopped=context().protocol.checked(tmp_path/'precheck_failed/benchmark.json')
    assert not stopped['complete'] and stopped['models']=={} and not stopped['checks']
    assert 'injected inference precheck failure' in stopped['error']
    assert all((tmp_path/f'rejected_rank{i}.json').exists() for i in (0,1))
    failed=context().protocol.checked(tmp_path/'failed/benchmark.json')
    assert not failed['complete'] and set(failed['checks'])=={'profile'}
    assert failed['checks']['profile'][0]['missing_scopes']==[]
    assert failed['checks']['profile'][1]['missing_scopes']==['nonexistent.required.scope']
