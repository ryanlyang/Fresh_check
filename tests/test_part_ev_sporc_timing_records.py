"""Actual local CE/optimizer timing loop, not distributed admission evidence."""
import importlib
from types import SimpleNamespace
import pytest
import torch
from part_ev_scalar_vector.model import ScalarVectorTransformer
from part_ev_particle_field.model import ParticleFieldTransformer
from part_ev_fullscale.optimizer import build_optimizer

torch.set_num_threads(2)


@pytest.mark.parametrize('family',['scalar_vector','relational_template','particle_field'])
def test_timing_loop_accepts_the_runtime_attempt_once_and_keeps_every_attempt(family):
    package=importlib.import_module('part_ev_'+family+'_sporc.context');ctx=package.Context()
    device=torch.device('cpu');R=ctx.runtime
    if family in ('scalar_vector','particle_field'):
        base=(ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=2,trim=False) if family=='scalar_vector'
            else ParticleFieldTransformer(width=8,channels=4,rank=2,eta_modes=3,phi_frequencies=2,depth=2,trim=False))
        opt=build_optimizer(base,ctx.config.recipe());scaler=torch.amp.GradScaler('cpu',enabled=False)
    else:base,_,opt,scaler=R.fresh('candidate',device,1,trim=False)
    raw=R.fixed_batch(256,3)
    row=ctx.benchmark.measure(base,base,opt,scaler,lambda i:raw,device,0,1,warmup=1,steps=2,windows=[1,1],audit=False)
    assert [r['attempt'] for r in row['warmup_history']]==[1]
    assert [r['attempt'] for r in row['attempts']]==[2,3]
    assert all(r['skipped']==0 for r in row['warmup_history']+row['attempts'])
    assert row['measured_initial_lookahead']==1 and row['final_lookahead']==opt.step_counter==3
    assert row['measured_steps']==2 and [w['steps'] for w in row['windows']]==[1,1]
    assert all('precision' not in r and 'diagnostics' not in r for r in row['attempts'])
    # World 1 is intentionally local: this cannot masquerade as a global-512 proof.
    assert all(r['exposure_counts']=={'jets':256} for r in row['attempts'])


@pytest.mark.parametrize('family',['scalar_vector','relational_template','particle_field'])
@pytest.mark.parametrize('clock',[None,0,2,True])
def test_timing_loop_rejects_missing_or_contradictory_attempts(monkeypatch,family,clock):
    ctx=importlib.import_module('part_ev_'+family+'_sporc.context').Context();R=ctx.runtime
    scaler=torch.amp.GradScaler('cpu',enabled=False);opt=SimpleNamespace(step_counter=0);base=object()
    monkeypatch.setattr(R,'step',lambda *a,**kw:dict(attempt=clock,precision=None,diagnostics=None))
    with pytest.raises(ValueError,match='clock disagrees'):
        ctx.benchmark.measure(base,base,opt,scaler,lambda i:R.fixed_batch(256,3),torch.device('cpu'),0,1,warmup=1,steps=1,windows=[1],audit=False)
