"""Local stream/lifecycle integration; generated ROOT, never independent data."""
from copy import deepcopy
import pytest
import torch
from part_ev_relational_template_sporc.context import Context
from part_ev_relational_template_sporc.benchmark import real_boundary
from part_ev_relational_template_sporc import memory_evidence as E
from part_ev_relational_template_sporc.config import recipe
from part_ev_relational_template_sporc.model import build_model
from part_ev_fullscale.optimizer import build_optimizer
from tests.test_part_ev_relational_template_benchmark import synthetic_root
from tests._sporc_memory_fixture import attach,phase

torch.set_num_threads(1)


def test_generated_root_both_loader_cursors_across_model_restart(synthetic_root,tmp_path,monkeypatch):
    ctx=Context();R=ctx.runtime
    native_tensors=R.tensors
    def three_constituents(raw,device):
        xs,y=native_tensors(raw,device)
        # The generated files contain exactly three constituents. Crop their
        # known padding for this CPU stream-state fixture; the actual A100
        # benchmark separately requires unchanged native maximum-shape inputs.
        assert all(bool(x[...,3:].eq(0).all()) for x in (xs[0],xs[2],xs[3]))
        return [x[...,:3] for x in xs],y
    monkeypatch.setattr(R,'tensors',three_constituents)
    row=real_boundary(ctx,dict(inventory=synthetic_root),tmp_path,torch.device('cpu'),0,1,audit_health=False)
    assert row['validation_boundary'] and row['validation_batches']==1 and row['exact_restore']
    assert row['validation_input_sha256']==row['reference_validation_input_sha256']
    assert row['first_input_sha256']==row['reference_input_sha256'] and row.get('max_tolerance_ratio',0)<=1
    assert row['world_size']==1 and row['health_compared'] is False  # No distributed/hardware claim.


@pytest.mark.parametrize('fault',['missing','rank','policy','decreased','peak','oom','validation','inference'])
def test_memory_controller_rejects_missing_or_erased_peaks(fault):
    model=dict(memory=[dict(rank=i,allocated=2**30,reserved=2*2**30) for i in (0,1)],
        validation={},inference={n:{} for n in ('throughput','latency','full_validation')})
    # Explicit allocator fixture for admission logic; it is never published as
    # CUDA evidence. Reuse generic phase records, adding this model's stresses.
    attach(model,'template','candidate')
    for trace in model['memory_trace']:
        index=next(i for i,p in enumerate(trace['phases']) if p['name']=='inference')
        trace['phases'][index:index]=[phase('pathological.'+k+'.train') for k in ('seam_tails','mixed_multiplicity','slack_extreme','near_symmetric')]
    E.validate(model,'relational_template','candidate',40*2**30)
    trace=model['memory_trace'][0];first=trace['phases'][0]
    if fault=='missing':trace['phases'].pop()
    if fault=='rank':trace['rank']=1
    if fault=='policy':trace['policy']['phase_peak_resets']=True
    if fault=='decreased':first['enter']['before']['peak_reserved']+=1
    if fault=='peak':first['finish']['peak_reserved']=37*2**30
    if fault=='oom':first['finish']['ooms']=1
    if fault=='validation':model['validation']['memory_phase'].pop()
    if fault=='inference':model['inference']['latency'].pop('memory_phase')
    with pytest.raises((ValueError,KeyError)):E.validate(model,'relational_template','candidate',40*2**30)


def test_actual_cpu_validation_uses_the_same_phase_boundary_and_full_batch():
    ctx=Context();R=ctx.runtime
    # The full native model keeps this a local lifecycle test, with the same 512-event
    # validation operation. Complete deployed topology is checked elsewhere.
    base=build_model(trim=False)
    row=ctx.engine.validate(base,iter([R.fixed_batch(512,3)]),torch.device('cpu'),0,1,512)
    assert row['events']==512 and row['exposure_counts']=={'jets':512}
    p=row['memory_phase'][0]
    assert p['passed'] and p['enter']['gradients_cleared'] and p['leave']['gradients_cleared']
    assert row['seconds']>=p['seconds']>=p['enter']['seconds']+p['leave']['seconds']
    with pytest.raises(ValueError):E.phase({k:v for k,v in p.items() if k!='rank'},40*2**30,name='validation')


def test_actual_cpu_populated_checkpoint_io_repeats_writes_and_loads_three_times(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from part_ev_relational_template.runtime import parameter_digest
    ctx=Context();R=ctx.runtime
    base=ParticleFieldTransformer(width=8,channels=4,rank=2,eta_modes=3,phi_frequencies=2,depth=2,trim=False)
    opt=build_optimizer(base,recipe());scaler=torch.amp.GradScaler('cpu',enabled=False)
    xs,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    row=R.step(base,base,opt,scaler,xs,y,0,1,amp=False)
    assert row['skipped']==0
    state=ctx.engine.initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,exposure_train={'jets':4})
    loaders={k:SimpleNamespace(generator=torch.Generator().manual_seed(101)) for k in ('train','val')}
    monkeypatch.setattr(ctx.protocol,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(ctx.protocol,'check_storage',lambda *a,**kw:None)
    before=parameter_digest(base)
    io=ctx.benchmark.io_probe(base,opt,scaler,state,loaders,tmp_path,torch.device('cpu'),0,1)
    for key,samples in [('restart_seconds','restart_write_samples'),('load_seconds','restart_load_samples'),
            ('weights_seconds','weight_write_samples'),('weights_load_seconds','weight_load_samples'),
            ('restart_bytes','restart_byte_samples'),('weights_bytes','weight_byte_samples')]:
        assert len(io[samples])==3 and all(v>0 for v in io[samples]) and io[key]==max(io[samples])
    assert io['exact_complete_roundtrip'] and parameter_digest(base)==before
    assert len(list((tmp_path/'probes/io/restart').glob('*.pt')))==2


@pytest.mark.parametrize('stopped',[False,True])
def test_isolated_cpu_metric_reducer_uses_only_sporc_stop_state(monkeypatch,stopped):
    from part_ev_relational_template import runtime as original_runtime
    from part_ev_relational_template_sporc.benchmark import metric_probe
    ctx=Context();ctx.runtime.STOP=stopped
    monkeypatch.setattr(original_runtime,'STOP',not stopped)
    if stopped:
        with pytest.raises(TimeoutError,match='SPORC metric probe stopped'):metric_probe(ctx,events=10000)
    else:
        row=metric_probe(ctx,events=10000)
        assert row['passed'] and row['isolated_cpu_process'] and row['events']==10000 and row['seconds']>0
