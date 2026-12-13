"""Actual CPU operators/state; these tests never create A100 admission evidence."""
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from part_ev_relational_template_sporc.context import Context
from part_ev_relational_template_sporc import model as M,verification as V,evidence as E,protocol as P
from part_ev_relational_template_sporc.config import recipe,SCIENCE,COUNTS
from part_ev_relational_template.config import recipe as original_recipe
from part_ev_relational_template.runtime import parameter_digest

torch.set_num_threads(1)


def test_exact_architecture_and_locked_optimization_with_declared_platform_adaptation():
    from part_ev_relational_template.model import build_model
    candidate=M.build_model();original=build_model()
    assert parameter_digest(candidate)==parameter_digest(original)
    assert sum(p.numel() for p in candidate.parameters())==COUNTS['candidate']==2358233
    assert any(isinstance(m,torch.nn.SyncBatchNorm) for m in candidate.modules())
    assert all(isinstance(m,torch.nn.SyncBatchNorm) for m in candidate.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
    assert any(isinstance(m,torch.nn.SyncBatchNorm) for m in M.build_model('control').modules())
    actual=recipe();native=original_recipe()
    allowed={'workers_per_rank','ddp_batchnorm','ddp_trimming','ddp_schedule_adaptation','validation_stream','startup_rng'}
    assert {k:v for k,v in actual.items() if k not in allowed}=={k:v for k,v in native.items() if k not in allowed}
    assert actual['global_batch_size']==512 and actual['total_steps']==1000000
    assert SCIENCE['cross_platform_checkpoint_transfer'] is False


@pytest.fixture(scope='module')
def learned():
    ctx=Context();base,model,opt,scaler,proof=V.learning(ctx,torch.device('cpu'),0,1)
    return ctx,base,model,opt,scaler,proof


def test_real_cpu_ce_ranger_learning_and_all_parameter_routes(learned):
    *_,proof=learned
    assert proof['successful_updates']==16 and proof['world_size']==1
    assert len(proof['active_parameters'])==309
    assert {n for n in proof['active_parameters'] if n.startswith('mod.relational_template.') or '.state.' in n}<=set(proof['changed_parameters'])
    assert proof['final_loss_mean']<proof['initial_loss_mean']
    assert all(r['exposure_counts']=={'jets':20} for r in proof['history'])


def test_real_populated_cpu_full_state_four_trial_continuation(learned,tmp_path):
    ctx,base,model,opt,scaler,proof=learned
    result=V.continuation(ctx,base,model,opt,scaler,proof,torch.device('cpu'),0,1,tmp_path)
    assert result['updates']==12 and len(result['trials'])==4
    assert all(t['exact_restore'] and t.get('max_tolerance_ratio',0)<=1 for t in result['trials'])
    assert result['world_size']==1  # Explicitly not a distributed/A100 proof.


def test_real_cpu_scaler_overflow_preserves_moments_slow_weights_and_counters():
    row=V.failures(Context(),torch.device('cpu'),0,1)
    assert row['optimizer_exact'] and row['weights_exact'] and row['success_after']
    assert row['final_scale']==row['initial_scale']/2 and row['lookahead_after']==row['lookahead_before']


def test_snapshot_does_not_alias_live_nested_counters_and_private_rank_state():
    ctx=Context();base,_,opt,scaler=ctx.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
    state=ctx.engine.initial_state();auth={'probe':'local_cpu_only'}
    generators={k:torch.Generator().manual_seed(101).get_state() for k in ('train','val')}
    row=ctx.restart.snapshot(base,opt,scaler,state,auth,loader_generators=generators,world=1)
    state['exposure_train']['jets']=123;generators['train'].zero_()
    assert row['shared']['state']['exposure_train']==row['state']['exposure_train']=={'jets':0}
    assert row['rank_states'][0]['loader_generators']['train'].count_nonzero()>0
    assert ctx.restart.validate_payload(row,base,auth,world=1)
    # Controller envelope fixture only: two private CPU states, no fake GPU RNG.
    two=deepcopy(row);two['world_size']=2;two['rank_states'].append(deepcopy(two['rank_states'][0]))
    assert ctx.restart.validate_payload(two,base,auth,world=2)
    for key in ('rng','modes','scaler','loader_generators','last_health'):
        bad=deepcopy(two);bad['rank_states'][1].pop(key)
        with pytest.raises(ValueError):ctx.restart.validate_payload(bad,base,auth,world=2)
    bad=deepcopy(two);bad['rank_states'].pop()
    with pytest.raises(ValueError):ctx.restart.validate_payload(bad,base,auth,world=2)
    with pytest.raises(ValueError,match='coverage'):ctx.restart.compare(bad,two)
    with pytest.raises(ValueError):ctx.restart.validate_payload(row,base,{'probe':'other'},world=1)


def test_substantive_selection_transaction_completion_and_evaluation_negative_gates(tmp_path):
    from part_ev_relational_template_sporc.benchmark import software_probe
    row=software_probe(Context(),tmp_path)
    assert row['validation_selection_transaction'] and row['completion_idempotent']
    assert len(row['transaction_points'])==5 and len(row['completion_rejections'])==6
    assert len(row['evaluation_rejections'])==3 and row['duplicate_rejected'] and row['unknown_no_retry']


@pytest.mark.parametrize('missing',sorted(E.CHECKS))
def test_each_missing_distributed_proof_family_blocks_admission(missing):
    row={k:{'fixture':'negative_missing_only'} for k in E.CHECKS};row.pop(missing)
    with pytest.raises(ValueError,match='Complete SPORC'):E.validate_checks(row,{})


def test_cpu_proof_and_saved_green_summary_cannot_authorize_production(tmp_path,monkeypatch):
    names=M.inventory(M.build_model())
    row={k:{} for k in E.CHECKS};row['independent']=[{'rank':i,'device':'CPU local fixture'} for i in (0,1)]
    with pytest.raises(ValueError,match='Actual local A100'):E.validate_checks(row,{'model_inventories':{'candidate':names,'control':M.inventory(M.build_model('control'))}})
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,complete=True)))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(P,'load',lambda *a,**kw:{})
    with pytest.raises(FileNotFoundError):P.production_spec(tmp_path)
    assert P.review(tmp_path)['passed'] is False
    for evidence in ({},dict(complete=True,content_hash='fake')):assert not E.summarize(evidence,{},{} )['passed']


def test_replay_stops_coherently_without_model_updates():
    ctx=Context();seen=[]
    def stream():
        for i in range(205):seen.append(i);yield i
    ctx.runtime.replay(iter(stream()),205,torch.device('cpu'),0,1)
    assert seen==list(range(205))
    ctx.runtime.STOP=True
    with pytest.raises(SystemExit) as error:ctx.runtime.replay(iter(stream()),1,torch.device('cpu'),0,1)
    assert error.value.code==75 and len(seen)==205


def test_replay_and_observed_lost_tail_reported_separately(tmp_path,monkeypatch):
    from part_ev_relational_template_sporc.engine import continuation_record
    ctx=Context();state=ctx.engine.initial_state()
    state.update(step=20000,train_batches_consumed=20000,validation_batches_consumed=2500)
    spec=dict(content_hash='a'*64);monkeypatch.setenv('SLURM_JOB_ID','123')
    (tmp_path/'logs').mkdir();(tmp_path/'logs/evrelational_sporc_train_122.out').write_text('{"stage":"training","step":20500}\n')
    continuation_record(tmp_path,state,spec);continuation_record(tmp_path,state,spec,replay_seconds=3.)
    row=P.checked(P.run_directory(tmp_path)/'continuations.json')['sessions'][0]
    assert row['observed_uncommitted_attempts_lower_bound']==500 and row['exact_uncommitted_attempts'] is None
    assert row['train_batches_replayed']==20000 and row['validation_batches_replayed']==2500 and row['replay_seconds']==3.
