"""Synthetic reducer envelopes only: no GPU evidence or production authority."""
from copy import deepcopy
import pytest
from tests.test_part_ev_relational_template_admission import synthetic_controller
from tests.test_part_ev_relational_template_sporc_admission import distributed_controller
from tests.test_part_ev_relational_compiled_scaling import rank_rows
from part_ev_relational_template_gh200 import evidence as E,protocol as P,config as C
from part_ev_relational_template_gh200.execution import POLICY


@pytest.fixture(scope='module')
def compiled_controller(distributed_controller):
    raw,spec,launch=deepcopy(distributed_controller)
    spec['policy']=C.POLICY
    launch.update(allocation_limit_hours=480,max_train_hours=480,single_training_allocation=True,production_walltime_minutes=28800)
    raw.pop('content_hash');raw['schema']=C.SCHEMA
    gpu=raw['runtime']['gpu'];gpu.update(name='SYNTHETIC GH200 METADATA NOT MEASURED',capability=[9,0])
    raw['runtime'].update(platform='tigris',resources=C.PLATFORM)
    raw['peers']=[dict(rank=i,hostname=f'fixture_distinct_node_{i}',gpu=gpu) for i in (0,1)]
    for proof in raw['checks']['independent']:
        proof['device']='SYNTHETIC GH200 METADATA NOT MEASURED'
        for p in proof['checks'].values():
            if p.get('execution')=='actual_A100_local':p['execution']='actual_GH200_local'
    rows=rank_rows(2);names=[p['name'] for p in spec['model_inventories']['candidate']]
    compiled=[]
    for i,row in enumerate(rows):
        for bank in (row['full_model_qualification'],row['gradients']['cases']):
            for p in bank:p['gradients']=dict(zip(names,p['gradients'].values()))
        execution=dict(policy=POLICY,backend_calls=100,compiled_outer_calls=8,audited_eager_outer_calls=16,
            compile_seconds=1.,cache_bytes=100,compiler=row['compiler'])
        compiled.append(dict(passed=True,rank=i,world_size=2,policy=POLICY,seconds=1.,optimizer_updates=0,
            sweep_qualification=row['sweep_qualification'],full_model_qualification=row['full_model_qualification'],
            gradients=row['gradients'],execution=execution))
    raw['checks']['compiler']=compiled
    raw['compiled_execution']=[p['execution'] for p in compiled]
    raw['checks']['compiled_profile']=[dict(passed=True,rank=i,world_size=2,local_batch=256,particles=128,
        backend_calls=64,graphs_before=2,graphs_after=2,operators=[dict(name='synthetic_fixture_not_measured',calls=1)]) for i in (0,1)]
    for arm,m in raw['models'].items():
        timings=[*m['training'],*m['stress']]
        if arm=='candidate':timings += [t for bank in m['pathological'] for t in bank.values()]
        for t in timings:
            t['compiled_execution']=dict(policy=POLICY,candidate=arm=='candidate',warmup_seconds=1.,
                measured_backend_calls=100 if arm=='candidate' else 0,graphs_before=2,graphs_after=2,audited_eager_outer_calls=16)
            for index,r in enumerate(t['warmup_history']+t['attempts']):
                r['solver_execution']=dict(route='exact_eager_audit' if arm=='candidate' and index==0 else 'compiled' if arm=='candidate' else 'native_control',
                    backend_calls=64 if arm=='candidate' and index>0 else 0,audited_outer_calls=16 if arm=='candidate' and index==0 else 0)
    return P.hashed(raw),spec,launch


@pytest.fixture
def envelope_restart(compiled_controller,monkeypatch):
    # Only the surrounding synthetic reducer envelope is exercised here.
    # Real full-state restart packet reconstruction has a separate test module.
    from part_ev_relational_template_gh200 import restart_evidence
    expected=deepcopy(compiled_controller[0]['checks']['restart'])
    def validate(rows,*a,**kw):
        if rows!=expected:raise ValueError('Changed synthetic restart envelope')
        return True
    monkeypatch.setattr(restart_evidence,'validate',validate)


def test_complete_synthetic_reducer_path_requires_full_twenty_day_request(compiled_controller,envelope_restart,tmp_path):
    raw,spec,launch=compiled_controller
    result=E.summarize(raw,spec,launch,packet_root=tmp_path)
    assert result['passed'],result
    assert result['authorizes_training'] is False
    assert result['recommendation']['train_allocations_minutes']==[28800]
    assert result['recommendation']['measured_required_train_allocations_minutes'][0]<28800


@pytest.mark.parametrize('fault',['compiler_missing','compiler_cpu','compiler_gradient','compiler_sweeps',
    'profile_missing','profile_recompile','no_backend','eager_only','cache','one_node','timed_recompile','timed_bypass','late_bypass',
    'memory','health','restart','completion','cost'])
def test_resealed_bad_evidence_remains_non_admitting(compiled_controller,fault,envelope_restart,tmp_path):
    raw,spec,launch=deepcopy(compiled_controller);raw.pop('content_hash')
    if fault=='compiler_missing':raw['checks'].pop('compiler')
    elif fault=='compiler_cpu':raw['checks']['compiler'][0]['execution']['compiler']['cpu_test']=True
    elif fault=='compiler_gradient':raw['checks']['compiler'][1]['gradients']['cases'][0]['gradients'].pop(next(iter(raw['checks']['compiler'][1]['gradients']['cases'][0]['gradients'])))
    elif fault=='compiler_sweeps':raw['checks']['compiler'][0]['sweep_qualification'].pop()
    elif fault=='profile_missing':raw['checks'].pop('compiled_profile')
    elif fault=='profile_recompile':raw['checks']['compiled_profile'][0]['graphs_after']+=1
    elif fault=='no_backend':raw['compiled_execution'][1]['backend_calls']=0
    elif fault=='eager_only':raw['compiled_execution'][1]['compiled_outer_calls']=0
    elif fault=='cache':raw['compiled_execution'][0]['cache_bytes']=POLICY['cache_bytes']+1
    elif fault=='one_node':raw['peers'][1]['hostname']=raw['peers'][0]['hostname']
    elif fault=='timed_recompile':raw['models']['candidate']['training'][0]['compiled_execution']['graphs_after']+=1
    elif fault=='timed_bypass':raw['models']['candidate']['training'][1]['compiled_execution']['measured_backend_calls']=0
    elif fault=='late_bypass':raw['models']['candidate']['training'][1]['attempts'][-1]['solver_execution']['backend_calls']=0
    elif fault=='memory':raw['models']['candidate']['memory_trace'][1]['phases'].pop()
    elif fault=='health':raw['models']['candidate']['training'][1]['health_samples'][0]['diagnostics']['outer_7']['row_error']['maximum']=.01
    elif fault=='restart':raw['checks']['restart'][0]['trials'][1]['updates'][0]['skipped']=1
    elif fault=='completion':raw['checks']['software']['completion_rejections'].remove('step')
    elif fault=='cost':launch['max_train_hours']=1
    assert not E.summarize(P.hashed(raw),spec,launch,packet_root=tmp_path)['passed']


def test_old_zero_skip_green_restart_without_new_packets_cannot_admit(compiled_controller,tmp_path):
    raw,spec,launch=compiled_controller
    assert not E.summarize(raw,spec,launch,packet_root=tmp_path)['passed']


def test_host_bound_applies_to_each_distinct_node_not_the_sum():
    records=[dict(process_tree_hwm_sum=70*2**30,process_tree_rss=60*2**30) for _ in (0,1)]
    E.host(records)
    records[1]['process_tree_hwm_sum']=120*2**30
    with pytest.raises(ValueError,match='per-node'):E.host(records)
