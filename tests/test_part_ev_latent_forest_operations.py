"""Allocation defaults, source-bound recovery and narrowly authenticated Slurm metadata."""
from copy import deepcopy
from pathlib import Path
import pytest
from scripts import submit_part_ev_latent_forest as CLI
from part_ev_latent_forest import continuation as C,submission as S,protocol as P
from part_ev_latent_forest.config import TASK
from tests.test_part_ev_latent_forest_continuation import measured

def test_default_full_walltime_not_a_shortened_training_segment(tmp_path,monkeypatch):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    output=tmp_path/'checkpoints/part_ev_latent_forest/default'
    args=CLI.parse(['--mode','pipeline','--reviewed','--output',str(output)])
    launch=CLI.proposal(args,inspect_environment=False)
    assert launch['single_training_allocation'] and launch['allocation_limit_hours'] is None
    launch.update(allocation_limit_hours=480)
    rec=C.recommend(*measured(1.15),launch,audit_seconds=3.)
    assert rec['segments']==1 and rec['continuation_attempt_boundaries']==[0,1000000]
    assert 120*60<rec['train_allocations_minutes'][0]<=480*60
    assert rec['train_allocations_minutes'][0]*60>=rec['train_seconds']+900
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    request=S.request(output,launch,'train',plan=plan)
    assert '--time='+str(rec['train_allocations_minutes'][0]) in request and '--signal=B:TERM@900' in request
    assert C.production_order(plan)==['train','complete','evaluate','report']
    with pytest.raises(ValueError,match='no reduced-walltime'):
        C.recommend(*measured(1.15),dict(launch,allocation_limit_hours=120),audit_seconds=3.)

def test_bounded_continuation_requires_an_explicit_initial_choice(tmp_path,monkeypatch):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    args=CLI.parse(['--mode','pipeline','--reviewed','--allow-bounded-continuation','--allocation-hours','120',
        '--output',str(tmp_path/'checkpoints/part_ev_latent_forest/explicit_chain')])
    launch=CLI.proposal(args,inspect_environment=False)
    assert launch['single_training_allocation'] is False
    assert C.recommend(*measured(1.15),launch,audit_seconds=3.)['segments']>1
    for mode in ('resume','dispatch','review','status','reconcile','repair'):
        with pytest.raises(SystemExit):CLI.parse(['--mode',mode,'--reviewed','--allow-bounded-continuation','--output','x'])

@pytest.mark.parametrize('fault',['segmented','short_boundary','missing_minutes'])
def test_single_mode_rejects_an_incomplete_or_segmented_production_authority(tmp_path,fault):
    launch=dict(single_training_allocation=True,allocation_limit_hours=480,account='fixture')
    rec=C.recommend(*measured(),dict(launch,max_train_hours=480,max_evaluate_hours=24),audit_seconds=3.)
    if fault=='segmented':rec['train_allocations_minutes']*=2
    elif fault=='short_boundary':rec['continuation_attempt_boundaries']=[0,250000]
    else:rec.pop('train_allocations_minutes')
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    with pytest.raises(ValueError,match='forbids shortened'):S.request(tmp_path,launch,'train',plan=plan)

@pytest.mark.parametrize('literal',[True,False])
def test_only_submitted_literal_or_expanded_log_paths_authenticate(tmp_path,literal):
    name='evlatentforest_tigris_benchmark';job='123'
    request=S.request(tmp_path,dict(account='fixture'),'benchmark')
    paths=[str(tmp_path/f'logs/%x_%j.{suffix}') if literal else str(tmp_path/f'logs/{name}_{job}.{suffix}') for suffix in ('out','err')]
    S.verify_log_paths(tmp_path,name,job,request,*paths)
    for wrong in (str(tmp_path/'other/%x_%j.out'),str(tmp_path/f'logs/{name}_124.out'),str(tmp_path/'logs/%A_%a.out')):
        with pytest.raises(ValueError):S.verify_log_paths(tmp_path,name,job,request,wrong,paths[1])

def test_actual_scontrol_field_names_do_not_corrupt_owned_identity():
    text='JobId=123 JobName=fixture UserId=user(7) Partition=tigris AllocNode:Sid=login:8 NumNodes=1 CPUs/Task=12 SubmitLine=sbatch --mem=128G script arg'
    result=S.parse_scontrol(text)
    assert result['Partition']=='tigris' and result['AllocNode:Sid']=='login:8' and result['CPUs/Task']=='12'
    assert result['SubmitLine']=='sbatch --mem=128G script arg'
    with pytest.raises(ValueError):S.parse_scontrol(text+' JobId=999')

def test_cpu_resources_include_full_completion_and_report(tmp_path):
    launch=dict(account='fixture')
    expected={'prepare':(8,64),'summary':(2,4),'dispatch':(2,4),'complete':(8,64),'report':(8,16)}
    for phase,(cpus,mem) in expected.items():
        request=S.request(tmp_path,launch,phase)
        assert '--cpus-per-task='+str(cpus) in request and '--mem='+str(mem)+'G' in request
        assert not any('gres=' in a or 'signal=' in a for a in request)
