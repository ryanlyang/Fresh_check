import copy
import math
import pytest
import torch
from part_ev_depth_routing import engine as E,runtime as R,protocol as P,restart as S,diagnostics as D
from part_ev_depth_routing.config import COUNTS,recipe
from part_ev_fullscale.checkpoint import trusted_load,capture_rank_state

@pytest.fixture(autouse=True)
def threads(monkeypatch):
    old=torch.get_num_threads();torch.set_num_threads(2)
    monkeypatch.setattr(R,'STOP',False);monkeypatch.setattr(R,'DEADLINE',math.inf)
    yield
    torch.set_num_threads(old)

def test_tiny_profiles_diagnostics_and_full_checkpoint_io(tmp_path):
    from part_ev_depth_routing.benchmark import checkpoints
    for arm in COUNTS:
        base,_,opt,scaler=R.fresh(arm,torch.device('cpu'),1,trim=False)
        rng=capture_rank_state(base);before=S.cpu_copy(base.state_dict())
        assert D.sample(base,torch.device('cpu'))['events']==8
        S.compare(capture_rank_state(base),rng,exact=True);S.compare(base.state_dict(),before,exact=True)
        io=checkpoints(base,opt,scaler,tmp_path,arm,torch.device('cpu'),0,1)
        assert io['strict_whole_candidate_reload']
        profiles=D.profile(arm,torch.device('cpu'))
        assert len(profiles)==2 and profiles[0]['events']==2

def test_host_memory_counts_loader_children_and_uses_job_not_node_peak(tmp_path):
    import os
    proc=tmp_path/'proc';group=tmp_path/'cgroup';pid=os.getpid()
    for process,current,peak,children in ((pid,10,15,'12 13'),(12,3,4,''),(13,5,7,'')):
        directory=proc/str(process);directory.mkdir(parents=True)
        (directory/'status').write_text(f'VmRSS: {current} kB\nVmHWM: {peak} kB\n')
        task=directory/'task'/str(process);task.mkdir(parents=True);(task/'children').write_text(children)
    (proc/str(pid)/'cgroup').write_text('0::/slurm/uid_9/job_51/step_batch/task_0\n')
    peak=group/'slurm/uid_9/job_51/memory.peak';peak.parent.mkdir(parents=True);peak.write_text('123456')
    (group/'memory.peak').write_text('999999999999')
    row=D.memory(proc_root=proc,cgroup_root=group)
    assert row['process_family_current_rss_bytes']==18*1024
    assert row['process_family_sum_hwm_bytes']==26*1024
    assert row['whole_job_cgroup_peak_bytes']==123456 and row['whole_job_peak_available']

def test_transactional_interrupted_validation_replay_matches_uninterrupted(tmp_path,monkeypatch):
    small=recipe();small.update(total_steps=4,steps_per_epoch=2,epochs=2,validation_events_per_epoch=512)
    monkeypatch.setattr(E,'recipe',lambda:copy.deepcopy(small))
    monkeypatch.setattr(P,'run_directory',lambda output,arm:output/'production/runs'/arm/'seed_101')
    class Loader:
        def __iter__(self):
            i=0
            while True:
                yield R.fixed_batch(512,3+i%2);i+=1
    monkeypatch.setattr(E,'build_loader',lambda *a,**k:(Loader(),None))
    monkeypatch.setattr(E,'shutdown_loader',lambda *a:None)
    monkeypatch.setattr(E,'audit_training',lambda *a:{'fixture_only':True})
    spec=dict(content_hash='fixture',source_sha256='fixture_source',runtime={'gpu':{'name':'CPU fixture'}},control_mode='fresh',
        resources={'local_batch':512,'workers':2},inventory={})
    uninterrupted=tmp_path/'uninterrupted';resumed=tmp_path/'resumed'
    E.train(uninterrupted,spec,'routing',torch.device('cpu'),0,1)
    original=E.validate;calls=[]
    def interrupt(*a,**k):
        calls.append(True)
        return None
    monkeypatch.setattr(E,'validate',interrupt)
    with pytest.raises(SystemExit) as stopped:E.train(resumed,spec,'routing',torch.device('cpu'),0,1)
    assert stopped.value.code==75 and len(calls)==1
    run=P.run_directory(resumed,'routing');last=trusted_load(run/'last.pt')
    assert last['state']['step']==2 and last['state']['validated_checks']==0
    assert not (run/'training_complete.json').exists()
    monkeypatch.setattr(E,'validate',original)
    E.train(resumed,spec,'routing',torch.device('cpu'),0,1)
    reference=trusted_load(P.run_directory(uninterrupted,'routing')/'last.pt')
    actual=trusted_load(run/'last.pt')
    for key in ('model','optimizer','scaler','rank_states'):S.compare(actual[key],reference[key],exact=True)
    for key in ('step','validated_checks','best_accuracy','successful_updates','train_batches_consumed','validation_batches_consumed'):
        assert actual['state'][key]==reference['state'][key]
    assert P.read(run/'training_complete.json')['step']==4
    assert len(list((run/'validation').glob('check_*.json')))==2

def test_checkpoint_wrong_campaign_cursor_and_selected_hash_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:dict(control_mode='fresh'))
    base,_,opt,scaler=R.fresh('routing',torch.device('cpu'),1,trim=False)
    spec=dict(content_hash='campaign',runtime={})
    state=E.initial_state('routing');path=tmp_path/'last.pt'
    E.save(path,base,opt,scaler,state,spec,0,1)
    restored,_=E.restore(path,base,opt,scaler,spec,'routing',0,1)
    assert restored['train_batches_consumed']==0
    with pytest.raises(ValueError):E.restore(path,base,opt,scaler,dict(content_hash='changed',runtime={}), 'routing',0,1)
    from part_ev_fullscale.checkpoint import atomic_torch_save
    saved=trusted_load(path);saved['state']['train_batches_consumed']=1;atomic_torch_save(saved,path)
    with pytest.raises(ValueError,match='cursor'):E.restore(path,base,opt,scaler,spec,'routing',0,1)
    saved['state']['train_batches_consumed']=0;saved['rank_states'][0]['torch']=torch.tensor([1.])
    atomic_torch_save(saved,path)
    with pytest.raises(ValueError,match='RNG'):E.restore(path,base,opt,scaler,spec,'routing',0,1)

def test_reused_control_cannot_train_or_evaluate():
    for function in (E.train,E.evaluate):
        with pytest.raises(ValueError,match='read-only'):
            args=(None,{'control_mode':'reuse'},'control',torch.device('cpu'))
            function(*args,*((0,1) if function is E.train else ()))

def test_rejection_metrics_keep_all_points_counts_and_zero_limits():
    import numpy as np
    from part_ev_depth_routing.metrics import classification_metrics
    labels=np.arange(100)%10;logits=np.eye(10,dtype=np.float32)[labels]*10
    row=classification_metrics(logits,labels,rejection=True)
    assert row['accuracy']==1 and len(row['confusion_counts'])==10
    assert len(row['qcd_rejection'])==9
    for targets in row['qcd_rejection'].values():
        for point in targets.values():
            assert point['qcd_accepted']==0 and point['rejection'] is None
            assert point['rejection_one_sided_lower_95']>1
            assert point['rejection_counting_interval_95'][1] is None
            assert len(point['signal_threshold_order_statistic_interval_95'])==2
            assert len(point['rejection_signal_threshold_interval_95'])==2
