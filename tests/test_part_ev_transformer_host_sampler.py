"""Exiting PID/task races in both layers of actual port accounting."""
import errno
from pathlib import Path
import threading
import pytest
from part_ev_reference_frames import diagnostics as native
from part_ev_frontier_sporc import diagnostics as tree
from part_ev_transformer_sporc import diagnostics as D
from tests.test_part_ev_latent_forest_host_sampler import proc,status


@pytest.fixture
def process_tree(proc,monkeypatch):
    for pid in (100,200,300):
        proc[f'/proc/{pid}/stat']='100 (fixture process) '+' '.join(['0']*11+['10','20'])
    monkeypatch.setattr(native.os,'sysconf',lambda _:100,raising=False)
    original=Path.glob
    def glob(path,pattern):
        if path.as_posix() in [f'/proc/{p}/task' for p in (100,200,300)]:
            return iter([path/path.parent.name]+([path/'101'] if path.parent.name=='100' else []))
        return original(path,pattern)
    monkeypatch.setattr(Path,'glob',glob)
    proc['/proc/100/task/101/children']=''
    return proc


@pytest.mark.parametrize('reader',[native.memory,tree.memory])
@pytest.mark.parametrize('where',['status','stat','children'])
def test_exiting_child_retains_live_processes_and_kernel_peak(process_tree,reader,where):
    path=f'/proc/200/{where}' if where!='children' else '/proc/200/task/200/children'
    process_tree[path]=ProcessLookupError(errno.ESRCH,'No such process')
    row=reader()
    assert row['process_tree_rss']==(90 if where=='children' else 40)*1024
    assert row['process_tree_hwm_sum']==(120 if where=='children' else 60)*1024
    assert {p['pid'] for p in row['processes']}==({100,200,300} if where=='children' else {100,300})
    assert row['memory.peak']==1000*1024 and row['memory.current']==90*1024
    assert row['memory.max']==128*2**30 and row['memory.events']['oom_kill']==0
    assert row['process_tree_cpu_seconds']>0 and row['process_tree_threads']==0


@pytest.mark.parametrize('where',['status','stat','children'])
def test_exit_after_native_snapshot_is_also_handled_in_whole_tree_layer(process_tree,where):
    path=f'/proc/200/{where}' if where!='children' else '/proc/200/task/200/children'
    value=process_tree[path];calls=0
    def read():
        nonlocal calls
        calls+=1
        if calls==1:return value
        raise ProcessLookupError(errno.ESRCH,'No such process')
    process_tree[path]=read
    row=D.memory()
    assert row['process_tree_rss']==(90 if where=='children' else 40)*1024 and calls==2
    assert row['memory.peak']==1000*1024


def test_thread_children_are_included_and_exiting_nonowner_task_is_tolerated(process_tree):
    process_tree['/proc/100/task/100/children']='300'
    process_tree['/proc/100/task/101/children']='200'
    assert D.memory()['process_tree_rss']==90*1024
    process_tree['/proc/100/task/101/children']=ProcessLookupError(errno.ESRCH,'No such process')
    assert D.memory()['process_tree_rss']==40*1024


@pytest.mark.parametrize('reader',[native.memory,tree.memory])
@pytest.mark.parametrize('path',['/proc/100/status','/proc/100/stat','/proc/100/task/100/children',
    '/proc/self/cgroup','/sys/fs/cgroup/fixture/job/memory.peak','/sys/fs/cgroup/fixture/job/memory.events'])
def test_owner_and_cgroup_errors_are_fatal(process_tree,reader,path):
    error=ProcessLookupError(errno.ESRCH,'No such process');process_tree[path]=error
    with pytest.raises(ProcessLookupError) as caught:reader()
    assert caught.value is error


@pytest.mark.parametrize('where',['status','stat','children'])
def test_owner_lookup_error_after_native_snapshot_is_also_fatal(process_tree,where):
    path=f'/proc/100/{where}' if where!='children' else '/proc/100/task/100/children'
    value=process_tree[path];calls=0;error=ProcessLookupError(errno.ESRCH,'No such process')
    def read():
        nonlocal calls
        calls+=1
        if calls==1:return value
        raise error
    process_tree[path]=read
    with pytest.raises(ProcessLookupError) as caught:D.memory()
    assert caught.value is error and calls==2


@pytest.mark.parametrize('error',[OSError(errno.EIO,'I/O error'),ValueError('malformed text'),RuntimeError('read failed')])
def test_unrelated_child_errors_stay_fatal_in_background_sampler(process_tree,error):
    reached=threading.Event()
    def read():reached.set();raise error
    process_tree['/proc/200/status']=read
    sampler=D.HostSampler().start();assert reached.wait(3)
    with pytest.raises(RuntimeError,match='Host sampler failed') as caught:sampler.stop()
    assert caught.value.__cause__ is error


def test_sampler_keeps_prior_peak_when_child_exits(process_tree):
    reached=threading.Event();calls=0
    def read():
        nonlocal calls
        calls+=1
        if calls<=2:return status(500,600)
        reached.set();raise ProcessLookupError(errno.ESRCH,'No such process')
    process_tree['/proc/200/status']=read
    sampler=D.HostSampler().start()
    try:assert reached.wait(3)
    finally:row=sampler.stop()
    assert sampler.error is None and row['samples']>=2
    assert row['sampled_process_tree_peak']==540*1024 and row['process_tree_rss']==40*1024


@pytest.mark.parametrize('fault',['oom','oom_kill','peak'])
def test_child_exit_cannot_bypass_original_joint_host_memory_gate(process_tree,fault):
    from part_ev_reciprocal_v2_fp32_sporc.context import context
    process_tree['/proc/200/status']=ProcessLookupError(errno.ESRCH,'No such process')
    process_tree['/sys/fs/cgroup/fixture/job/memory.events']=f'oom {int(fault=="oom")}\noom_kill {int(fault=="oom_kill")}\n'
    if fault=='peak':process_tree['/sys/fs/cgroup/fixture/job/memory.peak']=str(128*2**30)
    row=D.memory()
    with pytest.raises(ValueError,match='high-water' if fault=='peak' else 'Host OOM'):
        context().port('evidence').host([row,row])
