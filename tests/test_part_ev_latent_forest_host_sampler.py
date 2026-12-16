"""Deterministic /proc race injection; kernel text fixtures, no GPU evidence."""
import errno
from pathlib import Path
import threading
import pytest
from part_ev_latent_forest import diagnostics as D,evidence as E


def status(rss,hwm):return f'Name:\tfixture\nVmRSS:\t{rss} kB\nVmHWM:\t{hwm} kB\n'


@pytest.fixture
def proc(monkeypatch):
    # PID 100 owns this sampler; 200 may exit while 300 remains readable.
    files={
        '/proc/100/status':status(10,20),'/proc/100/task/100/children':'200 300',
        '/proc/200/status':status(50,60),'/proc/200/task/200/children':'',
        '/proc/300/status':status(30,40),'/proc/300/task/300/children':'',
        '/proc/self/cgroup':'0::/fixture/job\n',
        '/sys/fs/cgroup/fixture/job/memory.peak':str(1000*1024),
        '/sys/fs/cgroup/fixture/job/memory.current':str(90*1024),
        '/sys/fs/cgroup/fixture/job/memory.max':str(128*2**30),
        '/sys/fs/cgroup/fixture/job/memory.events':'low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n',
    }
    read_text=Path.read_text;exists=Path.exists
    def read(path,*a,**kw):
        key=path.as_posix()
        if not key.startswith(('/proc/','/sys/fs/cgroup/')):return read_text(path,*a,**kw)
        value=files[key]
        if callable(value):value=value()
        if isinstance(value,Exception):raise value
        return value
    monkeypatch.setattr(D.os,'getpid',lambda:100)
    monkeypatch.setattr(Path,'read_text',read)
    monkeypatch.setattr(Path,'exists',lambda p: p.as_posix() in files if p.as_posix().startswith(('/proc/','/sys/fs/cgroup/')) else exists(p))
    return files


@pytest.mark.parametrize('where',['status','children'])
def test_exited_child_during_proc_read_keeps_live_memory_and_cgroup_evidence(proc,where):
    path='/proc/200/status' if where=='status' else '/proc/200/task/200/children'
    proc[path]=ProcessLookupError(errno.ESRCH,'No such process',path)
    row=D.memory()
    # A completed status read remains useful even if that PID exits before its
    # children file is read. No fabricated zero replaces a successful reading.
    assert row['process_tree_rss']==(40 if where=='status' else 90)*1024
    assert row['process_tree_hwm_sum']==(60 if where=='status' else 120)*1024
    assert {p['pid'] for p in row['processes']}==({100,300} if where=='status' else {100,200,300})
    assert row['memory.peak']==1000*1024 and row['memory.current']==90*1024
    assert row['memory.max']==128*2**30 and row['memory.events']['oom_kill']==0


@pytest.mark.parametrize('path',['/proc/100/status','/proc/100/task/100/children',
    '/proc/self/cgroup','/sys/fs/cgroup/fixture/job/memory.peak','/sys/fs/cgroup/fixture/job/memory.events'])
def test_owner_or_cgroup_process_lookup_error_is_not_suppressed(proc,path):
    original=ProcessLookupError(errno.ESRCH,'No such process',path);proc[path]=original
    with pytest.raises(ProcessLookupError) as error:D.memory()
    assert error.value is original


@pytest.mark.parametrize('original',[OSError(errno.EIO,'I/O error'),RuntimeError('read failed'),ValueError('malformed kernel text')])
def test_unrelated_child_errors_still_fail(proc,original):
    proc['/proc/200/status']=original
    with pytest.raises(type(original)) as error:D.memory()
    assert error.value is original


def test_background_sampler_survives_child_exit_and_retains_previous_peak(proc):
    progressed=threading.Event();reads=0
    def child():
        nonlocal reads
        reads+=1
        if reads==1:return status(500,600)
        progressed.set()
        raise ProcessLookupError(errno.ESRCH,'No such process')
    proc['/proc/200/status']=child
    sampler=D.HostSampler().start()
    try:assert progressed.wait(3),'Sampler stopped before another process-tree snapshot'
    finally:row=sampler.stop()
    assert sampler.error is None and row['samples']>=2
    assert row['sampled_process_tree_peak']==540*1024 and row['process_tree_rss']==40*1024
    assert row['memory.peak']==1000*1024 and row['memory.events']['oom']==0


def test_real_sampler_failure_keeps_original_cause_and_cannot_produce_a_record(proc):
    reached=threading.Event();original=OSError(errno.EIO,'I/O error')
    def failed():reached.set();raise original
    proc['/proc/200/status']=failed
    sampler=D.HostSampler().start();assert reached.wait(3)
    for _ in range(2):
        with pytest.raises(RuntimeError,match='Host sampler failed') as error:sampler.stop()
        assert error.value.__cause__ is original


@pytest.mark.parametrize('fault',['oom','oom_kill','peak'])
def test_disappearing_child_does_not_bypass_memory_admission(proc,fault):
    proc['/proc/200/status']=ProcessLookupError(errno.ESRCH,'No such process')
    if fault=='peak':proc['/sys/fs/cgroup/fixture/job/memory.peak']=str(128*2**30)
    else:proc['/sys/fs/cgroup/fixture/job/memory.events']=f'oom {int(fault=="oom")}\noom_kill {int(fault=="oom_kill")}\n'
    row=D.memory()
    if fault=='peak':assert E.host_peak([row])>=.90*128*2**30
    else:
        with pytest.raises(ValueError,match='Host OOM'):E.host_peak([row])
