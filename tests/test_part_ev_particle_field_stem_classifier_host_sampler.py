"""Established /proc race fixtures applied to stem_classifier's own host sampler."""
import errno
import threading
import pytest
from part_ev_particle_field_stem_classifier import diagnostics as D,evidence as E
from tests.test_part_ev_latent_forest_host_sampler import proc


@pytest.mark.parametrize('where',['status','children'])
def test_stem_classifier_child_exit_retains_completed_reads_and_cgroup_peak(proc,where):
    key='/proc/200/status' if where=='status' else '/proc/200/task/200/children'
    proc[key]=ProcessLookupError(errno.ESRCH,'No such process')
    row=D.memory()
    assert row['process_tree_rss']==(40 if where=='status' else 90)*1024
    assert row['process_tree_hwm_sum']==(60 if where=='status' else 120)*1024
    assert row['memory.peak']==1000*1024 and row['memory.events']['oom_kill']==0


@pytest.mark.parametrize('path',['/proc/100/status','/proc/100/task/100/children',
    '/proc/self/cgroup','/sys/fs/cgroup/fixture/job/memory.peak'])
def test_stem_classifier_owner_or_cgroup_esrch_still_fails(proc,path):
    proc[path]=ProcessLookupError(errno.ESRCH,'No such process')
    with pytest.raises(ProcessLookupError):D.memory()


def test_stem_classifier_io_failure_keeps_original_fatal_cause(proc):
    reached=threading.Event();original=OSError(errno.EIO,'I/O error')
    def failed():reached.set();raise original
    proc['/proc/200/status']=failed
    sampler=D.HostSampler().start();assert reached.wait(3)
    with pytest.raises(RuntimeError,match='Host sampler failed') as error:sampler.stop()
    assert error.value.__cause__ is original


def test_stem_classifier_child_exit_cannot_hide_oom(proc):
    proc['/proc/200/status']=ProcessLookupError(errno.ESRCH,'No such process')
    proc['/sys/fs/cgroup/fixture/job/memory.events']='oom 0\noom_kill 1\n'
    with pytest.raises(ValueError,match='Host OOM'):E.host_peak([D.memory()])
