"""Quota arithmetic and target-only fail-closed preflight; no remote queries."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
from part_ev_latent_forest import storage as Q,protocol as P

def test_current_user_quota_uses_kib_and_conservative_positive_limit():
    raw='Disk quotas for user fixture:\n Filesystem blocks quota limit grace files quota limit grace\n fs:/owned 1000* 8000 10000 0 12 0 0 0\n'
    row=Q.parse_quota(raw,'fs:/owned')
    assert row['available_bytes']==7000*1024 and Q.validate(row)
    changed=deepcopy(row);changed['available_bytes']+=1
    with pytest.raises(ValueError):Q.validate(changed)

def test_explicit_zero_quota_limits_are_distinct_from_an_unreported_quota():
    row=Q.parse_quota('/dev/fixture 1000 0 0 0 12 0 0 0','/dev/fixture')
    assert row['available_bytes'] is None and Q.validate(row)
    with pytest.raises(ValueError):Q.parse_quota('','/dev/fixture')
    with pytest.raises(ValueError):Q.parse_quota('/other 1 2 3','/dev/fixture')
    with pytest.raises(ValueError):Q.parse_quota('/dev/fixture 1 2 3\n/dev/fixture 1 2 3','/dev/fixture')

def test_ceph_nested_quotas_choose_tightest_remaining_ancestor(monkeypatch,tmp_path):
    child=tmp_path/'child';child.mkdir()
    values={(str(child),'ceph.quota.max_bytes'):b'10000',(str(child),'ceph.dir.rbytes'):b'1000',
        (str(tmp_path),'ceph.quota.max_bytes'):b'20000',(str(tmp_path),'ceph.dir.rbytes'):b'15000'}
    def read(path,key):
        if (str(path),key) not in values:raise OSError('not configured')
        return values[(str(path),key)]
    monkeypatch.setattr(Q.os,'getxattr',read,raising=False)
    row=Q.ceph_quota(child);assert row['available_bytes']==5000 and Q.validate(row)
    del values[(str(tmp_path),'ceph.dir.rbytes')]
    with pytest.raises(OSError,match='usage is unavailable'):Q.ceph_quota(child)

def test_target_storage_uses_minimum_of_filesystem_and_quota_headroom(monkeypatch,tmp_path):
    monkeypatch.setattr(P.platform,'system',lambda:'Linux');monkeypatch.setattr(P.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*2**30))
    row=dict(verified=True,source='quota_blocks_1024',available_bytes=1,records=[dict(filesystem='fixture',limit_bytes=100,used_bytes=99)])
    monkeypatch.setattr(Q,'snapshot',lambda p:row)
    with pytest.raises(OSError,match='owned remaining headroom'):P.check_storage(dict(output=str(tmp_path),auto_production=False))

def test_unknown_target_quota_cannot_silently_pass_with_large_filesystem_free(monkeypatch,tmp_path):
    monkeypatch.setattr(Q,'ceph_quota',lambda p:None);monkeypatch.setattr(Q.shutil,'which',lambda name:None)
    with pytest.raises(OSError,match='Cannot verify actual output quota'):Q.snapshot(tmp_path)
