from copy import deepcopy
from types import SimpleNamespace
import pytest
from part_ev_origin_tracking import protocol as P
from part_ev_origin_tracking.config import POLICY,budget,TASK


def test_owned_paths_reject_traversal_and_absolute(tmp_path):
    for path in ('../outside','nested/../../escape','/absolute','a\\b'):
        with pytest.raises(ValueError):P.owned(tmp_path,path)
    assert P.owned(tmp_path,'nested/ok.json')==tmp_path/'nested/ok.json'


def test_no_independent_test_inventory():
    with pytest.raises(ValueError,match='no test'):P.data_records(dict(splits={'train':{},'val':{},'test':{}}))


def test_storage_does_not_credit_arbitrary_or_foreign_files(monkeypatch,tmp_path):
    (tmp_path/'arbitrary.log').write_bytes(b'x'*10000)
    launch=dict(output=str(tmp_path),auto_production=True)
    expected=budget()+POLICY['reserve_bytes']
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=expected-1))
    with pytest.raises(OSError,match='owned remaining'):P.check_storage(launch)
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=expected))
    assert P.check_storage(launch)['required_bytes']==expected
    # A malformed unrelated reservation never blocks/adopts/deletes this output.
    (tmp_path.parent/'foreign_reservations.json').write_text('not json')
    assert P.check_storage(launch)['required_bytes']==expected


def test_storage_only_credits_authenticated_sealed_phases(monkeypatch,tmp_path):
    launch=dict(output=str(tmp_path),auto_production=True,content_hash='a'*64,source_sha256='b'*64)
    P.write(tmp_path/'source_manifest.json',{})
    monkeypatch.setattr(P,'verify_snapshot',lambda p:'b'*64)
    P.write(tmp_path/'benchmark.json',P.hashed(dict(complete=True,launch_sha256='a'*64)))
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=10**12))
    assert P.check_storage(launch)['required_bytes']==budget()+POLICY['reserve_bytes']-POLICY['source_bytes']-POLICY['benchmark_bytes']
    P.write(tmp_path/'benchmark.json',dict(complete=True,launch_sha256='a'*64))
    with pytest.raises(ValueError,match='checksum'):P.check_storage(launch)


def test_hashed_authority_catches_changes(tmp_path):
    path=tmp_path/'row.json';row=P.hashed(dict(tasks=[TASK],attempts=1000000))
    P.write(path,row);assert P.checked(path)==row
    row['attempts']=200000;P.write(path,row)
    with pytest.raises(ValueError,match='checksum'):P.checked(path)


def test_production_run_rejects_linked_ancestor(monkeypatch,tmp_path):
    original=type(tmp_path).is_symlink
    production=tmp_path/'production'
    monkeypatch.setattr(type(tmp_path),'is_symlink',lambda path:True if path==production else original(path))
    with pytest.raises(ValueError,match='symlink'):P.run_directory(tmp_path)

