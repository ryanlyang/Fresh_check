"""Preserve old frozen routing while requiring complete new verifier sources."""
from importlib import import_module
from pathlib import Path
import pytest
from part_ev_native_geometry.policy import VERSION


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal'))
def test_old_status_routes_to_own_snapshot_but_new_admission_requires_witness_sources(method,tmp_path,monkeypatch):
    c=import_module('part_ev_'+method+'_sporc.context').context();P=c.protocol;S=c.port('submission')
    repo=tmp_path/'repo';out=repo/'checkpoints'/c.C.PACKAGE/'old_frozen';source=out/'source'
    script=source/'scripts'/('run_'+c.C.PACKAGE+'.py');script.parent.mkdir(parents=True)
    script.write_text('# Synthetic legacy route target; never executed by this test.\n')
    manifest=P.inventory(source);P.write(out/'source_manifest.json',manifest)
    launch=P.hashed(dict(schema=c.C.SCHEMA,platform='sporc',output=str(out.resolve()),repo=str(repo.resolve()),
        source_sha256=P.digest(manifest),python=c.C.PLATFORM['python']))
    P.write(out/'launch.json',launch);calls=[]
    monkeypatch.setattr(S,'command',lambda argv,**kw:calls.append(argv) or '{"legacy_status":true}')
    from part_ev_transformer_sporc.cli import submit
    submit(c.C.PACKAGE,['--mode','status','--output',str(out)])
    assert len(calls)==1 and Path(calls[0][2])==script
    assert calls[0][3:5]==['--phase','status']
    assert P.verify_snapshot(out)==P.digest(manifest)
    # Current/new admission must never interpret that old source as complete.
    with pytest.raises(ValueError,match='Complete scoped geometry'):P.load_launch(out)
    with pytest.raises(ValueError,match='Complete scoped geometry'):P.verify_snapshot(out,geometry_required=True)
    # Partial new dependencies must not be mistaken for a legacy snapshot.
    module=source/'part_ev_native_geometry/__init__.py';module.parent.mkdir();module.write_text('')
    P.write(out/'source_manifest.json',P.inventory(source))
    with pytest.raises(ValueError,match='Complete scoped geometry'):P.verify_snapshot(out)


def test_runtime_policy_mutation_cannot_keep_the_frozen_policy_hash(monkeypatch):
    from part_ev_native_geometry import policy as P
    P.require_policy(VERSION)
    monkeypatch.setitem(P.POLICY,'atan2_representable_steps',1000)
    with pytest.raises(ValueError,match='Exact native geometry qualification policy'):P.require_policy(VERSION)
