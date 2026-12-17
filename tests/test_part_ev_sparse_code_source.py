from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import pytest
from part_ev_sparse_code import protocol as P,submission as S
from part_ev_sparse_code.config import SCHEMA,SCIENCE,PLATFORM,POLICY,TASK,science_hash
from part_ev_sparse_code.config import DATA_CONFIG_SHA256

ROOT=Path(__file__).resolve().parents[1]

def run(argv,**kwargs):return subprocess.check_output([str(a) for a in argv],text=True,**kwargs).strip()

@pytest.mark.parametrize('autocrlf',['false','true'])
def test_actual_git_snapshot_and_isolated_transitive_import_closure(tmp_path,autocrlf):
    repo=tmp_path/'repo';repo.mkdir()
    for package in P.SOURCE_PACKAGES:
        for source in (ROOT/package).rglob('*.py'):
            dest=repo/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
    for name in P.SOURCE_FILES:
        source=ROOT/name;assert source.is_file(),name
        dest=repo/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
    run(['git','-C',repo,'init','-q'])
    run(['git','-C',repo,'config','core.autocrlf',autocrlf])
    run(['git','-C',repo,'config','user.name','Axial closure fixture'])
    run(['git','-C',repo,'config','user.email','sparse-fixture@example.invalid'])
    run(['git','-C',repo,'add','.']);run(['git','-C',repo,'commit','-qm','Synthetic isolated source closure fixture'])
    output=repo/'checkpoints/part_ev_sparse_code/closure'
    proposal=dict(schema=SCHEMA,science_sha256=science_hash(),repo=str(repo),output=str(output),platform='tigris',
      resources=PLATFORM,policy=POLICY,tasks=[TASK],python=PLATFORM['python'],environment=None,data='unread_fixture',
      account='fixture',qos='normal',qos_preflight={'qos':'normal','account':'fixture','cluster':'fixture'},
      auto_production=True,allow_segmented=False,max_continuations=0,single_training_allocation=True,
      max_train_hours=None,max_evaluate_hours=None,allocation_limit_hours=None,storage_policy='owned_remaining_plus_reserve_v1')
    launch=S.freeze(repo,output,proposal)
    assert P.verify_snapshot(output)==launch['source_sha256']
    from part_ev_sparse_code.frozen_route import load as frozen_launch
    assert frozen_launch(output,platform='tigris')['schema']==SCHEMA=='part_ev_sparse_code_v2'
    assert P.load_launch(output)['allow_segmented'] is False
    assert not S.dirty_relevant(repo)
    config=output/'source/particle_transformer/data/JetClass/JetClass_full.yaml'
    assert P.locked_data_config_sha256(config.read_bytes())==P.sha(config)
    # -I and a cwd outside both repos make accidental imports from the live
    # checkout impossible. Only the frozen root is added explicitly.
    code="""import sys,pathlib
root=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(root))
from part_ev_sparse_code import model,protocol,runtime,engine,benchmark,evidence,submission
from part_ev_sparse_code.fixtures import batch
import torch
torch.set_num_threads(2)
m=model.build_model(trim=False)
env=protocol.runtime_environment()
assert 'cudnn_version' in env
from part_ev_fullscale.data import DATA_CONFIG
assert protocol.locked_data_config_sha256(DATA_CONFIG.read_bytes())==protocol.sha(DATA_CONFIG)
raw=batch(2,3)[0]
values=[raw[k] for k in ('pf_points','pf_features','pf_vectors','pf_mask')]
for arm in ('candidate','control'):
 network=model.build_model(arm,trim=False).eval()
 logits=network(*values)
 assert logits.shape==(2,10) and logits.isfinite().all()
 logits.square().sum().backward()
for name,module in tuple(sys.modules.items()):
 if name.split('.')[0] in protocol.SOURCE_PACKAGES and getattr(module,'__file__',None):
  assert pathlib.Path(module.__file__).resolve().is_relative_to(root),name
assert sum(p.numel() for p in m.parameters())==2327478
print('closed',env['packages']['weaver-core'])
"""
    result=run([sys.executable,'-I','-B','-c',code,output/'source'],cwd=tmp_path)
    assert 'closed 0.4.17' in result
    changed=output/'source/part_ev_sparse_code/config.py';changed.write_text(changed.read_text()+'\n# changed\n')
    with pytest.raises(ValueError):P.verify_snapshot(output)
    with pytest.raises(ValueError):S.freeze(repo,output,proposal)
    # An actually changed, committed YAML must fail before an output directory
    # is created. A new Git commit alone never legitimizes preprocessing edits.
    live_config=repo/'particle_transformer/data/JetClass/JetClass_full.yaml'
    live_config.write_bytes(live_config.read_bytes().replace(b'length: 128',b'length: 127',1))
    run(['git','-C',repo,'add','particle_transformer/data/JetClass/JetClass_full.yaml'])
    run(['git','-C',repo,'commit','-qm','Synthetic invalid YAML fixture'])
    bad_output=repo/'checkpoints/part_ev_sparse_code/invalid_yaml'
    with pytest.raises(ValueError,match='Locked JetClass_full.yaml'):S.freeze(repo,bad_output,proposal)
    assert not bad_output.exists()

def test_dirty_relevant_source_rejected_without_overwriting_output(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();run(['git','-C',repo,'init','-q'])
    package=repo/'part_ev_sparse_code';package.mkdir();(package/'model.py').write_text('# uncommitted fixture\n')
    output=repo/'checkpoints/part_ev_sparse_code/run'
    with pytest.raises(ValueError,match='Commit'):S.freeze(repo,output,{})
    assert not output.exists()

def test_locked_yaml_git_blob_and_windows_checkout_have_identical_text():
    import hashlib
    name='particle_transformer/data/JetClass/JetClass_full.yaml'
    committed=subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:'+name])
    lf=committed.replace(b'\r\n',b'\n');crlf=lf.replace(b'\n',b'\r\n')
    assert hashlib.sha256(crlf).hexdigest()==DATA_CONFIG_SHA256
    assert (ROOT/name).read_bytes().replace(b'\r\n',b'\n')==lf
    assert P.locked_data_config_sha256(lf)==hashlib.sha256(lf).hexdigest()
    assert P.locked_data_config_sha256(crlf)==DATA_CONFIG_SHA256
    for changed in (lf.replace(b'length: 128',b'length: 127',1),lf+b'# changed\n',
                    b'\xef\xbb\xbf'+lf,lf.rstrip(b'\n'),lf.replace(b'\n',b'\r\n',1)):
        with pytest.raises(ValueError,match='Locked JetClass_full.yaml'):P.locked_data_config_sha256(changed)

def test_prepare_passes_lf_yaml_gate_before_accessing_dataset(tmp_path,monkeypatch):
    from part_ev_fullscale import data
    name='particle_transformer/data/JetClass/JetClass_full.yaml'
    config=tmp_path/'JetClass_full.yaml'
    config.write_bytes(subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:'+name]).replace(b'\r\n',b'\n'))
    monkeypatch.setattr(data,'DATA_CONFIG',config)
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{'environment':{'torch_cuda':'test_only'},'data':'not_opened'})
    monkeypatch.setattr(P,'runtime_environment',lambda:{'torch_cuda':'test_only'})
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:{})
    class ReachedDataset(Exception):pass
    def stop(*a,**kw):raise ReachedDataset('Reached dataset inspection without opening data')
    monkeypatch.setattr(data,'inspect_dataset',stop)
    with pytest.raises(ReachedDataset):P.prepare(tmp_path/'output')

def test_prepared_yaml_remains_bound_to_actual_frozen_bytes(tmp_path,monkeypatch):
    from part_ev_fullscale import data
    name='particle_transformer/data/JetClass/JetClass_full.yaml'
    lf=subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:'+name]).replace(b'\r\n',b'\n')
    config=tmp_path/'JetClass_full.yaml';config.write_bytes(lf)
    monkeypatch.setattr(data,'DATA_CONFIG',config);monkeypatch.setattr(P,'data_records',lambda _:[])
    spec={'data_config_sha256':P.sha(config),'inventory':{},'data_contents':{}}
    P.verify_data(spec,contents=True)
    config.write_bytes(lf.replace(b'\n',b'\r\n'))
    with pytest.raises(ValueError,match='Locked preprocessing YAML changed'):P.verify_data(spec,contents=True)

def test_walltime_and_live_cluster_qos_resolution(monkeypatch):
    assert S.wall_seconds('5-00:00:00')==120*3600
    assert S.wall_seconds('1-12')==36*3600
    assert S.wall_seconds('90')==5400
    assert S.wall_seconds('03:20')==200
    assert S.wall_seconds('UNLIMITED') is None
    monkeypatch.setattr(S,'scheduler_user',lambda:'fixture')
    def command(argv,**kwargs):
        if argv[:3]==['scontrol','show','config']:return 'ClusterName = fixture_cluster\n'
        if 'assoc' in argv:
            assert 'Cluster=fixture_cluster' in argv
            return 'tigris|normal|normal,high|5-00:00:00|'
        if 'qos' in argv:return 'normal|4-00:00:00|cpu=12,mem=128G|1|20|'
        if 'partition' in argv:return 'State=UP MaxTime=7-00:00:00'
        raise AssertionError(argv)
    monkeypatch.setattr(S,'command',command)
    qos=S.resolve_qos('fixture')
    assert qos['qos']=='normal' and qos['cluster']=='fixture_cluster'
    assert S.allocation_limit({'allocation_limit_hours':120,'max_train_hours':960,'qos_preflight':qos})==96
    with pytest.raises(ValueError):S.resolve_qos('fixture','foreign')
