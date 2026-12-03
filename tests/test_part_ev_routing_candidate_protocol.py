import copy
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import pytest
from part_ev_routing_candidate import backend as B,protocol as P,submission as S
from part_ev_depth_routing import config as C


@pytest.fixture
def admitted(tmp_path):
    root=tmp_path/'repo';benchmark=root/'checkpoints/part_ev_depth_routing/passed'
    benchmark.mkdir(parents=True);calls=[]
    launch=P.hashed(dict(platform='sporc',resources=P.RESOURCES,python=P.RESOURCES['python'],
        max_train_hours=480,max_evaluate_hours=24,science_sha256=C.science_hash(),
        account='reu-aisocial',repo=str(root),control_mode='fresh'))
    prepared=P.hashed(dict(parameters={'control':2327462,'routing':P.PARAMETERS},
        recipes={'ranger_full_v1':C.recipe()},source_sha256='original scientific source',inventory={},
        data_config_sha256='yaml',data_contents_sha256='contents',environment={'unchanged':True}))
    summary=dict(passed=True,complete=True,authorizes_training=False,runtime={'gpu':{'name':'A100'}},
        models=[dict(arm='control',train_hours=233,evaluate_hours=4),
            dict(arm='routing',train_hours=273,evaluate_hours=4,parameters=P.PARAMETERS)])
    for name,row in [('launch.json',launch),('campaign.json',prepared),('benchmark.json',summary),
        ('source_manifest.json',{}),('data_contents.json',{}),('native_control_identity.json',{})]:
        P.write(benchmark/name,row)
    for arm in ('control','routing'):
        P.write(benchmark/'raw'/f'{arm}.json',{'fixture':arm})
        for name in ('initial.pt','middle.pt','io_restart.pt','io_weights.pt','io_predictions.npz'):
            path=benchmark/'probes'/arm/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'authenticated by original review')
    def load_launch(path,*,worker=False):
        assert path==benchmark and worker;calls.append('launch_worker');return launch
    def load(path,*,worker=False):
        assert path==benchmark and worker;calls.append('prepared_worker');return prepared
    def review(path):
        assert path==benchmark;calls.append('raw_review');return summary
    backend=SimpleNamespace(P=SimpleNamespace(load_launch=load_launch,load=load,review=review,task=lambda arm:dict(P.TASK)),
        C=SimpleNamespace(recipe=C.recipe,SCIENCE=copy.deepcopy(C.SCIENCE)),scoped_source={'engine.py':'unchanged'})
    return benchmark,launch,prepared,summary,backend,calls


def test_reauthenticates_with_original_protocol_without_writes(admitted):
    path,_,_,_,backend,calls=admitted;before=P.inventory(path)
    evidence,prepared=B.inspect_benchmark(path,backend)
    assert calls==['launch_worker','prepared_worker','raw_review'] and P.inventory(path)==before
    assert evidence['candidate_recommendation']['train_hours']==273
    assert evidence['legacy_control_policy']=='fresh' and evidence['new_control_training'] is False
    assert len(evidence['files'])==18 and evidence['parameters']==2501270
    assert prepared['parameters']['control']==2327462  # Donor metadata is not rewritten.


@pytest.mark.parametrize('change',[
    'failed','incomplete','wrong_platform','wrong_resources','wrong_count','wrong_task',
    'wrong_recipe','wrong_version','too_long','too_long_eval','float_hours','short_schedule',
])
def test_admission_rejects_incompatible_or_nonpassing_evidence(admitted,change):
    path,launch,prepared,summary,backend,_=admitted
    if change=='failed':summary['passed']=False
    elif change=='incomplete':summary['complete']=False
    elif change=='wrong_platform':launch['platform']='tigris'
    elif change=='wrong_resources':launch['resources']=dict(P.RESOURCES,gpus=1)
    elif change=='wrong_count':prepared['parameters']['routing']+=1
    elif change=='wrong_task':backend.P.task=lambda arm:dict(P.TASK,seed=202)
    elif change=='wrong_recipe':prepared['recipes']['ranger_full_v1']['weight_decay']+=0.01
    elif change=='wrong_version':backend.C.SCIENCE['version']='new math'
    elif change=='too_long':summary['models'][1]['train_hours']=481
    elif change=='too_long_eval':summary['models'][1]['evaluate_hours']=25
    elif change=='float_hours':summary['models'][1]['train_hours']=273.0
    elif change=='short_schedule':
        prepared['recipes']['ranger_full_v1']['total_steps']=200000
        backend.C.recipe=lambda:prepared['recipes']['ranger_full_v1']
    with pytest.raises(ValueError):B.inspect_benchmark(path,backend)


def test_cached_pass_cannot_override_original_raw_review_failure(admitted):
    path,_,_,summary,backend,_=admitted;assert summary['passed']
    def changed(*a):raise ValueError('Raw restart hash changed')
    backend.P.review=changed
    with pytest.raises(ValueError,match='Raw restart'):B.inspect_benchmark(path,backend)


def test_production_binds_frozen_controller_and_original_science_separately(admitted):
    path,_,_,_,backend,_=admitted;evidence,prepared=B.inspect_benchmark(path,backend)
    launch=P.hashed(dict(evidence=evidence,source_sha256='new frozen controller'))
    spec=B.production_spec(launch,evidence,prepared)
    assert spec['tasks']==[P.TASK] and spec['parameters']=={'routing':2501270}
    assert spec['production_arms']==['routing'] and spec['authorizes_control_training'] is False
    assert spec['source_sha256']=='original scientific source'
    assert spec['controller_source_sha256']=='new frozen controller'
    assert spec['control_mode']=='candidate_only' and spec['resources']['gpus']==2
    assert prepared['parameters']['control']==2327462 and launch['evidence']['legacy_control_policy']=='fresh'
    (path/'probes/routing/initial.pt').write_bytes(b'changed')
    updated,_=B.inspect_benchmark(path,backend)  # Even a permissive test backend cannot hide a changed raw file hash.
    with pytest.raises(ValueError,match='evidence changed'):B.production_spec(launch,updated,prepared)


def test_storage_only_owned_remaining_budget_and_four_gib_reserve(tmp_path,monkeypatch):
    output=tmp_path/'new';output.mkdir();(output/'existing').write_bytes(b'x'*32)
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=P.budget()+P.RESERVE-32))
    assert P.storage(output)==P.budget()+P.RESERVE-32
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=P.budget()+P.RESERVE-33))
    with pytest.raises(OSError,match='owned headroom'):P.storage(output)


def _sources(root):
    for package in P.SOURCE_PACKAGES:
        directory=root/package;directory.mkdir(parents=True);(directory/'__init__.py').write_text('')
    for module in ('protocol','runtime','engine','submission','config'):
        (root/'part_ev_depth_routing'/f'{module}.py').write_text('fixture=True\n')
    for name in P.EXTRA_SOURCES:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# fixture\n')


def test_backend_imports_frozen_scientific_modules_not_live_checkout(tmp_path):
    donor=tmp_path/'donor';controller=tmp_path/'controller';_sources(donor/'source');_sources(controller)
    code=('import json; from part_ev_routing_candidate import backend as B; '
        f'b=B.bootstrap({str(donor)!r},{str(controller)!r}); '
        'print(b.P.__file__); print(b.E.__file__)')
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,check=True)
    assert str(donor/'source/part_ev_depth_routing/protocol.py') in result.stdout
    assert str(donor/'source/part_ev_depth_routing/engine.py') in result.stdout
    (controller/'part_ev_depth_routing/engine.py').write_text('changed math\n')
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert result.returncode!=0 and 'Vetted execution source differs' in result.stderr


def test_bootstrap_rejects_cached_live_scientific_module(tmp_path):
    donor=tmp_path/'donor';controller=tmp_path/'controller';_sources(donor/'source');_sources(controller)
    code=('import sys, types; from part_ev_routing_candidate import backend as B; '
        'm=types.ModuleType("part_ev_depth_routing.protocol"); '
        f'm.__file__={str(controller/"part_ev_depth_routing/protocol.py")!r}; '
        'sys.modules[m.__name__]=m; '
        f'B.bootstrap({str(donor)!r},{str(controller)!r})')
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert result.returncode!=0 and 'Mixed live/frozen scientific imports' in result.stderr
