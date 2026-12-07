import copy
from types import SimpleNamespace
from pathlib import Path
import subprocess
import sys
import pytest
from part_ev_decay_candidate import backend as B,protocol as P
from part_ev_decay_hypotheses import config as C


@pytest.fixture
def prepared(tmp_path):
    root=tmp_path/'repo';benchmark=root/'checkpoints/part_ev_decay_hypotheses/prepared';benchmark.mkdir(parents=True)
    calls=[]
    launch=P.hashed(dict(platform='tigris',resources=P.RESOURCES,python=P.RESOURCES['python'],auto_production=False,
        max_train_hours=480,max_evaluate_hours=24,science_sha256=C.science_hash(),
        account='reu-aisocial',repo=str(root),control_mode='fresh'))
    spec=P.hashed(dict(parameters={'control':2327462,'decay':P.PARAMETERS},
        recipes={'ranger_full_v1':C.recipe()},source_sha256='frozen source',inventory={},
        data_config_sha256='yaml',data_contents_sha256='data',environment={'unchanged':True}))
    summary=dict(passed=True,complete=True,runtime={'gpu':{'name':'GH200'}},
        models=[dict(arm='control',train_hours=80,evaluate_hours=2),dict(arm='decay',parameters=P.PARAMETERS,train_hours=200,evaluate_hours=3)])
    rows=[dict(phase=p,job=j,status='recorded',cluster='tigris',request=[]) for p,j in
        [('prepare','1351042'),('benchmark','1351043'),('summary','1351044')]]
    rows[-1]['request']=['sbatch','--job-name=evdh_tigris_summary','--partition=tigris','--dependency=afterany:1351043',
        str(benchmark/'source/sbatch/run_part_ev_decay_hypotheses.sh'),str(benchmark),'summary']
    for name,row in [('launch.json',launch),('campaign.json',spec),('pipeline_submissions.json',rows),
            ('source_manifest.json',{}),('data_contents.json',{}),('native_control_identity.json',{})]:P.write(benchmark/name,row)
    def review(path):calls.append('raw_review');return summary
    backend=SimpleNamespace(P=SimpleNamespace(load_launch=lambda *a,**k:launch,load=lambda *a,**k:spec,
            review=review,task=lambda arm:dict(P.TASK)),S=SimpleNamespace(journal=lambda *a:rows),
        C=SimpleNamespace(recipe=C.recipe,SCIENCE=copy.deepcopy(C.SCIENCE)),scoped_source={'engine.py':'unchanged'})
    return benchmark,launch,spec,summary,rows,backend,calls


def benchmark_files(path,summary):
    P.write(path/'benchmark.json',summary)
    for arm in ('control','decay'):
        P.write(path/'raw'/f'{arm}.json',{'arm':arm})
        for n in ('initial.pt','middle.pt','io_restart.pt','io_weights.pt','io_predictions.npz'):
            file=path/'probes'/arm/n;file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(b'original review verifies these')


def test_prepared_attachment_does_not_assume_benchmark_completion(prepared):
    path,_,_,_,_,backend,calls=prepared;before=P.inventory(path)
    pending,spec=B.inspect_pending(path,backend,'1351044')
    assert pending['authorizes_training'] is False and pending['summary_job']=='1351044'
    assert not calls and 'candidate_recommendation' not in pending and P.inventory(path)==before
    assert not (path/'benchmark.json').exists()


@pytest.mark.parametrize('change',['platform','resources','task','count','version','recipe','schedule','auto','summary','journal','command','dependency'])
def test_wrong_prepared_contract_or_summary_is_rejected(prepared,change):
    path,launch,spec,_,rows,b,_=prepared
    if change=='platform':launch['platform']='sporc'
    elif change=='resources':launch['resources']=dict(P.RESOURCES,gpus=2)
    elif change=='task':b.P.task=lambda arm:dict(P.TASK,seed=202)
    elif change=='count':spec['parameters']['decay']+=1
    elif change=='version':b.C.SCIENCE['version']='different model'
    elif change=='recipe':spec['recipes']['ranger_full_v1']['weight_decay']+=.01
    elif change=='schedule':
        spec['recipes']['ranger_full_v1']['total_steps']=200000;b.C.recipe=lambda:spec['recipes']['ranger_full_v1']
    elif change=='auto':launch['auto_production']=True
    elif change=='summary':rows[-1]['job']='wrong'
    elif change=='journal':rows.pop(0)
    elif change=='command':rows[-1]['request'][-2]='foreign'
    elif change=='dependency':rows[-1]['request'][3]='--dependency=afterany:wrong'
    with pytest.raises(ValueError):B.inspect_pending(path,b,'1351044')


def test_dispatch_rechecks_raw_and_creates_only_candidate_spec_without_donor_mutation(prepared):
    path,_,_,summary,_,b,calls=prepared;benchmark_files(path,summary)
    before=P.inventory(path);pending,_=B.inspect_pending(path,b,'1351044')
    evidence,spec=B.inspect_benchmark(path,b,'1351044');assert calls==['raw_review']
    launch=P.hashed(dict(pending=pending,source_sha256='new controller'))
    production=B.production_spec(launch,evidence,spec)
    assert production['tasks']==[P.TASK] and production['parameters']=={'decay':2788358}
    assert production['production_arms']==['decay'] and production['authorizes_control_training'] is False
    assert production['resources']['gpus']==1 and production['source_sha256']=='frozen source'
    assert production['controller_source_sha256']=='new controller' and P.inventory(path)==before
    (path/'probes/decay/initial.pt').write_bytes(b'changed')
    changed,_=B.inspect_benchmark(path,b,'1351044')
    assert B.production_spec(launch,changed,spec)!=production
    P.write(path/'campaign.json',{'changed':True})
    changed,_=B.inspect_benchmark(path,b,'1351044')
    with pytest.raises(ValueError,match='changed since'):B.production_spec(launch,changed,spec)


@pytest.mark.parametrize('change',['failed','incomplete','too_long','too_long_eval','float_hours','raw_hash'])
def test_future_dispatch_never_uses_a_cached_slurm_success_as_admission(prepared,change):
    path,_,_,summary,_,b,_=prepared;benchmark_files(path,summary)
    if change=='failed':summary['passed']=False
    elif change=='incomplete':summary['complete']=False
    elif change=='too_long':summary['models'][1]['train_hours']=481
    elif change=='too_long_eval':summary['models'][1]['evaluate_hours']=25
    elif change=='float_hours':summary['models'][1]['train_hours']=200.0
    elif change=='raw_hash':
        def reject(*a):raise ValueError('Raw restart hash changed')
        b.P.review=reject
    with pytest.raises(ValueError):B.inspect_benchmark(path,b,'1351044')


def _sources(root):
    for package in P.SOURCE_PACKAGES:
        directory=root/package;directory.mkdir(parents=True);(directory/'__init__.py').write_text('')
    for module in ('protocol','runtime','engine','submission','config'):(root/'part_ev_decay_hypotheses'/f'{module}.py').write_text('fixture=True\n')
    for name in P.EXTRA_SOURCES:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# fixture\n')


def test_bootstrap_only_loads_admitted_donor_science_and_rejects_new_math(tmp_path):
    donor=tmp_path/'donor';controller=tmp_path/'controller';_sources(donor/'source');_sources(controller)
    code=('from part_ev_decay_candidate import backend as B; '
        f'b=B.bootstrap({str(donor)!r},{str(controller)!r}); print(b.E.__file__)')
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,check=True)
    assert str(donor/'source/part_ev_decay_hypotheses/engine.py') in result.stdout
    (controller/'part_ev_decay_hypotheses/engine.py').write_text('different math')
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert result.returncode!=0 and 'Vetted execution source differs' in result.stderr


def test_storage_uses_only_remaining_owned_budget_plus_reserve(tmp_path,monkeypatch):
    output=tmp_path/'output';output.mkdir();(output/'file').write_bytes(b'x'*32)
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=P.budget()+P.RESERVE-32))
    assert P.storage(output)==P.budget()+P.RESERVE-32
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=P.budget()+P.RESERVE-33))
    with pytest.raises(OSError,match='owned headroom'):P.storage(output)
