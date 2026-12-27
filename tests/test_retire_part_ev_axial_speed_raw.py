"""Real original stdlib readers with inert raw files and fake current queues."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from scripts import retire_part_ev_axial_speed_raw as M
from scripts import cleanup_sporc_inactive_payloads as C


def put(path,data=b'inert fixture'):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);return path


def sealed(path,row):
    value=C.seal(row);put(path,json.dumps(value).encode());return value


def change(path,**values):
    row=C.read_json(path);row.pop('content_hash',None);row.update(values);return sealed(path,row)


def ref(root,name):
    path=put(root/'results'/name,name.encode())
    return dict(file=name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def fixture(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();(repo/'diagnostics').mkdir()
    base=repo/'checkpoints/part_ev_measurement_axial_sporc/axial_s101_mass_v1'
    original={'part_ev_measurement_axial_sporc/config.py':hashlib.sha256(b'# original\n').hexdigest()}
    launch=sealed(base/'launch.json',dict(schema='part_ev_measurement_axial_sporc_v1',platform='sporc',
        output=str(base),python=sys.executable,source_sha256=C.digest(original),science_sha256='science'))
    campaign=sealed(base/'campaign.json',dict(launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science_sha256='science',authorizes_training=False))
    sealed(base/'benchmark.json',dict(complete=True,job_id='22252922',campaign_sha256=campaign['content_hash'],
        launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],science_sha256='science'))
    put(base/'source_manifest.json',json.dumps(original).encode())
    put(base/'probes/keep.pt')
    for relative,reader,policy,job,module in ((M.TARGET,M.OLD,M.OK,M.OLD_JOB,'part_ev_axial_speed'),
                                            (M.SUCCESSOR,M.NEW,M.NK,M.NEW_JOB,'part_ev_axial_memory')):
        root=repo/relative
        put(root/'source/part_ev_measurement_axial_sporc/config.py',b'# original\n')
        for name in reader.FILES:put(root/'source'/name,b'# fixture\n')
        shutil.copyfile(reader.__file__,root/'source'/module/'protocol.py')
        manifest=reader.inventory(root/'source');overlay={name:manifest[name] for name in reader.FILES}
        put(root/'source_manifest.json',json.dumps(manifest).encode());metadata={}
        for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'):
            path=root/'base'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/name,path)
            metadata[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        request=sealed(root/'request.json',dict(schema=policy.SCHEMA,output=str(root),base=str(base),base_job='22252922',
            base_source_sha256=C.digest(original),metadata=metadata,source_sha256=C.digest(manifest),
            overlay=overlay,python=sys.executable,policy=policy.POLICY,policy_sha256=policy.POLICY_SHA256,
            resources=policy.RESOURCES,authorizes_training=False))
        args=['sbatch',str(root/'source/sbatch'/('run_'+module+'.sh')),str(root)]
        sealed(root/'submission.json',dict(status='recorded',job=job,diagnostic_sha256=request['content_hash'],
            request=args,request_sha256=C.digest(args)))
        header=dict(schema=policy.SCHEMA,request_sha256=request['content_hash'],source_sha256=request['source_sha256'],
            job=job,complete=True,diagnostic_passed=True,authorizes_training=False)
        if relative==M.TARGET:
            header.update(math={'raw':ref(root,'math.pt')},qualification=[{'raw':ref(root,'parity/rank0.pt')}],
                continuations={'tile_only':[{'split':ref(root,'continuation/split.pt')}]})
            put(root/'results/traces/profile.json',b'{"retained":"trace"}')
        else:
            phases=[]
            for phase in ('math','qualification','continuation'):
                name=phase+'_half';phases.append(dict(phase=phase,mode='half',repeat=None,phase_id=name))
                sealed(root/f'results/phases/{name}/result.json',dict(header,phase_id=name,status='complete',
                    raw=ref(root,'qualification/'+name+'.pt')))
            header.update(selected='half',phases=phases)
        sealed(root/'results/report.json',header);put(root/'logs/retained.log')
    half=repo/M.HALF
    put(half/'source/run.sh',b'#!/bin/bash\n');put(half/'probes/admission.pt')
    put(half/'production/restart/generation.pt');put(half/'production/selected/best.pt')
    put(repo/'datasets/events.root')
    queue=dict(complete=True,errors=[],commands=[],rows=[dict(cluster='sporc',job_id='1000',state='RUNNING',
        command=str(half/'source/run.sh'),workdir=str(half))])
    return repo,repo/M.TARGET,repo/M.SUCCESSOR,queue


def test_original_readers_hash_graph_and_delete_only_old_pt_files(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path)
    before={p:p.read_bytes() for p in repo.rglob('*') if p.is_file()};original=Path.open
    def guard(path,*args,**kwargs):
        if path.suffix in C.PAYLOADS|{'.root'}:
            assert path.is_relative_to(old/'results') or path.is_relative_to(new/'results'),'Opened retained campaign/dataset payload'
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guard)
    review=M.preview(repo,queue);assert review['ready_for_removal'],review['blocking_errors']
    assert len(review['files'])==len(review['retained_binding']['raw'])==3
    current=M.preview(repo,queue);journal=repo/'diagnostics/retired.applied.jsonl'
    assert M.apply(repo,review,current,journal)==sum(r['bytes'] for r in review['files'])
    monkeypatch.setattr(Path,'open',original)
    targets={repo/r['path'] for r in review['files']}
    for path,data in before.items():
        if path in targets:assert not path.exists()
        else:assert path.read_bytes()==data
    assert (old/'results/traces/profile.json').exists() and old.is_dir()
    M.NEW.load(new)


@pytest.mark.parametrize('kind',['live_job','request_reference','runtime_reference','prospective_reference',
    'missing_controller','corrupt_old_raw','missing_old_raw','unreported_old_raw','corrupt_new_raw',
    'missing_new_raw','changed_source','wrong_old_job','incomplete_old','failed_old','unknown_submission',
    'failed_successor','wrong_selection','changed_phase','production_marker','metadata_change','hardlink'])
def test_each_fresh_blocker_prevents_all_deletion(tmp_path,kind):
    repo,old,new,queue=fixture(tmp_path);review=M.preview(repo,queue);target=repo/review['files'][0]['path']
    if kind=='live_job':queue['rows'].append(dict(cluster='sporc',job_id=M.OLD_JOB,state='PENDING',command=str(old/'source/sbatch/run_part_ev_axial_speed.sh'),workdir=str(old)))
    elif kind=='request_reference':put(repo/'diagnostics/later/request.json',json.dumps({'old':str(target)}).encode())
    elif kind=='runtime_reference':put(repo/M.HALF/'source/reader.py',('INPUT='+repr(str(target))).encode())
    elif kind=='prospective_reference':
        queue['rows']=[];put(repo/M.HALF/'source/reader.py',('INPUT='+repr(str(target))).encode())
    elif kind=='missing_controller':queue.update(complete=False,errors=['Tigris unreachable'])
    elif kind=='corrupt_old_raw':target.write_bytes(b'corrupt')
    elif kind=='missing_old_raw':target.unlink()
    elif kind=='unreported_old_raw':put(old/'results/unknown.pt')
    elif kind=='corrupt_new_raw':next((new/'results').rglob('*.pt')).write_bytes(b'corrupt')
    elif kind=='missing_new_raw':next((new/'results').rglob('*.pt')).unlink()
    elif kind=='changed_source':put(old/'source/part_ev_axial_speed/policy.py',b'changed')
    elif kind=='wrong_old_job':change(old/'results/report.json',job='wrong')
    elif kind=='incomplete_old':change(old/'results/report.json',complete=False)
    elif kind=='failed_old':change(old/'results/report.json',diagnostic_passed=False)
    elif kind=='unknown_submission':change(old/'submission.json',status='unknown')
    elif kind=='failed_successor':change(new/'results/report.json',diagnostic_passed=False)
    elif kind=='wrong_selection':change(new/'results/report.json',selected='eager')
    elif kind=='changed_phase':change(new/'results/phases/math_half/result.json',source_sha256='wrong')
    elif kind=='production_marker':(old/'production').mkdir()
    elif kind=='metadata_change':change(old/'results/report.json',note='changed after preview')
    else:
        try:(old/'linked.pt').hardlink_to(target)
        except OSError as e:pytest.skip(str(e))
    current=M.preview(repo,queue);journal=repo/'diagnostics/not_written.jsonl'
    with pytest.raises(ValueError):M.apply(repo,review,current,journal)
    assert not journal.exists() and all((repo/r['path']).exists() for r in review['files']
        if kind!='missing_old_raw' or repo/r['path']!=target)


@pytest.mark.parametrize('name',['../escape.pt','/absolute.pt',M.SUCCESSOR+'/results/qualification/math_half.pt',
    M.TARGET+'/source/keep.pt',M.TARGET+'/results/traces/profile.json',M.HALF+'/production/selected/best.pt'])
def test_forged_scope_is_rejected(tmp_path,name):
    repo,old,new,queue=fixture(tmp_path);review=M.preview(repo,queue);record=deepcopy(review['files'][0]);record['path']=name
    with pytest.raises(ValueError,match='scope'):M.checked_target(repo,record)


def test_cli_rechecks_applies_and_blocks_repeat_and_partial_journals(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert M.main(['--preview',str(path)])==0
    with pytest.raises(FileExistsError):M.main(['--preview',str(path)])
    with pytest.raises(SystemExit):M.main(['--apply-preview',str(path)])
    assert M.main(['--apply-preview',str(path),'--reviewed'])==0
    monkeypatch.setattr(C,'queues',lambda:pytest.fail('No query allowed after existing journal'))
    with pytest.raises(FileExistsError):M.main(['--apply-preview',str(path),'--reviewed'])


def test_partial_unlink_retains_durable_intent_and_blocks_retry(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert M.main(['--preview',str(path)])==0
    records=C.read_json(path)['files'];targets=[repo/r['path'] for r in records];original=Path.unlink
    def interrupted(path,*args,**kwargs):
        if path==targets[1]:raise OSError('synthetic interruption')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',interrupted)
    with pytest.raises(OSError,match='synthetic interruption'):M.main(['--apply-preview',str(path),'--reviewed'])
    assert not targets[0].exists() and all(p.exists() for p in targets[1:])
    events=[json.loads(s)['event'] for s in path.with_suffix('.applied.jsonl').read_text().splitlines()]
    assert events==['begin','unlink_intent','removed','unlink_intent']
    with pytest.raises(FileExistsError):M.main(['--apply-preview',str(path),'--reviewed'])


def test_standard_library_import_and_version_without_torch():
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-B','-c',
        'import sys;from scripts import retire_part_ev_axial_speed_raw;assert "torch" not in sys.modules'],
        cwd=root,text=True,capture_output=True)
    assert result.returncode==0,result.stderr


def test_queue_is_queried_after_hashing_and_a_new_job_blocks_removal(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path);hashed=[];original=M.sha
    def hash_file(path,root):
        value=original(path,root)
        if path.suffix=='.pt':hashed.append(path)
        return value
    monkeypatch.setattr(M,'sha',hash_file)
    def latest_queue():
        assert len(hashed)==6
        queue['rows'].append(dict(cluster='sporc',job_id=M.OLD_JOB,state='PENDING',
            command=str(old/'source/sbatch/run_part_ev_axial_speed.sh'),workdir=str(old)))
        return queue
    row=M.preview(repo,latest_queue)
    assert not row['ready_for_removal'] and row['live_jobs']


def test_shared_process_lock_and_duplicate_preview_files_block_removal(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo)
    monkeypatch.setattr(C,'queues',lambda:pytest.fail('No scan permitted while another helper holds lock'))
    with M.R.lock(repo):
        with pytest.raises(FileExistsError):M.main(['--preview',str(path)])
    row=M.preview(repo,queue);value={k:v for k,v in row.items() if k!='content_hash'}
    value['files']=[value['files'][0]]*3;forged=C.seal(value)
    with pytest.raises(ValueError,match='Duplicate'):M.apply(repo,forged,deepcopy(forged),repo/'diagnostics/not_written.jsonl')
    assert not (repo/'diagnostics/not_written.jsonl').exists()


@pytest.mark.parametrize('name',['../outside.pt','/absolute.pt','./math.pt','source/keep.pt'])
def test_report_reference_path_escape_is_rejected(name):
    with pytest.raises(ValueError,match='reference'):
        M.references(dict(file=name,sha256='a'*64,bytes=10))
