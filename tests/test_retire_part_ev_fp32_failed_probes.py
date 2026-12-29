"""Exact scoped byte fixtures and fake queues; no tensors, datasets or jobs loaded."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pytest
from scripts import retire_part_ev_fp32_failed_probes as M
from scripts import cleanup_sporc_inactive_payloads as C

TARGETS=tuple(M.EXPECTED)


def put(path,data=b'inert fixture'):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);return path


def sealed(path,row):
    value=C.seal(row);put(path,json.dumps(value).encode());return value


def change(path,**values):
    row=C.read_json(path);row.pop('content_hash',None);row.update(values);return sealed(path,row)


def fixture(tmp_path,monkeypatch,*,full=False):
    if not full:monkeypatch.setattr(M,'EXPECTED',dict(zip(TARGETS,(2,3))))
    repo=tmp_path/'repo';repo.mkdir();(repo/'diagnostics').mkdir()
    for i,relative in enumerate((*TARGETS,M.RETAINED,M.PROSPECTIVE)):
        root=repo/'checkpoints'/relative
        source=put(root/'source/run.sh',b'#!/bin/bash\n# retained source\n')
        manifest={'run.sh':hashlib.sha256(source.read_bytes()).hexdigest()}
        put(root/'source_manifest.json',json.dumps(manifest).encode())
        launch=sealed(root/'launch.json',dict(schema=M.FAMILY+'_v1',repo=str(repo),output=str(root),platform='sporc',
            auto_production=False,source_sha256=C.digest(manifest),science_sha256='b'*64))
        spec=sealed(root/'campaign.json',dict(schema=M.FAMILY+'_v1',launch_sha256=launch['content_hash'],
            source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256']))
        sealed(root/'benchmark.json',dict(schema=M.FAMILY+'_v1',launch_sha256=launch['content_hash'],
            campaign_sha256=spec['content_hash'],source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256'],
            job_id='22270092' if relative==M.RETAINED else str(200+i),complete=False,error='recorded failed benchmark'))
        sealed(root/'summary.json',dict(schema=M.FAMILY+'_v1',passed=False,complete=False,authorizes_training=False))
        put(root/'pipeline_submissions.json',json.dumps([dict(phase=p,status='recorded',job=str(100+i*10+k))
            for k,p in enumerate(('prepare','benchmark','summary'))]).encode())
        for n in range(M.EXPECTED.get(relative,2)):put(root/f'probes/rank{n%2}/state_{n:04d}.pt',str(n).encode())
        put(root/'logs/failure.err',b'retained failure')
    for relative in TARGETS:
        put(repo/'checkpoints'/relative/'probes/metadata.json',b'{"keep":true}')
        put(repo/'checkpoints'/relative/'probes/source/keep.pt')
    put(repo/'checkpoints'/M.PROSPECTIVE/'production/selected/best.pt')
    put(repo/'checkpoints'/M.PROSPECTIVE/'production/restart/latest.pt')
    put(repo/'diagnostics/core/request.json',b'{"synthetic":"retained"}')
    put(repo/'diagnostics/core/results/required.pt');put(repo/'datasets/events.root')
    root=repo/'checkpoints'/M.PROSPECTIVE
    queue=dict(complete=True,errors=[],commands=[],rows=[dict(cluster='sporc',job_id='999',state='RUNNING',
        name='current',workdir=str(root),command=str(root/'source/run.sh'))])
    return repo,queue


def test_fixed_scope_and_actual_993_file_preservation_without_payload_reads(tmp_path,monkeypatch):
    assert list(M.EXPECTED.values())==[479,514] and M.MAX_BYTES==8*2**30
    repo,queue=fixture(tmp_path,monkeypatch,full=True)
    before={p:p.read_bytes() for p in repo.rglob('*') if p.is_file()};original=Path.open
    def guard(path,*args,**kwargs):
        if path.suffix.lower() in C.PAYLOADS|{'.root'}:raise AssertionError('Opened payload content')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guard)
    review=M.preview(repo,queue);assert review['ready_for_removal'],review['blocking_errors']
    assert len(review['files'])==993
    current=M.preview(repo,queue);journal=repo/'diagnostics/retired.applied.jsonl'
    assert M.apply(repo,review,current,journal)==sum(r['bytes'] for r in review['files'])
    monkeypatch.setattr(Path,'open',original)
    removed={repo/r['path'] for r in review['files']}
    for path,data in before.items():
        if path in removed:assert not path.exists()
        else:assert path.read_bytes()==data
    assert all((repo/'checkpoints'/r/'probes').is_dir() for r in TARGETS)


@pytest.mark.parametrize('kind',['new_job','diagnostic_reference','queued_reference','unqueued_v4_reference',
    'live_source_reference','production','unknown_submission','passed_summary','missing_controller',
    'changed_file','new_file','missing_file','hardlink','changed_old_metadata','wrong_benchmark_binding',
    'changed_v3_source','changed_v3_metadata','changed_v3_probe','missing_v3_probe','missing_v3','wrong_v3_job'])
def test_changed_dependency_metadata_or_file_blocks_all_removal(tmp_path,monkeypatch,kind):
    repo,queue=fixture(tmp_path,monkeypatch);review=M.preview(repo,queue);target=repo/review['files'][0]['path']
    old=repo/'checkpoints'/TARGETS[0];v3=repo/'checkpoints'/M.RETAINED;v4=repo/'checkpoints'/M.PROSPECTIVE
    if kind=='new_job':queue['rows'].append(dict(cluster='tigris',job_id='1000',state='PENDING',name='old',workdir=str(old),command=str(old/'source/run.sh')))
    elif kind=='diagnostic_reference':put(repo/'diagnostics/new/request.json',json.dumps({'input':str(target)}).encode())
    elif kind=='queued_reference':put(v4/'source/reader.py',('INPUT='+repr(str(target))).encode())
    elif kind=='unqueued_v4_reference':queue['rows']=[];put(v4/'source/reader.py',('INPUT='+repr(str(target))).encode())
    elif kind=='live_source_reference':put(repo/M.FAMILY/'future.py',('INPUT='+repr(str(target))).encode())
    elif kind=='production':(old/'production').mkdir()
    elif kind=='unknown_submission':put(old/'pipeline_submissions.json',json.dumps([dict(phase='benchmark',status='unknown')]).encode())
    elif kind=='passed_summary':change(old/'summary.json',passed=True)
    elif kind=='missing_controller':queue.update(complete=False,errors=['controller unavailable'])
    elif kind=='changed_file':target.write_bytes(b'changed')
    elif kind=='new_file':put(target.parent/'extra.pt')
    elif kind=='missing_file':target.unlink()
    elif kind=='hardlink':
        try:(old/'external_link.pt').hardlink_to(target)
        except OSError as e:pytest.skip(str(e))
    elif kind=='changed_old_metadata':change(old/'summary.json',note='changed')
    elif kind=='wrong_benchmark_binding':change(old/'benchmark.json',launch_sha256='wrong')
    elif kind=='changed_v3_source':put(v3/'source/run.sh',b'changed source')
    elif kind=='changed_v3_metadata':change(v3/'summary.json',note='changed')
    elif kind=='changed_v3_probe':next((v3/'probes').rglob('*.pt')).write_bytes(b'changed')
    elif kind=='missing_v3_probe':
        for path in (v3/'probes').rglob('*.pt'):path.unlink()
    elif kind=='missing_v3':(v3/'benchmark.json').unlink()
    else:change(v3/'benchmark.json',job_id='wrong')
    remaining=[repo/r['path'] for r in review['files'] if (repo/r['path']).exists()]
    current=M.preview(repo,queue);journal=repo/'diagnostics/not_written.jsonl'
    with pytest.raises(ValueError):M.apply(repo,review,current,journal)
    assert not journal.exists() and all(p.exists() for p in remaining)


@pytest.mark.parametrize('name',['../escape.pt','/absolute.pt',
    'checkpoints/'+M.RETAINED+'/probes/keep.pt','checkpoints/'+M.PROSPECTIVE+'/production/selected/best.pt',
    'diagnostics/core/results/required.pt','checkpoints/'+TARGETS[0]+'/probes/source/keep.pt'])
def test_scope_escape_is_rejected(tmp_path,monkeypatch,name):
    repo,queue=fixture(tmp_path,monkeypatch);row=M.preview(repo,queue);record=deepcopy(row['files'][0]);record['path']=name
    with pytest.raises(ValueError,match='scope'):M.checked_file(repo,record)


def test_duplicate_and_modified_preview_cannot_apply(tmp_path,monkeypatch):
    repo,queue=fixture(tmp_path,monkeypatch);row=M.preview(repo,queue)
    value={k:v for k,v in row.items() if k!='content_hash'}
    value['files']=[value['files'][0]]*sum(M.EXPECTED.values());bad=C.seal(value)
    with pytest.raises(ValueError,match='Duplicate'):M.apply(repo,bad,deepcopy(bad),repo/'diagnostics/not_written.jsonl')
    assert not (repo/'diagnostics/not_written.jsonl').exists()


def test_cli_guards_ready_preview_reviewed_flag_and_repeat(tmp_path,monkeypatch):
    repo,queue=fixture(tmp_path,monkeypatch);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert M.main(['--preview',str(path)])==0
    with pytest.raises(FileExistsError):M.main(['--preview',str(path)])
    with pytest.raises(SystemExit):M.main(['--apply-preview',str(path)])
    assert M.main(['--apply-preview',str(path),'--reviewed'])==0
    monkeypatch.setattr(C,'queues',lambda:pytest.fail('Existing journal must block before queue queries'))
    with pytest.raises(FileExistsError):M.main(['--apply-preview',str(path),'--reviewed'])


def test_partial_unlink_has_durable_intent_and_blocks_retry(tmp_path,monkeypatch):
    repo,queue=fixture(tmp_path,monkeypatch);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert M.main(['--preview',str(path)])==0
    targets=[repo/r['path'] for r in C.read_json(path)['files']];original=Path.unlink
    def interrupted(p,*args,**kwargs):
        if p==targets[1]:raise OSError('synthetic interruption')
        return original(p,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',interrupted)
    with pytest.raises(OSError,match='synthetic interruption'):M.main(['--apply-preview',str(path),'--reviewed'])
    assert not targets[0].exists() and all(p.exists() for p in targets[1:])
    events=[json.loads(s)['event'] for s in path.with_suffix('.applied.jsonl').read_text().splitlines()]
    assert events==['begin','unlink_intent','removed','unlink_intent']
    with pytest.raises(FileExistsError):M.main(['--apply-preview',str(path),'--reviewed'])


def test_shared_lock_and_late_queue_query(tmp_path,monkeypatch):
    repo,queue=fixture(tmp_path,monkeypatch);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo)
    with M.R.lock(repo):
        with pytest.raises(FileExistsError):M.main(['--preview',str(path)])
    original=M.retained_binding;checked=[]
    def retained(root):value=original(root);checked.append(True);return value
    def late():
        assert checked==[True]
        queue.update(complete=False,errors=['newly unavailable controller']);return queue
    monkeypatch.setattr(M,'retained_binding',retained)
    assert not M.preview(repo,late)['ready_for_removal']


def test_torch_free_import_and_version():
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-B','-c',
        'import sys;from scripts import retire_part_ev_fp32_failed_probes;assert "torch" not in sys.modules'],
        cwd=root,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
