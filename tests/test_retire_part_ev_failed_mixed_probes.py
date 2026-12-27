"""Exact failed-run byte fixtures; never access real jobs, tensors or datasets."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from scripts import retire_part_ev_failed_mixed_probes as M
from scripts import cleanup_sporc_inactive_payloads as C


def put(path,data=b'fixture bytes'):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);return path


def sealed(path,row):
    value=C.seal(row);put(path,json.dumps(value).encode());return value


def change(path,**values):
    row=C.read_json(path);row.pop('content_hash',None);row.update(values);return sealed(path,row)


def fixture(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();(repo/'diagnostics').mkdir()
    old=repo/'checkpoints'/M.TARGET;new=repo/'checkpoints'/M.SUCCESSOR
    for root in (old,new):
        launch=sealed(root/'launch.json',dict(schema=M.FAMILY+'_v1',repo=str(repo),output=str(root),
            platform='sporc',auto_production=False,source_sha256='a'*64,science_sha256='b'*64))
        spec=sealed(root/'campaign.json',dict(schema=M.FAMILY+'_v1',launch_sha256=launch['content_hash'],
            source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256']))
        sealed(root/'benchmark.json',dict(schema=M.FAMILY+'_v1',launch_sha256=launch['content_hash'],
            campaign_sha256=spec['content_hash'],source_sha256=launch['source_sha256'],
            science_sha256=launch['science_sha256'],complete=root==new,error=None if root==new else 'ENOSPC'))
        sealed(root/'summary.json',dict(schema=M.FAMILY+'_v1',passed=root==new,complete=root==new,
            authorizes_training=root==new))
        put(root/'source/run.sh',b'#!/bin/bash\n# retained code\n')
        put(root/'logs/benchmark.err',b'retained log')
        put(root/'pipeline_submissions.json',json.dumps([
            dict(phase=phase,status='recorded',job=str(i+100))
            for i,phase in enumerate(('prepare','benchmark','summary'))]).encode())
    for i in range(M.EXPECTED_FILES):put(old/f'probes/rank{i%2}/state_{i:03d}.pt',str(i).encode())
    for path in ('probes/metadata.json','probes/source/keep.pt','production/selected.pt','manual_allocation/state.pt'):
        # Old metadata/source must stay; all v2 files are outside deletion scope.
        put((old if path.startswith('probes/') else new)/path)
    put(new/'probes/required_admission.pt');put(repo/'datasets/events.root')
    put(repo/'diagnostics/current/results/evidence.pt')
    queue=dict(complete=True,errors=[],commands=[],rows=[dict(cluster='sporc',job_id='999',state='RUNNING',
        workdir=str(new),command=str(new/'source/run.sh'))])
    return repo,old,new,queue


def test_only_audited_probes_removed_no_payload_reads_and_active_successor_preserved(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path)
    before={p:p.read_bytes() for p in repo.rglob('*') if p.is_file()};original=Path.open
    def guard(path,*args,**kwargs):
        if path.suffix.lower() in C.PAYLOADS|{'.root'}:raise AssertionError('Payload content was opened: '+str(path))
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guard)
    review=M.preview(repo,queue);assert review['ready_for_removal'],review['blocking_errors']
    assert len(review['files'])==181 and len(review['successor_binding'])==4
    current=M.preview(repo,queue);journal=repo/'diagnostics/retired.applied.jsonl'
    assert M.apply(repo,review,current,journal)==sum(r['bytes'] for r in review['files'])
    monkeypatch.setattr(Path,'open',original)
    targets={repo/r['path'] for r in review['files']}
    for path,data in before.items():
        if path in targets:assert not path.exists()
        else:assert path.read_bytes()==data
    assert old.is_dir() and (old/'probes').is_dir() and (new/'probes/required_admission.pt').exists()
    assert json.loads(journal.read_text().splitlines()[-1])['event']=='complete'


@pytest.mark.parametrize('kind',['new_job','diagnostic_reference','runtime_reference','production',
    'unknown_submission','passed_old','missing_controller','changed_file','extra_file','missing_file',
    'failed_successor','incomplete_successor','changed_successor_binding','changed_old_metadata','hardlink'])
def test_fresh_audit_or_exact_preview_comparison_blocks_all_removal(tmp_path,kind):
    repo,old,new,queue=fixture(tmp_path);review=M.preview(repo,queue)
    target=repo/review['files'][0]['path']
    if kind=='new_job':queue['rows'].append(dict(cluster='sporc',job_id='1000',state='PENDING',workdir=str(old),command=str(old/'source/run.sh')))
    elif kind=='diagnostic_reference':put(repo/'diagnostics/later/request.json',json.dumps({'input':str(target)}).encode())
    elif kind=='runtime_reference':put(new/'source/reader.py',('from pathlib import Path\nx=Path('+repr(str(target))+').read_bytes()\n').encode())
    elif kind=='production':(old/'production').mkdir()
    elif kind=='unknown_submission':put(old/'pipeline_submissions.json',json.dumps([dict(phase='benchmark',status='unknown')]).encode())
    elif kind=='passed_old':change(old/'summary.json',passed=True)
    elif kind=='missing_controller':queue.update(complete=False,errors=['missing Tigris accounting'])
    elif kind=='changed_file':target.write_bytes(b'changed')
    elif kind=='extra_file':put(target.parent/'extra.pt')
    elif kind=='missing_file':target.unlink()
    elif kind=='failed_successor':change(new/'summary.json',passed=False,authorizes_training=False)
    elif kind=='incomplete_successor':change(new/'benchmark.json',complete=False)
    elif kind=='changed_successor_binding':change(new/'benchmark.json',source_sha256='c'*64)
    elif kind=='changed_old_metadata':change(old/'summary.json',note='metadata changed after preview')
    else:
        try:(old/'outside_link.pt').hardlink_to(target)
        except OSError as exc:pytest.skip('Hardlinks unavailable: '+str(exc))
    targets=[p for p in old.rglob('*.pt') if p.is_file()]
    current=M.preview(repo,queue);journal=repo/'diagnostics/not_written.jsonl'
    with pytest.raises(ValueError):M.apply(repo,review,current,journal)
    assert not journal.exists() and all(p.exists() for p in targets)


@pytest.mark.parametrize('path',['../escape.pt','/absolute.pt',
    'checkpoints/'+M.SUCCESSOR+'/probes/required_admission.pt',
    'checkpoints/'+M.TARGET+'/source/keep.pt','checkpoints/'+M.TARGET+'/probes/source/keep.pt'])
def test_forged_scope_cannot_remove_active_or_source_files(tmp_path,path):
    repo,old,new,queue=fixture(tmp_path);review=M.preview(repo,queue)
    row=deepcopy(review['files'][0]);row['path']=path
    with pytest.raises(ValueError,match='scope'):M.checked_file(repo,row)


def test_forged_duplicate_file_list_is_rejected_before_journal(tmp_path):
    repo,old,new,queue=fixture(tmp_path);review=M.preview(repo,queue)
    value={k:v for k,v in review.items() if k!='content_hash'}
    value['files']=[value['files'][0]]*M.EXPECTED_FILES;forged=C.seal(value)
    journal=repo/'diagnostics/not_written.jsonl'
    with pytest.raises(ValueError,match='Duplicate'):M.apply(repo,forged,deepcopy(forged),journal)
    assert not journal.exists()


def test_cli_preview_application_require_review_and_prevent_repeat(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert M.main(['--preview',str(path)])==0
    with pytest.raises(FileExistsError):M.main(['--preview',str(path)])
    with pytest.raises(SystemExit):M.main(['--apply-preview',str(path)])
    assert M.main(['--apply-preview',str(path),'--reviewed'])==0
    with pytest.raises(FileExistsError):M.main(['--apply-preview',str(path),'--reviewed'])
    assert not (repo/'diagnostics/.superseded_probe_retirement.lock').exists()


def test_partial_unlink_has_durable_intent_and_blocks_blind_retry(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert M.main(['--preview',str(path)])==0
    review=C.read_json(path);targets=[repo/r['path'] for r in review['files']];original=Path.unlink
    def interrupted(p,*args,**kwargs):
        if p==targets[1]:raise OSError('synthetic interruption')
        return original(p,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',interrupted)
    with pytest.raises(OSError,match='synthetic interruption'):M.main(['--apply-preview',str(path),'--reviewed'])
    assert not targets[0].exists() and all(p.exists() for p in targets[1:])
    events=[json.loads(s)['event'] for s in path.with_suffix('.applied.jsonl').read_text().splitlines()]
    assert events==['begin','unlink_intent','removed','unlink_intent']
    monkeypatch.setattr(C,'queues',lambda:pytest.fail('Query attempted after partial journal'))
    with pytest.raises(FileExistsError):M.main(['--apply-preview',str(path),'--reviewed'])


def test_shared_retirement_lock_blocks_concurrent_helper(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo)
    monkeypatch.setattr(C,'queues',lambda:pytest.fail('No query allowed while another helper owns lock'))
    with M.R.lock(repo):
        with pytest.raises(FileExistsError):M.main(['--preview',str(path)])
        assert not path.exists()


def test_successor_production_may_keep_writing_without_becoming_a_cleanup_target(tmp_path):
    repo,old,new,queue=fixture(tmp_path);review=M.preview(repo,queue)
    selected=put(new/'production/selected.pt',b'new selected weights')
    restart=put(new/'production/restart/generation_10.pt',b'new live restart')
    current=M.preview(repo,queue)
    assert current['ready_for_removal'],current['blocking_errors']
    M.apply(repo,review,current,repo/'diagnostics/retired.applied.jsonl')
    assert selected.read_bytes()==b'new selected weights' and restart.read_bytes()==b'new live restart'


def test_wrong_or_modified_preview_and_blocked_scan_cannot_apply(tmp_path,monkeypatch):
    repo,old,new,queue=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert M.main(['--preview',str(path)])==0
    change(path,schema='old_unrelated_cleanup_v1')
    with pytest.raises(ValueError,match='preview'):M.main(['--apply-preview',str(path),'--reviewed'])
    queue.update(complete=False,errors=['controller unreachable'])
    blocked=repo/'diagnostics/blocked.json'
    assert M.main(['--preview',str(blocked)])==2
    with pytest.raises(ValueError,match='preview'):M.main(['--apply-preview',str(blocked),'--reviewed'])
    assert len(list((old/'probes').glob('rank*/*.pt')))==181
