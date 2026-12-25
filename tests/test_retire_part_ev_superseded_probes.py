"""Synthetic archived byte files and queues; no tensors, datasets or RC access."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import pytest
from scripts import retire_part_ev_superseded_probes as R
from scripts import audit_part_ev_superseded_probes as A
from scripts import cleanup_sporc_inactive_payloads as C
from part_ev_geometry_diagnostic import protocol as P
from part_ev_geometry_diagnostic.policy import METHODS,SCHEMA,SCOPE,RESOURCES,ROLES,case_names


def put(path,data=b'fixture bytes, never tensor-loaded'):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);return path


def sealed(path,row):
    P.write(path,P.sealed(row));return P.checked(path)


def ref(root,path):
    return dict(file=path.relative_to(root).as_posix(),bytes=path.stat().st_size,sha256=P.sha(path))


def fixture(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();(repo/'diagnostics').mkdir();parents={}
    for relative in A.RUNS:
        root=repo/'checkpoints'/relative;family=relative.split('/')[0]
        put(root/'source/library.py',b'# inert source\n');manifest=P.inventory(root/'source')
        P.write(root/'source_manifest.json',manifest)
        launch=sealed(root/'launch.json',dict(schema=family+'_v1',output=str(root),repo=str(repo),platform='sporc',
            auto_production=False,python=sys.executable,source_sha256=P.digest(manifest),science_sha256='fixture'))
        spec=sealed(root/'campaign.json',dict(schema=family+'_v1',source_sha256=launch['source_sha256'],
            science_sha256='fixture',launch_sha256=launch['content_hash'],authorizes_training=False,environment={'fixture':True}))
        independent=[]
        for rank in (0,1):
            local=root/f'probes/local_rank{rank}';cases=[]
            for n in range(3):cases.append(ref(local,put(local/f'probes/gradient_{n}.pt')))
            shared=ref(local,put(local/'probes/shared.pt'))
            independent.append(dict(rank=rank,world_size=2,job_id='123',source_package=family.removesuffix('_sporc'),
                root=f'probes/local_rank{rank}',checks={'active_amp':dict(amp=True,cases=cases,shared_state=shared,forward_cases=[{}]*16)}))
        sealed(root/'benchmark.json',dict(schema=family+'_v1',source_sha256=launch['source_sha256'],
            science_sha256='fixture',campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],job_id='123',
            complete=False,checks=dict(independent=independent)))
        sealed(root/'summary.json',dict(schema=family+'_v1',passed=False,authorizes_training=False))
        P.write(root/'pipeline_submissions.json',[dict(phase=p,status='recorded',job=str(i+100))
            for i,p in enumerate(('prepare','benchmark','summary'))])
        put(root/'logs/old.err',b'retained historical failure\n');parents[relative]=root
    archive=repo/R.DIAGNOSTIC;source=archive/'source'
    names={'part_ev_geometry_diagnostic/'+n+'.py' for n in ('__init__','policy','protocol','compute','worker','runner')}
    names|={'scripts/run_part_ev_geometry_diagnostic.py','scripts/prepare_part_ev_geometry_diagnostic.py','part_ev_geometry_diagnostic/README.md'}
    for name in names:put(source/name,b'# fixture\n')
    shutil.copyfile(P.__file__,source/'part_ev_geometry_diagnostic/protocol.py')
    source_hash=P.digest(P.inventory(source));P.write(archive/'source_manifest.json',P.inventory(source));branches={}
    for relative,method in R.ARCHIVED.items():
        root=parents[relative];base=archive/'bases'/method;base.mkdir(parents=True)
        for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'):shutil.copyfile(root/name,base/name)
        shutil.copytree(root/'source',base/'source');benchmark=P.checked(root/'benchmark.json')
        refs=P.selected_refs(method,benchmark)
        for name in refs:
            dst=archive/'inputs'/method/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,dst)
        branches[method]=dict(original=str(root),source_sha256=P.checked(root/'launch.json')['source_sha256'],proofs=refs,
            metadata={n:P.sha(base/n) for n in ('launch.json','campaign.json','benchmark.json','source_manifest.json')})
    sealed(archive/'request.json',dict(schema=SCHEMA,output=str(archive),resources=RESOURCES,scope=SCOPE,
        methods=branches,source_sha256=source_hash,python=sys.executable))
    (archive/'results').mkdir();sealed(archive/'results/session.json',dict(schema=SCHEMA,device='cuda',scope=SCOPE,
        source_sha256=source_hash,job_id='999'))
    reports={}
    for method in METHODS:
        cases={name:dict(raw=ref(archive/'results',put(archive/'results'/method/(name+'.pt')))) for name in case_names()}
        sealed(archive/'results'/method/'report.json',dict(schema=SCHEMA,complete=True,method=method,scope=SCOPE,
            job_id='999',diagnostic_source_sha256=source_hash,source_sha256=branches[method]['source_sha256'],
            roles=list(ROLES),hardware=dict(device='actual_single_A100',environment_verified=True),cases=cases))
        reports[method]=dict(cases=cases)
    sealed(archive/'results/report.json',dict(schema=SCHEMA,complete=True,device='cuda',scope=SCOPE,
        source_sha256=source_hash,methods=reports))
    queue=dict(complete=True,errors=[],rows=[],commands=[])
    inventory=repo/'diagnostics/inventory.json';P.write(inventory,A.audit(repo,queue))
    return repo,queue,inventory,archive


def test_real_archive_reader_and_exact_file_cleanup_preserve_everything_else(tmp_path,monkeypatch):
    repo,queue,inventory,archive=fixture(tmp_path)
    keep=[put(repo/'checkpoints/part_ev_sparse_code_sporc/sparse_s101_geometry_mass_v1/probes/admission.pt'),
        put(repo/'checkpoints/part_ev_reciprocal_refinement_v2_sporc/failure/probes/core.pt'),put(repo/'datasets/sealed.root')]
    before={p:p.read_bytes() for p in repo.rglob('*') if p.is_file()};original=Path.open
    def guarded(path,*args,**kwargs):
        if path.suffix in C.PAYLOADS|{'.root'}:
            assert path.is_relative_to(archive),'Opened original tensor/dataset payload'
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guarded)
    review=R.preview(repo,inventory,queue);assert review['ready_for_removal'],review['blocking_errors']
    assert len(review['files'])==40 and review['archive']['copied_inputs']
    current=R.preview(repo,inventory,queue);journal=repo/'diagnostics/retired.applied.jsonl'
    assert R.apply(repo,review,current,journal)==sum(r['bytes'] for r in review['files'])
    monkeypatch.setattr(Path,'open',original)
    removed={repo/r['path'] for r in review['files']}
    for path,data in before.items():
        if path in removed:assert not path.exists()
        else:assert path.read_bytes()==data
    assert all(p.exists() for p in keep)
    P.load(archive)  # The actual archived reader still verifies after retirement.
    rows=[json.loads(s) for s in journal.read_text().splitlines()]
    assert rows[0]['event']=='begin' and rows[-1]['event']=='complete'
    assert sum(r['event']=='unlink_intent' for r in rows)==40
    assert sum(r['event']=='removed' for r in rows)==40


@pytest.mark.parametrize('kind',['copy_missing','copy_corrupt','readback_corrupt','incomplete_report','reader_changed',
    'wrong_parent','different_metadata','new_dependency','new_job','unknown_submission','production','passed_summary',
    'missing_controller','changed_file','extra_file','missing_file','old_inventory'])
def test_each_new_blocker_prevents_all_deletion(tmp_path,kind):
    repo,queue,inventory,archive=fixture(tmp_path);review=R.preview(repo,inventory,queue)
    target=repo/review['files'][0]['path'];copies=sorted((archive/'inputs').rglob('*.pt'))
    if kind=='copy_missing':copies[0].unlink()
    elif kind=='copy_corrupt':copies[0].write_bytes(b'corrupt')
    elif kind=='readback_corrupt':next((archive/'results').rglob('*.pt')).write_bytes(b'corrupt')
    elif kind=='reader_changed':(archive/'source/part_ev_geometry_diagnostic/protocol.py').write_bytes(b'corrupt')
    elif kind=='incomplete_report':
        p=archive/'results/report.json';row=P.checked(p);row.pop('content_hash');row['complete']=False;p.write_text(json.dumps(P.sealed(row)))
    elif kind=='wrong_parent':
        p=archive/'request.json';row=P.checked(p);row.pop('content_hash');row['methods']['sparse_code']['original']='wrong';p.write_text(json.dumps(P.sealed(row)))
    elif kind=='different_metadata':
        p=repo/'checkpoints'/A.RUNS[3]/'campaign.json';p.write_bytes(p.read_bytes()+b' ')
    elif kind=='new_dependency':
        put(repo/'diagnostics/new/request.json',json.dumps({'input':str(target)}).encode())
    elif kind=='new_job':
        root=repo/'checkpoints'/A.RUNS[0];script=put(root/'source/run.sh',b'#!/bin/bash\n')
        queue['rows'].append(dict(cluster='sporc',job_id='222',state='PENDING',workdir=str(root),command=str(script)))
    elif kind=='unknown_submission':
        p=repo/'checkpoints'/A.RUNS[0]/'pipeline_submissions.json';p.write_text(json.dumps([dict(phase='benchmark',status='unknown')]))
    elif kind=='production':(repo/'checkpoints'/A.RUNS[0]/'production').mkdir()
    elif kind=='passed_summary':
        p=repo/'checkpoints'/A.RUNS[0]/'summary.json';row=P.checked(p);row.pop('content_hash');row['passed']=True;p.write_text(json.dumps(P.sealed(row)))
    elif kind=='missing_controller':queue.update(complete=False,errors=['tigris unavailable'])
    elif kind=='changed_file':target.write_bytes(b'changed')
    elif kind=='extra_file':put(target.parent/'extra.pt')
    elif kind=='missing_file':target.unlink()
    else:
        row=P.read(inventory);row.pop('content_hash');row['schema']='wrong';inventory.write_text(json.dumps(P.sealed(row)))
    before={p for p in repo.rglob('*.pt') if p.is_file()}
    try:current=R.preview(repo,inventory,queue)
    except ValueError:current=None
    if current is not None:
        assert not current['ready_for_removal'],current
        with pytest.raises(ValueError):R.apply(repo,review,current,repo/'diagnostics/not_written.jsonl')
    assert all(p.exists() for p in before) and not (repo/'diagnostics/not_written.jsonl').exists()


def test_forged_file_scope_cannot_delete_retained_production(tmp_path):
    repo,queue,inventory,archive=fixture(tmp_path);review=R.preview(repo,inventory,queue)
    target=put(repo/'checkpoints/part_ev_sparse_code_sporc/sparse_s101_geometry_mass_v1/production/selected.pt')
    record=deepcopy(review['files'][0]);record.update(path=target.relative_to(repo).as_posix(),
        identity=C.identity(target.stat()),bytes=target.stat().st_size,allocated_bytes=getattr(target.stat(),'st_blocks',0)*512)
    review['files']=[record];review=C.seal({k:v for k,v in review.items() if k!='content_hash'})
    with pytest.raises(ValueError,match='scope'):
        R.apply(repo,review,deepcopy(review),repo/'diagnostics/not_written.jsonl')
    assert target.exists() and not (repo/'diagnostics/not_written.jsonl').exists()


def test_partial_journal_and_reviewed_flag_block_cli_before_any_deletion(tmp_path,monkeypatch):
    repo,queue,inventory,archive=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert R.main(['--preview',str(path),'--inventory',str(inventory)])==0
    assert not (repo/'diagnostics/.superseded_probe_retirement.lock').exists()
    with pytest.raises(SystemExit):R.main(['--apply-preview',str(path)])
    journal=path.with_suffix('.applied.jsonl');journal.write_text('previous or partial operation\n')
    def forbidden():raise AssertionError('No scheduler query after partial journal')
    monkeypatch.setattr(C,'queues',forbidden)
    with pytest.raises(FileExistsError):R.main(['--apply-preview',str(path),'--reviewed'])
    assert all((repo/r['path']).exists() for r in P.checked(path)['files'])


def test_cli_applies_only_ready_preview_then_refuses_repeat(tmp_path,monkeypatch):
    repo,queue,inventory,archive=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert R.main(['--preview',str(path),'--inventory',str(inventory)])==0
    assert R.main(['--apply-preview',str(path),'--reviewed'])==0
    assert not (repo/'diagnostics/.superseded_probe_retirement.lock').exists()
    with pytest.raises(FileExistsError):R.main(['--apply-preview',str(path),'--reviewed'])
    P.load(archive)


def test_actual_partial_unlink_leaves_durable_intent_and_blocks_blind_retry(tmp_path,monkeypatch):
    repo,queue,inventory,archive=fixture(tmp_path);path=repo/'diagnostics/preview.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    assert R.main(['--preview',str(path),'--inventory',str(inventory)])==0
    review=P.checked(path);targets=[repo/r['path'] for r in review['files']]
    original=Path.unlink
    def interrupted(target,*args,**kwargs):
        if target==targets[1]:raise OSError('synthetic interruption')
        return original(target,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',interrupted)
    with pytest.raises(OSError,match='synthetic interruption'):
        R.main(['--apply-preview',str(path),'--reviewed'])
    assert not targets[0].exists() and all(p.exists() for p in targets[1:])
    events=[json.loads(s) for s in path.with_suffix('.applied.jsonl').read_text().splitlines()]
    assert [r['event'] for r in events]==['begin','unlink_intent','removed','unlink_intent']
    assert not (repo/'diagnostics/.superseded_probe_retirement.lock').exists()
    with pytest.raises(FileExistsError):R.main(['--apply-preview',str(path),'--reviewed'])
    P.load(archive)


def test_existing_process_lock_blocks_a_second_retirement_and_is_not_removed(tmp_path):
    repo,queue,inventory,archive=fixture(tmp_path)
    with R.lock(repo):
        path=repo/'diagnostics/.superseded_probe_retirement.lock';before=path.read_bytes()
        with pytest.raises(FileExistsError):
            with R.lock(repo):raise AssertionError('Second helper entered the lock')
        assert path.read_bytes()==before
    assert not path.exists()
