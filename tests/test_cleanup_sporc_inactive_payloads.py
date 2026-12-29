"""Synthetic file/queue fixtures only; no actual campaigns or jobs touched."""
from copy import deepcopy
import json
from pathlib import Path
import os
import pytest
from scripts import cleanup_sporc_inactive_payloads as C

def put(root,name,data=b'payload'):
    path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);return path

def fixture(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();(repo/'diagnostics').mkdir()
    active='checkpoints/part_ev_sparse_code_sporc/new/source/worker.sh'
    command=put(repo,active,b'#!/bin/bash\npython main.py\n')
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/probes/keep.pt')
    run='checkpoints/part_retired_experiment/old/'
    files=[put(repo,run+'runs/candidate/seed_101/best_model_val.pt'),
        put(repo,run+'predictions/val0.npz'),put(repo,run+'probes/math.npy')]
    put(repo,run+'campaign.json',b'{"stored_accuracy":0.86}')
    put(repo,run+'source/model.py',b'# retained scientific definition\n')
    queue=dict(complete=True,errors=[],rows=[dict(job_id='101',name='pending',state='PENDING',cluster='sporc',
        workdir=str(command.parents[1]),command=str(command))],commands=[])
    return repo,queue,files

def test_preview_reads_no_payloads_and_metadata_source_survive_apply(tmp_path,monkeypatch):
    repo,queue,files=fixture(tmp_path);original=Path.open
    def guard(path,*args,**kwargs):
        assert path.suffix not in C.PAYLOADS,'Opened tensor/array payload'
        return original(path,*args,**kwargs)
    before={p:p.read_bytes() for p in repo.rglob('*') if p.is_file()}
    monkeypatch.setattr(Path,'open',guard)
    review=C.preview(repo,queue);assert review['ready_for_removal'] and len(review['files'])==3
    assert all(p.exists() for p in files)
    current=C.preview(repo,queue);journal=repo/'diagnostics/applied.jsonl'
    assert C.remove_reviewed(repo,review,current,journal)==sum(len(before[p]) for p in files)
    monkeypatch.setattr(Path,'open',original)
    for path,data in before.items():
        if path in files:assert not path.exists()
        else:assert path.read_bytes()==data
    events=[json.loads(line) for line in journal.read_text().splitlines()]
    assert events[0]['event']=='begin' and events[-1]['event']=='complete'
    assert len([r for r in events if r['event']=='removed'])==3
    assert all(p.parent.is_dir() for p in files)

@pytest.mark.parametrize('family',[
    'part_ev_measurement_axial_sporc','part_ev_sparse_code_sporc',
    'part_ev_mixed_orthogonal_sporc','part_ev_reciprocal_refinement_sporc',
    'part_ev_reciprocal_refinement_v2','part_ev_reciprocal_refinement_v2_sporc',
    'part_ev_measurement_axial_half_sporc','part_ev_reciprocal_v2_fp32_sporc','part_ev_relational_compiled_sporc',
    'part_ev_layerwise_ddp','part_ev_rejection_eval','part_ev_relational_template_gh200'])
def test_planned_and_reference_families_protected_even_without_live_jobs(tmp_path,family):
    repo,queue,files=fixture(tmp_path);queue['rows']=[]
    keep=put(repo,f'checkpoints/{family}/any_unqueued_run/probes/original.pt')
    plan=C.preview(repo,queue)
    assert plan['ready_for_removal'] and family in plan['protected']
    assert keep.relative_to(repo).as_posix() not in {r['path'] for r in plan['files']}

@pytest.mark.parametrize('cluster,state',[('sporc','RUNNING'),('tigris','PENDING')])
def test_live_job_in_any_family_protects_it_on_both_clusters(tmp_path,cluster,state):
    repo,queue,files=fixture(tmp_path)
    command=put(repo,'checkpoints/part_retired_experiment/old/source/run.sh')
    queue['rows'].append(dict(cluster=cluster,state=state,job_id='102',workdir=str(command.parents[1]),command=str(command),name='job'))
    plan=C.preview(repo,queue)
    assert 'part_retired_experiment' in plan['protected'] and not plan['files']

def test_pending_diagnostic_and_transitive_metadata_keep_dependencies(tmp_path):
    repo,queue,files=fixture(tmp_path)
    put(repo,'checkpoints/part_parent_archive/parent.pt')
    put(repo,'checkpoints/part_parent_archive/metadata.json',json.dumps({'benchmark':str(files[0])}).encode())
    command=put(repo,'diagnostics/current_v3/worker.sh',('load '+str(repo/'checkpoints/part_parent_archive')).encode())
    queue['rows'].append(dict(cluster='sporc',state='PENDING',job_id='103',workdir=str(repo),command=str(command),name='diag'))
    plan=C.preview(repo,queue)
    assert not plan['files']
    assert {'part_parent_archive','part_retired_experiment'}<=plan['protected'].keys()
    assert len(plan['dependency_edges'])==2

@pytest.mark.parametrize('kind',['missing_controller','unknown_wrapper','missing_script'])
def test_incomplete_dependency_evidence_blocks_all_removal(tmp_path,kind):
    repo,queue,files=fixture(tmp_path)
    if kind=='missing_controller':queue.update(complete=False,errors=['tigris unreachable'])
    elif kind=='unknown_wrapper':
        script=put(repo,'sbatch/opaque.sh')
        queue['rows'][0].update(command=str(script),workdir=str(repo))
    else:queue['rows'][0]['command']=str(repo/'missing.sh')
    plan=C.preview(repo,queue)
    assert not plan['ready_for_removal'] and plan['blocking_errors']
    with pytest.raises(ValueError):C.remove_reviewed(repo,plan,plan,repo/'diagnostics/no.jsonl')
    assert all(p.exists() for p in files)

@pytest.mark.parametrize('change',['modified','new','missing','new_job','new_dependency'])
def test_changed_preview_stops_before_any_unlink(tmp_path,change):
    repo,queue,files=fixture(tmp_path);review=C.preview(repo,queue)
    if change=='modified':files[0].write_bytes(b'new contents')
    elif change=='new':put(repo,'checkpoints/part_retired_experiment/old/new.pt')
    elif change=='missing':files[0].unlink()
    elif change=='new_job':
        command=put(repo,'checkpoints/part_retired_experiment/old/source/run.sh')
        queue['rows'].append(dict(cluster='tigris',state='PENDING',job_id='104',name='new',workdir=str(command.parents[1]),command=str(command)))
    else:put(repo,'checkpoints/part_ev_sparse_code_sporc/new/upstream.json',json.dumps({'resume':str(files[0])}).encode())
    current=C.preview(repo,queue)
    with pytest.raises(ValueError):C.remove_reviewed(repo,review,current,repo/'diagnostics/no.jsonl')
    assert files[1].exists() and files[2].exists()
    assert not (repo/'diagnostics/no.jsonl').exists()

@pytest.mark.parametrize('change',['digest','escape','protected','existing_journal'])
def test_forged_or_repeated_removal_cannot_delete(tmp_path,change):
    repo,queue,files=fixture(tmp_path);review=C.preview(repo,queue);current=deepcopy(review)
    journal=repo/'diagnostics/no.jsonl'
    if change=='digest':review['files'][0]['bytes']+=1
    elif change=='escape':
        for row in (review,current):row['files'][0]['path']='../elsewhere.pt';row['content_hash']=C.digest({k:v for k,v in row.items() if k!='content_hash'})
    elif change=='protected':
        current['protected']['part_retired_experiment']=['new protected input'];current['content_hash']=C.digest({k:v for k,v in current.items() if k!='content_hash'})
    else:journal.write_text('previous operation\n')
    with pytest.raises((ValueError,FileExistsError)):
        C.remove_reviewed(repo,review,current,journal)
    assert all(p.exists() for p in files)

def test_hardlinked_payload_gets_no_reclaim_credit(tmp_path):
    repo,queue,files=fixture(tmp_path)
    os.link(files[0],repo/'diagnostics/retained-link.pt')
    plan=C.preview(repo,queue)
    assert plan['ready_for_removal'] and len(plan['files'])==2
    assert any(r['reason'].startswith('multiply linked') for r in plan['kept'])
    assert files[0].relative_to(repo).as_posix() not in {r['path'] for r in plan['files']}

def test_even_payload_shaped_source_assets_are_preserved(tmp_path):
    repo,queue,files=fixture(tmp_path)
    keep=[put(repo,f'checkpoints/part_retired_experiment/old/{name}/fixture.pt') for name in C.SOURCE_DIRS]
    review=C.preview(repo,queue)
    assert len(review['files'])==3 and review['ready_for_removal']
    C.remove_reviewed(repo,review,C.preview(repo,queue),repo/'diagnostics/apply.jsonl')
    assert all(p.exists() for p in keep)

def test_source_and_candidate_symlinks_block_without_following(tmp_path):
    repo,queue,files=fixture(tmp_path)
    target=repo/'checkpoints/part_retired_experiment/old/symlink.pt'
    try:target.symlink_to(repo/'checkpoints/part_ev_sparse_code_sporc/new/probes/keep.pt')
    except OSError:pytest.skip('Symlink privilege unavailable')
    plan=C.preview(repo,queue)
    assert not plan['ready_for_removal'] and plan['blocking_errors']

def test_cli_refuses_wrong_computer_before_deletion(tmp_path):
    with pytest.raises(ValueError,match='Restricted'):
        C.main(['--preview',str(tmp_path/'report.json')])
    assert not (tmp_path/'report.json').exists()

def test_posted_source_names_and_manifests_are_not_payload_dependencies(tmp_path):
    repo,queue,files=fixture(tmp_path);root=repo/'checkpoints/part_ev_sparse_code_sporc/new'
    put(repo,str((root/'source/protocol.py').relative_to(repo)),b'''
from part_retired_experiment import model
SOURCE_PACKAGES=('part_retired_experiment',)
def validate(output,repo):
    return output.parent == repo/'checkpoints'/'part_ev_sparse_code_sporc'
''')
    put(repo,str((root/'source_manifest.json').relative_to(repo)),json.dumps({
        'part_retired_experiment/checkpoints.py':'a'*64,
        'checkpoints/part_retired_experiment/old/source/library.py':'b'*64}).encode())
    put(repo,str((root/'launch.json').relative_to(repo)),json.dumps({
        'output':str(root),'packages':['part_retired_experiment'],
        'source':{'part_retired_experiment/model.py':'c'*64}}).encode())
    plan=C.preview(repo,queue)
    assert plan['ready_for_removal'] and len(plan['files'])==3
    assert 'part_retired_experiment' not in plan['protected']
    assert not any(p.endswith('source_manifest.json') for p in plan['dependency_files'])

def test_only_actual_campaign_is_scanned_not_required_historical_siblings(tmp_path,monkeypatch):
    repo,queue,files=fixture(tmp_path)
    old=put(repo,'checkpoints/part_ev_sparse_code_sporc/obsolete/source/large.json',b'x'*1000)
    monkeypatch.setattr(C,'MAX_TEXT',128)
    plan=C.preview(repo,queue)
    assert plan['ready_for_removal'] and len(plan['files'])==3
    assert old.relative_to(repo).as_posix() not in plan['dependency_files']

def test_reference_code_and_tests_are_kept_but_not_executed_input_roots(tmp_path):
    repo,queue,files=fixture(tmp_path)
    ref=C.REFERENCE_RUNS[0]
    old=put(repo,'checkpoints/'+ref+'/source/tests/test_old.py',
        ('x="'+str(files[0])+'"\n').encode())
    put(repo,'checkpoints/'+ref+'/report.json',b'{"stored_result":0.86}')
    plan=C.preview(repo,queue)
    assert plan['ready_for_removal'] and 'part_retired_experiment' not in plan['protected']
    assert old.relative_to(repo).as_posix() not in plan['dependency_files']

def test_real_reference_metadata_inputs_remain_protected(tmp_path):
    repo,queue,files=fixture(tmp_path)
    put(repo,'checkpoints/'+C.REFERENCE_RUNS[0]+'/inputs.json',json.dumps({'weights':str(files[0])}).encode())
    plan=C.preview(repo,queue)
    assert 'part_retired_experiment' in plan['protected'] and not plan['files']

@pytest.mark.parametrize('expression',[
    "repo/'checkpoints'/'part_retired_experiment'/'old'/'weights.pt'",
    "Path('checkpoints','part_retired_experiment','old','weights.pt')",
    "repo.joinpath('checkpoints','part_retired_experiment','old','weights.pt')",
    "os.path.join(repo,'checkpoints','part_retired_experiment','old','weights.pt')",
    "f'{repo}/checkpoints/part_retired_experiment/old/weights.pt'",
    "ROOT/'checkpoints'/FAMILY/'old'/'weights.pt'",
])
def test_concrete_python_path_constructions_protect_real_inputs(tmp_path,expression):
    repo,queue,files=fixture(tmp_path)
    body="FAMILY='part_retired_experiment'\nROOT=Path(__file__).parent\nweights="+expression+'\n'
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/source/load.py',body.encode())
    plan=C.preview(repo,queue)
    assert 'part_retired_experiment' in plan['protected'] and not plan['files']

@pytest.mark.parametrize('kind',['python','json'])
def test_relative_external_input_paths_are_protected(tmp_path,kind):
    repo,queue,files=fixture(tmp_path)
    if kind=='json':
        name='checkpoints/part_ev_sparse_code_sporc/new/upstream.json'
        body=json.dumps({'weights':'../../part_retired_experiment/old/runs/candidate/seed_101/best_model_val.pt'})
    else:
        name='checkpoints/part_ev_sparse_code_sporc/new/source/load.py'
        body="weights=trusted_load('../../part_retired_experiment/old/last.pt')\n"
    put(repo,name,body.encode());plan=C.preview(repo,queue)
    assert 'part_retired_experiment' in plan['protected'] and not plan['files']

def test_json_root_relative_file_descriptor_is_an_input(tmp_path):
    repo,queue,files=fixture(tmp_path)
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/input.json',json.dumps({
        'root':str(repo/'checkpoints'),'relative_file':'part_retired_experiment/old/last.pt'}).encode())
    plan=C.preview(repo,queue)
    assert 'part_retired_experiment' in plan['protected'] and not plan['files']

def test_checkpoint_hash_map_is_not_misclassified_as_source_inventory(tmp_path):
    repo,queue,files=fixture(tmp_path)
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/input.json',json.dumps({'source':{str(files[0]):'a'*64}}).encode())
    plan=C.preview(repo,queue)
    assert 'part_retired_experiment' in plan['protected'] and not plan['files']

def test_upstream_campaign_metadata_does_not_scan_its_unrelated_sibling_source(tmp_path,monkeypatch):
    repo,queue,files=fixture(tmp_path)
    keep=put(repo,'checkpoints/part_parent_archive/relevant/last.pt')
    put(repo,'checkpoints/part_parent_archive/relevant/inputs.json',json.dumps({'checkpoint':str(files[0])}).encode())
    noise=put(repo,'checkpoints/part_parent_archive/unrelated/source/noise.json',b'x'*1000)
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/input.json',json.dumps({'upstream':str(keep)}).encode())
    monkeypatch.setattr(C,'MAX_TEXT',256)
    plan=C.preview(repo,queue)
    assert not plan['blocking_errors'] and 'part_retired_experiment' in plan['protected']
    assert noise.relative_to(repo).as_posix() not in plan['dependency_files']

def test_dependency_limit_aborts_once_without_reading_rest(tmp_path,monkeypatch):
    repo,queue,files=fixture(tmp_path)
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/oversize.json',b'x'*1000)
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/zz_more.json',b'not read')
    monkeypatch.setattr(C,'MAX_SCAN',100)
    plan=C.preview(repo,queue)
    assert not plan['ready_for_removal'] and len(plan['blocking_errors'])==1
    assert 'two-GiB text bound at' in plan['blocking_errors'][0]
    assert plan['dependency_text_bytes']<=100
    assert not any(p.endswith('zz_more.json') for p in plan['dependency_files'])
    assert all(p.exists() for p in files)

@pytest.mark.parametrize('schema',['sporc_inactive_payload_cleanup_v1','sporc_inactive_payload_cleanup_v2',
    'sporc_inactive_payload_cleanup_v3'])
def test_older_preview_cannot_be_applied_by_corrected_helper(tmp_path,schema):
    repo,queue,files=fixture(tmp_path);current=C.preview(repo,queue);old=deepcopy(current)
    old['schema']=schema
    old['content_hash']=C.digest({k:v for k,v in old.items() if k!='content_hash'})
    with pytest.raises(ValueError,match='authority'):
        C.remove_reviewed(repo,old,current,repo/'diagnostics/no.jsonl')
    assert all(p.exists() for p in files)

def test_archived_source_provenance_does_not_activate_old_tests_and_launchers(tmp_path,monkeypatch):
    repo,queue,files=fixture(tmp_path)
    parent='checkpoints/part_parent_archive/historical'
    source=repo/parent/'source'
    put(repo,parent+'/source/tests/test_old.py',('old="'+str(files[0])+'"\n').encode())
    put(repo,parent+'/source/sbatch/submit_old.sh',('OUTPUT="'+str(files[0].parents[3])+'/new_$STAMP"').encode())
    # The old v2 upgrade would enter this frozen source, then either protect
    # unrelated historical payloads or consume the entire scan budget.
    noise=put(repo,parent+'/source/noise.json',b'x'*4096)
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/upstream.json',json.dumps({'archived_source':str(source)}).encode())
    monkeypatch.setattr(C,'MAX_TEXT',1024)
    plan=C.preview(repo,queue)
    assert plan['ready_for_removal'] and len(plan['files'])==3
    assert 'part_parent_archive' in plan['protected']
    assert 'part_retired_experiment' not in plan['protected']
    assert noise.relative_to(repo).as_posix() not in plan['dependency_files']
    assert not any('/part_parent_archive/historical/source/' in p for p in plan['dependency_files'])

def test_genuine_upstream_metadata_inputs_still_followed_with_source_provenance(tmp_path):
    repo,queue,files=fixture(tmp_path)
    parent='checkpoints/part_parent_archive/historical'
    put(repo,parent+'/source/model.py',b'# retained\n')
    put(repo,parent+'/inputs.json',json.dumps({'weights':str(files[0])}).encode())
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/upstream.json',json.dumps({'source':str(repo/parent/'source')}).encode())
    plan=C.preview(repo,queue)
    assert {'part_parent_archive','part_retired_experiment'}<=plan['protected'].keys()
    assert not plan['files']

def test_existing_preview_is_rejected_before_queues_or_scan(tmp_path,monkeypatch):
    repo,queue,files=fixture(tmp_path)
    report=put(repo,'diagnostics/previous.json',b'old preview unchanged')
    monkeypatch.setattr(C,'cli_repo',lambda:repo)
    def forbidden():raise AssertionError('Existing-file rejection must happen before queue queries')
    monkeypatch.setattr(C,'queues',forbidden)
    with pytest.raises(FileExistsError,match='before scanning'):
        C.main(['--preview',str(report)])
    assert report.read_bytes()==b'old preview unchanged' and all(p.exists() for p in files)

def test_existing_apply_journal_is_rejected_before_queues_or_scan(tmp_path,monkeypatch):
    repo,queue,files=fixture(tmp_path)
    report=put(repo,'diagnostics/previous.json',b'not opened')
    put(repo,'diagnostics/previous.applied.jsonl',b'previous or partial deletion record')
    monkeypatch.setattr(C,'cli_repo',lambda:repo)
    def forbidden():raise AssertionError('Existing-journal rejection must happen before queue queries')
    monkeypatch.setattr(C,'queues',forbidden)
    with pytest.raises(FileExistsError,match='journal exists'):
        C.main(['--apply-preview',str(report)])
    assert all(p.exists() for p in files)

def test_explicit_upstream_source_from_live_code_still_audits_real_inputs(tmp_path):
    repo,queue,files=fixture(tmp_path)
    parent='checkpoints/part_parent_archive/historical'
    source=repo/parent/'source'
    put(repo,parent+'/source/model.py',('weights=trusted_load('+repr(str(files[0]))+')\n').encode())
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/source/plugin.py',
        ('IMPLEMENTATION=Path('+repr(str(source))+')\n').encode())
    plan=C.preview(repo,queue)
    assert {'part_parent_archive','part_retired_experiment'}<=plan['protected'].keys()
    assert not plan['files']
    assert any(p.endswith('part_parent_archive/historical/source/model.py') for p in plan['dependency_files'])

def test_metadata_source_provenance_is_upgraded_if_actual_code_uses_it(tmp_path):
    repo,queue,files=fixture(tmp_path)
    parent='checkpoints/part_parent_archive/historical';source=repo/parent/'source'
    put(repo,parent+'/source/model.py',('weights=trusted_load('+repr(str(files[0]))+')\n').encode())
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/upstream.json',json.dumps({'source':str(source)}).encode())
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/source/plugin.py',
        ('IMPLEMENTATION=Path('+repr(str(source))+')\n').encode())
    plan=C.preview(repo,queue)
    assert 'part_retired_experiment' in plan['protected'] and not plan['files']

def test_real_transport_registry_code_does_not_activate_archived_repository(tmp_path,monkeypatch):
    repo,queue,files=fixture(tmp_path)
    original=Path(__file__).resolve().parents[1]/'part_ev_transport/protocol.py'
    code=original.read_bytes()
    put(repo,'checkpoints/part_ev_sparse_code_sporc/new/source/part_ev_transport/protocol.py',code)
    old='checkpoints/part_ev_transport/transport_20261130T220354Z'
    put(repo,old+'/launch.json',json.dumps({'source':str(repo/old/'source')}).encode())
    put(repo,old+'/source/tests/test_unused.py',('weights=trusted_load('+repr(str(files[0]))+')\n').encode())
    put(repo,old+'/source/large_legacy_metadata.json',b'x'*(len(code)*2))
    monkeypatch.setattr(C,'MAX_SCAN',len(code)+2048)
    plan=C.preview(repo,queue)
    assert plan['ready_for_removal'] and len(plan['files'])==3
    assert 'part_ev_transport' in plan['protected']
    assert 'part_retired_experiment' not in plan['protected']
    assert not any('/transport_20261130T220354Z/source/' in p for p in plan['dependency_files'])
    assert plan['dependency_text_bytes']<C.MAX_SCAN

def test_version_check_does_not_query_queues_or_require_remote_host(monkeypatch,capsys):
    def forbidden():raise AssertionError('Version must be read-only and not inspect remote state')
    monkeypatch.setattr(C,'cli_repo',forbidden)
    with pytest.raises(SystemExit) as result:C.main(['--version'])
    assert result.value.code==0 and capsys.readouterr().out.strip()=='sporc_inactive_payload_cleanup_v4'
