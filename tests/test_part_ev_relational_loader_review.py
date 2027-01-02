"""Synthetic metadata/fake-controller tests; no actual recovery admission or jobs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import shlex
import shutil
import sys
import pytest
from scripts import review_part_ev_relational_loader_failure as R
from part_ev_relational_compiled_sporc import protocol as A
from tests.test_part_ev_relational_loader_diagnostic import saved_campaign,tree_hashes
from tests.test_part_ev_relational_compiled_sporc_loaders import group


def fixture(tmp_path):
    old,run=saved_campaign(tmp_path);P=R.P
    source=old/'source';dest=source/'part_ev_relational_compiled_sporc/loader_evidence.py';dest.parent.mkdir()
    shutil.copyfile(R.ROOT/'part_ev_relational_compiled_sporc/loader_evidence.py',dest)
    manifest={p.relative_to(source).as_posix():P.sha(p) for p in source.rglob('*') if p.is_file()}
    P.write(old/'source_manifest.json',manifest)
    launch=P.checked(old/'launch.json');launch.pop('content_hash');launch['source_sha256']=P.digest(manifest)
    launch=P.hashed(launch);P.write(old/'launch.json',launch)
    spec=P.checked(old/'campaign.json');spec.pop('content_hash');spec.update(launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'])
    spec=P.hashed(spec);P.write(old/'campaign.json',spec)
    plan=P.checked(old/'production.json');plan.pop('content_hash');plan.update(launch_sha256=launch['content_hash'],
        campaign_sha256=spec['content_hash'],source_sha256=launch['source_sha256'],runtime={'gpu':{'fixture':'not real CUDA','cuda_rng_state_bytes':16}},
        recommendation={'train_allocations_minutes':[10800,28800]})
    plan=P.hashed(plan);P.write(old/'production.json',plan);P.write(old/'production/campaign.json',plan)
    for i in range(1,16):
        path=run/f'validation/check_{i:02d}.json';row=P.checked(path);row.pop('content_hash')
        row.update(step=i*20000,accuracy=.85);P.write(path,P.hashed(row))
    for name,key in [('loader_failure.json','production_sha256'),('restart_index.json','campaign')]:
        row=P.checked(run/name);row.pop('content_hash');row[key]=plan['content_hash']
        if name=='restart_index.json':
            for entry in (row['latest'],row['previous']):
                for ref in entry['state']['checks']:ref['sha256']=P.sha(run/ref['file'])
        P.write(run/name,P.hashed(row))
    logs=old/'logs';logs.mkdir();traces=[]
    for rank in (0,1):
        traces.extend(f'[rank{rank}]: '+v for v in ('Traceback (most recent call last):',
            '  File "frozen/engine.py", line 277, in train',
            '    save(store,base,opt,scaler,state,spec,loaders,rank,world);raise SystemExit(75)',
            'SystemExit: 75','During handling of the above exception, another exception occurred:',
            'Traceback (most recent call last):','  close_training_loaders(loaders,R,rank,world,run,spec)',
            'RuntimeError: Worker shutdown did not produce clean zero exits and a stopped pin thread'))
    (logs/'evrelcompiled_sporc_train_000_22267877.err').write_text('\n'.join(traces)+'\n')
    (logs/'evrelcompiled_sporc_train_000_22267877.out').write_text(json.dumps(dict(stage='training',step=300000))+'\n'+
        json.dumps(dict(stage='validation_committed',step=300000,check=15,accuracy=.85))+'\n')
    identity=R.D.authenticate(old);diag=tmp_path/'diagnostic';request=R.D.freeze(diag,identity)
    P.write(diag/'submission.json',P.hashed(dict(status='recorded',job_id='22281855',request=request['request'],authorizes_training=False)))
    ranks=[]
    for rank in (0,1):
        cycles=[]
        for _ in range(2):
            proofs=group(rank);streams={}
            for split in proofs:
                count=276 if split=='train' else 2500
                streams[split]=dict(consumed=count,hashes={str(k):'a'*64 for k in (1,20,84,212,count)})
            cycles.append(dict(passed=True,fresh_repeat_exact=True,private_generators_exact=True,
                logical_cursors_exact=True,parent_torch_rng_exact=True,work_error=None,streams=streams,
                cleanup=dict(exact_cleanup_passed=True,exact_error=None,original_function_restored=True,exact_group=proofs,
                    exact_local_rows=[dict(split=s,passed=True,proof=p) for s,p in proofs.items()],
                    post_check_observation=dict(all_clean=True,seconds=.001,
                        rows=[dict(split=s,pin_thread_alive=False,workers=p['workers']) for s,p in proofs.items()]))))
        row=P.hashed(dict(schema=R.D.DECL['schema'],declaration=R.D.DECL,authority=identity['authority'],
            request_sha256=P.sha(diag/'request.json'),job_id='22281855',gpu=plan['runtime']['gpu'],rank=rank,
            diagnostic_complete=True,diagnostic_passed=True,exact_cleanup_passed=True,authorizes_training=False,
            production_submission=False,model_updates=0,independent_test_opened=False,cycles=cycles))
        P.write(diag/f'rank_{rank}_result.json',row);ranks.append(row)
    P.write(diag/'report.json',P.hashed(dict(schema=R.D.DECL['schema'],authority=identity['authority'],
        job_id='22281855',diagnostic_complete=True,diagnostic_passed=True,exact_cleanup_passed=True,
        authorizes_training=False,production_submission=False,model_updates=0,ranks=ranks)))
    return old,run,diag,identity


def mutate(diag,change):
    P=R.P;report=P.checked(diag/'report.json');report.pop('content_hash');change(report)
    for rank,row in enumerate(report['ranks']):
        row.pop('content_hash',None);report['ranks'][rank]=P.hashed(row);P.write(diag/f'rank_{rank}_result.json',report['ranks'][rank])
    P.write(diag/'report.json',P.hashed(report))


def test_reconstructs_both_ranks_and_cycles_without_mutation(tmp_path):
    old,run,diag,identity=fixture(tmp_path);before=tree_hashes(old)
    result=R.diagnostic_review(diag,identity)
    assert result['all_four_cycles_reconstructed'] and result['original_long_lived_failure_reproduced'] is False
    assert before==tree_hashes(old)


@pytest.mark.parametrize('fault',['first_exception','stop_branch','cleanup','third_exception','later_training','validation_accuracy'])
def test_only_a_saved_planned_stop_followed_by_cleanup_failure_is_reviewable(tmp_path,fault):
    old,run,diag,identity=fixture(tmp_path);err=old/'logs/evrelcompiled_sporc_train_000_22267877.err'
    out=old/'logs/evrelcompiled_sporc_train_000_22267877.out'
    if fault=='first_exception':err.write_text(err.read_text().replace('SystemExit: 75','FloatingPointError: nonfinite'))
    if fault=='stop_branch':err.write_text(err.read_text().replace('save(store,base,opt,scaler,state,spec,loaders,rank,world);raise SystemExit(75)','other failure'))
    if fault=='cleanup':err.write_text(err.read_text().replace('Worker shutdown did not produce clean zero exits and a stopped pin thread','different failure'))
    if fault=='third_exception':err.write_text(err.read_text()+'[rank0]: Traceback (most recent call last):\n')
    if fault=='later_training':out.write_text(out.read_text()+json.dumps(dict(stage='training',step=300100))+'\n')
    if fault=='validation_accuracy':out.write_text(out.read_text().replace('0.85','0.9'))
    before=tree_hashes(old)
    with pytest.raises(ValueError):R.original_stop_review(identity)
    assert before==tree_hashes(old)


@pytest.mark.parametrize('fault',['rank','missing_cycle','worker_exit','pin','prefetch','rng','cursor','repeat',
    'fingerprints','population','later','function','gpu','request','model_updates','header'])
def test_green_headers_cannot_override_bad_raw_diagnostic_evidence(tmp_path,fault):
    old,run,diag,identity=fixture(tmp_path);before=tree_hashes(old)
    def change(report):
        row=report['ranks'][0];cycle=row['cycles'][0];close=cycle['cleanup']
        if fault=='rank':row['rank']=1
        elif fault=='missing_cycle':row['cycles'].pop()
        elif fault=='worker_exit':close['exact_group']['train']['workers'][0]['exitcode']=-6
        elif fault=='pin':close['exact_group']['train']['pin_thread_alive']=True
        elif fault=='prefetch':close['exact_group']['train']['drained_batches']=9
        elif fault=='rng':cycle['private_generators_exact']=False
        elif fault=='cursor':cycle['logical_cursors_exact']=False
        elif fault=='repeat':cycle['fresh_repeat_exact']=False
        elif fault=='fingerprints':row['cycles'][1]['streams']['train']['hashes']['1']='b'*64
        elif fault=='population':cycle['streams']['val']['consumed']=1
        elif fault=='later':close['post_check_observation']['rows'][0]['workers'][0]['alive']=True
        elif fault=='function':close['original_function_restored']=False
        elif fault=='gpu':row['gpu']={'fixture':'changed'}
        elif fault=='request':row['request_sha256']='b'*64
        elif fault=='model_updates':row['model_updates']=1
        elif fault=='header':report['authorizes_training']=True
    mutate(diag,change)
    with pytest.raises((ValueError,KeyError)):R.diagnostic_review(diag,identity)
    assert before==tree_hashes(old)


def fake_api(identity,events,*,fault=None):
    plan=identity['production'];state=R.P.checked(Path(identity['run'])/'restart_index.json')['latest']['state']
    payload=dict(state=state);diagnostic=Path(identity['campaign']).parent/'diagnostic'
    request=R.D.request(diagnostic,identity['launch'])
    allocation='|'.join(['22281855','fixture-user',identity['launch']['account'],'evrel_loader_exit_diag','tier3','COMPLETED','0:0','45',
        'cpu=8,mem=128G,node=1,gres/gpu=2,gres/gpu:a100=2',shlex.join(request),
        str(diagnostic/'diagnostic_22281855.out'),str(diagnostic/'diagnostic_22281855.err')])
    def checked_stage(name,value):
        events.append(name)
        if fault==name:raise ValueError('Injected '+name+' failure')
        return value
    def restore(payload,base,opt,scaler,authority,**kwargs):
        events.append(('restore',kwargs));return checked_stage('restore',deepcopy(state))
    ctx=SimpleNamespace(engine=SimpleNamespace(audit_resume=lambda *a:checked_stage('checkpoint',list(range(15))),authority=lambda *a:{}),
        runtime=SimpleNamespace(fresh=lambda *a:(object(),object(),object(),object())),
        restart=SimpleNamespace(restore=restore,compare=lambda a,b,**kw:checked_stage('exact',a==b)),
        model=SimpleNamespace(close=lambda *a:events.append('model_closed')))
    writer=SimpleNamespace(hashed=A.hashed,write=A.write,sync_directory=A.sync_directory,file_lock=A.file_lock,
        check_storage=lambda *a,**kw:checked_stage('storage',None),
        load_launch=lambda *a,**kw:checked_stage('launch',identity['launch']),
        load_production=lambda *a,**kw:checked_stage('benchmark',plan))
    controller=SimpleNamespace(TERMINAL={'FAILED','COMPLETED'},scheduler_user=lambda:'fixture-user',
        command=lambda *a,**kw:checked_stage('allocation',allocation),
        job_states=lambda jobs:checked_stage('states',{j:'FAILED' for j in jobs}),
        request=lambda out,l,p,**kw:['sbatch','--time='+str(kw.get('allocation_minutes') or 30),p],
        preflight=lambda *a:checked_stage('requests',None),resume=lambda *a,**kw:events.append(('resume',kw)) or {'status':'fake queued'})
    recovery=SimpleNamespace(training_accounting=lambda *a:checked_stage('accounting',{'elapsed_seconds':100}),
        receipt=lambda *a:checked_stage('receipt',{'phases':{'train_000':{'minutes':30},'train_001':{'minutes':1440}}}),
        check_budget=lambda *a:checked_stage('budget',{'fixture':'not real accounting'}))
    return dict(P=writer,S=controller,R=recovery,Context=lambda:ctx,
        CheckpointStore=lambda *a:SimpleNamespace(load=lambda:checked_stage('payload',payload)))


def completed_review(old,diag,identity,monkeypatch,*,fault=None):
    events=[];api=fake_api(identity,events,fault=fault)
    monkeypatch.setattr(R.M,'window',lambda *a,**kw:{'resume_allocation_hours':24,'fixture':'not a live reservation'})
    returned,review=R.preflight(old,diag,12,api)
    return returned,review,api,events


def test_all_preflight_gates_and_both_rank_cpu_restores_precede_acknowledgement(tmp_path,monkeypatch):
    old,run,diag,identity=fixture(tmp_path);before=tree_hashes(old)
    returned,review,api,events=completed_review(old,diag,identity,monkeypatch)
    assert returned['authority']==identity['authority'] and before==tree_hashes(old)
    restores=[v for v in events if isinstance(v,tuple)]
    assert [v[1]['rank'] for v in restores]==[0,1] and all(v[1]['apply_rng'] is False for v in restores)
    assert all(name in events for name in ('launch','benchmark','states','allocation','checkpoint','payload','receipt','budget','requests'))
    assert review['checkpoint_audit']['training_updates_performed']==0


@pytest.mark.parametrize('field,value',[(1,'other-user'),(2,'other-account'),(3,'other-job'),(5,'FAILED'),(6,'1:0'),(7,'46'),
    (8,'cpu=8,mem=128G,node=1,gres/gpu=1,gres/gpu:a100=1'),
    (8,'cpu=8,mem=64G,node=1,gres/gpu=2,gres/gpu:a100=2'),(9,'sbatch changed'),(10,'/wrong/out'),(11,'/wrong/err')])
def test_diagnostic_allocation_owner_resources_command_and_paths_are_checked(tmp_path,field,value):
    old,run,diag,identity=fixture(tmp_path);events=[];api=fake_api(identity,events)
    review=R.diagnostic_review(diag,identity);parts=api['S'].command([]).split('|');parts[field]=value
    api['S'].command=lambda *a,**kw:'|'.join(parts)
    with pytest.raises(ValueError):R.diagnostic_allocation(api['S'],identity['launch'],review)
    assert (run/'loader_failure.json').exists()


@pytest.mark.parametrize('fault',['launch','benchmark','states','allocation','payload','checkpoint','restore','receipt','budget','requests'])
def test_preflight_failure_leaves_active_flag_and_saved_state_untouched(tmp_path,monkeypatch,fault):
    old,run,diag,identity=fixture(tmp_path);before=tree_hashes(old)
    with pytest.raises(ValueError,match='Injected'):completed_review(old,diag,identity,monkeypatch,fault=fault)
    assert before==tree_hashes(old) and not (run/'reviewed_loader_failures').exists()


@pytest.mark.parametrize('reviewed,accept',[(False,False),(True,False),(False,True)])
def test_missing_operator_acceptance_cannot_archive_the_failure(tmp_path,monkeypatch,reviewed,accept):
    old,run,diag,identity=fixture(tmp_path);_,review,api,_=completed_review(old,diag,identity,monkeypatch)
    before=tree_hashes(old)
    with pytest.raises(ValueError,match='Explicit'):R.acknowledge(identity,review,api['P'],reviewed=reviewed,accept_unresolved=accept)
    assert before==tree_hashes(old)


def test_acknowledgement_preserves_exact_original_bytes_and_never_forges_a_stop(tmp_path,monkeypatch):
    old,run,diag,identity=fixture(tmp_path);_,review,api,_=completed_review(old,diag,identity,monkeypatch)
    before=tree_hashes(old);original=(run/'loader_failure.json').read_bytes()
    result=R.acknowledge(identity,review,api['P'],reviewed=True,accept_unresolved=True)
    assert not (run/'loader_failure.json').exists()
    assert Path(result['preserved_failure']).read_bytes()==original
    saved=R.P.checked(Path(result['review']))
    assert saved['accept_unresolved_cleanup'] is True and saved['operator_reviewed'] is True
    assert not (run/'stops/22267877.json').exists()
    for name,digest in before.items():
        if name.endswith('/loader_failure.json'):continue
        assert R.P.sha(old/name)==digest
    # Recreating an active failure cannot reuse this review/history namespace.
    (run/'loader_failure.json').write_bytes(original)
    with pytest.raises(ValueError,match='Existing review'):
        R.acknowledge(identity,review,api['P'],reviewed=True,accept_unresolved=True)


def test_crash_before_review_commit_keeps_original_failure_active(tmp_path,monkeypatch):
    old,run,diag,identity=fixture(tmp_path);_,review,api,_=completed_review(old,diag,identity,monkeypatch)
    original=(run/'loader_failure.json').read_bytes()
    def crash(*a):raise RuntimeError('Injected review commit crash')
    api['P'].write=crash
    with pytest.raises(RuntimeError,match='commit crash'):
        R.acknowledge(identity,review,api['P'],reviewed=True,accept_unresolved=True)
    assert (run/'loader_failure.json').read_bytes()==original


def test_crash_after_review_commit_before_archival_keeps_gate_closed(tmp_path,monkeypatch):
    old,run,diag,identity=fixture(tmp_path);_,review,api,_=completed_review(old,diag,identity,monkeypatch)
    original=(run/'loader_failure.json').read_bytes();write=api['P'].write
    def crash(path,row):write(path,row);raise RuntimeError('Injected post-commit crash')
    api['P'].write=crash
    with pytest.raises(RuntimeError,match='post-commit'):
        R.acknowledge(identity,review,api['P'],reviewed=True,accept_unresolved=True)
    assert (run/'loader_failure.json').read_bytes()==original
    assert (run/'reviewed_loader_failures/22267877/review.json').exists()


@pytest.mark.parametrize('fault',['marker','checkpoint','diagnostic','source'])
def test_changed_evidence_between_preflight_and_acknowledgement_is_rejected(tmp_path,monkeypatch,fault):
    old,run,diag,identity=fixture(tmp_path);_,review,api,_=completed_review(old,diag,identity,monkeypatch)
    if fault=='marker':(run/'loader_failure.json').write_bytes(b'changed')
    if fault=='checkpoint':(run/'restart/state_00000332.pt').write_bytes(b'changed')
    if fault=='diagnostic':(diag/'report.json').write_bytes(b'changed')
    if fault=='source':(old/'source/fixture.py').write_bytes(b'changed')
    before=tree_hashes(old)
    with pytest.raises((ValueError,OSError)):
        R.acknowledge(identity,review,api['P'],reviewed=True,accept_unresolved=True)
    assert before==tree_hashes(old) and not (run/'reviewed_loader_failures').exists()


def test_default_plan_mode_is_read_only_and_never_invokes_resume(tmp_path,monkeypatch,capsys):
    old,run,diag,identity=fixture(tmp_path);events=[];api=fake_api(identity,events);before=tree_hashes(old)
    monkeypatch.setattr(R,'archived_api',lambda *a:api)
    monkeypatch.setattr(R.M,'window',lambda *a,**kw:{'resume_allocation_hours':24})
    assert R.main(['--campaign',str(old),'--diagnostic',str(diag)])==0
    assert json.loads(capsys.readouterr().out)['preview_only'] is True
    assert before==tree_hashes(old) and not any(isinstance(v,tuple) and v[0]=='resume' for v in events)


def test_explicitly_approved_mode_archives_then_calls_normal_controller_with_fresh_shorter_cap(tmp_path,monkeypatch,capsys):
    old,run,diag,identity=fixture(tmp_path);events=[];api=fake_api(identity,events)
    monkeypatch.setattr(R,'archived_api',lambda *a:api)
    monkeypatch.setattr(R.subprocess,'check_output',lambda *a,**kw:'')  # Labelled fake Git preflight.
    windows=iter([{'resume_allocation_hours':24},{'resume_allocation_hours':20}])
    monkeypatch.setattr(R.M,'window',lambda *a,**kw:next(windows))
    def resume(output,**kwargs):
        assert not (run/'loader_failure.json').exists()
        assert (run/'reviewed_loader_failures/22267877/loader_failure.json').exists()
        assert (run/'reviewed_loader_failures/22267877/handoff.json').exists()
        events.append(('resume',kwargs));return {'status':'fake queued'}
    api['S'].resume=resume
    assert R.main(['--mode','resume','--reviewed','--accept-unresolved-shutdown','--campaign',str(old),'--diagnostic',str(diag)])==0
    assert [v for v in events if isinstance(v,tuple) and v[0]=='resume']==[('resume',{'allocation_hours':20})]


@pytest.mark.parametrize('flag',[[],['--reviewed'],['--accept-unresolved-shutdown']])
def test_resume_requires_both_explicit_review_flags_before_reading_campaign(tmp_path,flag):
    with pytest.raises(SystemExit):R.main(['--mode','resume','--campaign',str(tmp_path/'missing'),
        '--diagnostic',str(tmp_path/'also_missing'),*flag])


@pytest.mark.parametrize('mode,exitcode',[('plan',0),('resume',7)])
def test_cli_starts_one_recorded_interpreter_with_frozen_environment_and_propagates_exit(tmp_path,monkeypatch,mode,exitcode):
    from part_ev_relational_compiled_sporc import submission as S
    old,run,diag,identity=fixture(tmp_path);events=[];api=fake_api(identity,events);before=tree_hashes(old)
    monkeypatch.setattr(R,'archived_api',lambda *a:api)
    monkeypatch.setenv('PYTHONNOUSERSITE','0');monkeypatch.setenv('NCCL_REVIEW_TEST','foreign')
    def environment(python,source):
        events.append(('environment',python,source));return S.environment(python,source)
    api['S'].environment=environment;calls=[]
    def child(command,**kw):calls.append((command,kw));return exitcode
    monkeypatch.setattr(R.subprocess,'call',child)
    argv=['--mode',mode,'--campaign',str(old),'--diagnostic',str(diag),'--maintenance-buffer-hours','12']
    if mode=='resume':argv+=['--reviewed','--accept-unresolved-shutdown']
    assert R.cli(argv)==exitcode and len(calls)==1
    command,kw=calls[0]
    assert command[:3]==[identity['launch']['python'],'-B','-c']
    assert command[4:]==[str(Path(R.__file__).resolve()),*argv]
    assert kw['cwd']==identity['source']
    assert kw['env']['PYTHONNOUSERSITE']=='1' and kw['env']['PYTHONDONTWRITEBYTECODE']=='1'
    assert kw['env']['PYTHONPATH']==identity['source'] and kw['env']['CUDA_VISIBLE_DEVICES']==''
    assert 'NCCL_REVIEW_TEST' not in kw['env']
    assert events==[('environment',identity['launch']['python'],Path(identity['source']))]
    assert before==tree_hashes(old)


def test_cli_environment_setup_failure_cannot_fall_back_to_the_shell_or_queue(tmp_path,monkeypatch):
    old,run,diag,identity=fixture(tmp_path);api=fake_api(identity,[]);before=tree_hashes(old)
    monkeypatch.setattr(R,'archived_api',lambda *a:api)
    def broken(*a):raise RuntimeError('Injected controlled environment failure')
    api['S'].environment=broken
    monkeypatch.setattr(R.subprocess,'call',lambda *a,**kw:pytest.fail('No fallback child permitted'))
    with pytest.raises(RuntimeError,match='controlled environment'):
        R.cli(['--campaign',str(old),'--diagnostic',str(diag)])
    assert before==tree_hashes(old)


def test_cli_resolves_relative_campaign_and_diagnostic_before_changing_child_working_directory(tmp_path,monkeypatch):
    old,run,diag,identity=fixture(tmp_path);api=fake_api(identity,[]);calls=[]
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(R,'archived_api',lambda *a:api)
    api['S'].environment=lambda *a:{}
    monkeypatch.setattr(R.subprocess,'call',lambda command,**kw:calls.append((command,kw)) or 0)
    assert R.cli(['--campaign',str(old.relative_to(tmp_path)),'--diagnostic',str(diag.relative_to(tmp_path))])==0
    command,kw=calls[0]
    assert command[5:]==['--mode','plan','--campaign',str(old),'--diagnostic',str(diag),'--maintenance-buffer-hours','12']
    assert kw['cwd']==identity['source']


def test_cli_authentication_failure_cannot_launch_a_child(tmp_path,monkeypatch):
    old,run,diag,identity=fixture(tmp_path);(run/'restart/state_00000332.pt').write_bytes(b'changed')
    before=tree_hashes(old)
    monkeypatch.setattr(R.subprocess,'call',lambda *a,**kw:pytest.fail('Changed checkpoint cannot launch a child'))
    with pytest.raises(ValueError,match='Checkpoint bytes changed'):
        R.cli(['--campaign',str(old),'--diagnostic',str(diag)])
    assert before==tree_hashes(old)


@pytest.mark.parametrize('flag',[[],['--reviewed'],['--accept-unresolved-shutdown']])
def test_cli_requires_acceptance_before_bootstrap(tmp_path,monkeypatch,flag):
    monkeypatch.setattr(R.D,'authenticate',lambda *a:pytest.fail('Missing acceptance must stop before bootstrap'))
    with pytest.raises(SystemExit):R.cli(['--mode','resume','--campaign',str(tmp_path/'missing'),
        '--diagnostic',str(tmp_path/'missing'),*flag])


def test_bootstrap_code_runs_worker_main_once_in_a_fresh_interpreter(tmp_path,monkeypatch,capfd):
    import os
    old,run,diag,identity=fixture(tmp_path);identity['launch']['python']=sys.executable
    script=tmp_path/'synthetic_review.py'
    script.write_text('import json, os\ndef main(argv):\n'
        ' print(json.dumps({"argv":argv,"no_user_site":os.environ["PYTHONNOUSERSITE"]}))\n'
        ' return 7\nif __name__=="__main__":raise RuntimeError("Unexpected recursive bootstrap")\n')
    monkeypatch.setattr(R,'__file__',str(script))
    monkeypatch.setattr(R.D,'authenticate',lambda *a:identity)
    def environment(*a):return dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    monkeypatch.setattr(R,'archived_api',lambda *a:{'S':SimpleNamespace(environment=environment)})
    argv=['--campaign',str(old),'--diagnostic',str(diag)]
    assert R.cli(argv)==7
    assert json.loads(capfd.readouterr().out)=={'argv':['--mode','plan',*argv,'--maintenance-buffer-hours','12'],'no_user_site':'1'}
