"""Synthetic timing/accounting fixtures; no scheduler or hardware admission."""
from copy import deepcopy
from pathlib import Path
import json,os,shlex,subprocess,sys
from types import SimpleNamespace
import pytest
from part_ev_relational_compiled_sporc import config as C,protocol as P,submission as S,recovery as R
from part_ev_relational_compiled_sporc import continuation as K,evidence as E
from scripts import submit_part_ev_relational_compiled_sporc as CLI
from tests.test_part_ev_relational_compiled_sporc_continuation import measured


def authority(root,*,tau=2.,allocation=480):
    l=P.hashed(dict(account='fixture-account',output=str(root),python=sys.executable,
        allocation_limit_hours=allocation,max_train_hours=960,max_evaluate_hours=24,
        auto_production=True,single_training_allocation=False,source_sha256='b'*64))
    args=measured(tau);rec=K.recommend(*args,l,audit_seconds=3.)
    p=P.hashed(dict(authorizes_training=True,tasks=[C.TASK],source_sha256='b'*64,
        recommendation=rec,runtime={'gpu':{'cuda_rng_state_bytes':16}}))
    benchmark=P.hashed(dict(models={'candidate':dict(validation=args[1],io=args[2],replay_timing=args[4])}))
    P.write(root/'launch.json',l);P.write(root/'production.json',p);P.write(root/'benchmark.json',benchmark)
    return l,p,benchmark


def state(step=490000,checks=24):
    return dict(step=step,validated_checks=checks,train_batches_consumed=step,
        validation_batches_consumed=checks*2500)


def seal_recovery(root,l,p,*,used=300*3600,cap=120,prefix='resume_001',st=None):
    row=R.receipt(root,l,p,st or state(),dict(jobs=[],elapsed_seconds=used),prefix,cap)
    P.write(root/(prefix+'_allocation.json'),row)
    return row


def test_more_than_twenty_days_is_segmented_without_extra_exposure(tmp_path):
    l,p,_=authority(tmp_path);r=p['recommendation']
    assert 480<r['train_hours']<=960 and r['segments']==2
    assert max(r['train_allocations_minutes'])<=480*60
    assert sum(r['train_allocations_minutes'])<=960*60
    b=r['continuation_attempt_boundaries']
    assert b==[0,500000,1000000]
    assert sum(y-x for x,y in zip(b,b[1:]))==1000000
    assert sum(y//20000-x//20000 for x,y in zip(b,b[1:]))==50
    with pytest.raises(ValueError,match='infeasible'):authority(tmp_path/'slow',tau=3.)


@pytest.mark.parametrize('phase,gpus,minutes',[
    ('prepare',None,60),('benchmark',2,330),('summary',None,15),('dispatch',None,30),
    ('train_000',2,None),('complete',None,30),('evaluate',1,120),('report',None,60)])
def test_same_node_resources_and_separate_phase_walltimes(tmp_path,phase,gpus,minutes):
    l,p,_=authority(tmp_path);p['recommendation']['evaluate_hours']=2
    req=S.request(tmp_path,l,phase,plan=p)
    assert '--nodes=1' in req and '--ntasks=1' in req and '--partition=tier3' in req
    expected=minutes or p['recommendation']['train_allocations_minutes'][0]
    assert '--time='+str(expected) in req
    assert [x for x in req if x.startswith('--gres=')]==([] if gpus is None else ['--gres=gpu:a100:'+str(gpus)])
    if gpus:assert '--mem=128G' in req and '--signal=B:TERM@900' in req


def test_fresh_dispatch_admits_once_and_queues_one_serial_production_chain(tmp_path,monkeypatch):
    l,p,_=authority(tmp_path);seen=[]
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:l)
    monkeypatch.setattr(P,'production_spec',lambda *a:seen.append('reconstruct') or p)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:seen.append('authenticate'))
    monkeypatch.setattr(S,'preflight',lambda *a:seen.append('preflight'))
    def submit(argv,**kw):seen.append(argv);return str(100+len(seen))
    monkeypatch.setattr(S,'command',submit)
    result=S.dispatch(tmp_path)
    assert list(result['jobs'])==['train_000','train_001','complete','evaluate','report']
    assert seen[:3]==['authenticate','reconstruct','preflight']
    requests=[a for a in seen if isinstance(a,list)]
    assert '--dependency=afterany:'+result['jobs']['train_000'] in requests[1]
    assert '--dependency=afterany:'+result['jobs']['train_001'] in requests[2]
    assert '--dependency=afterok:'+result['jobs']['complete'] in requests[3]
    assert P.checked(tmp_path/'production_allocation_budget.json')['reserved']['new_reserved_minutes']<=960*60
    assert S.dispatch(tmp_path)['status']=='already_submitted'
    assert len([a for a in seen if isinstance(a,list)])==5


def test_partial_dispatch_repairs_missing_tail_while_first_job_runs_without_duplicate(tmp_path,monkeypatch):
    l,p,_=authority(tmp_path);submitted=[];original=S.submit_one
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:l)
    monkeypatch.setattr(P,'production_spec',lambda *a:p)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    monkeypatch.setattr(S,'command',lambda argv,**kw:submitted.append(argv) or str(100+len(submitted)))
    def stop_before_second(*args,**kwargs):
        if args[2]=='train_001':raise RuntimeError('simulated controller interruption before second intent')
        return original(*args,**kwargs)
    monkeypatch.setattr(S,'submit_one',stop_before_second)
    with pytest.raises(RuntimeError):S.dispatch(tmp_path)
    assert len(S.journal(tmp_path,'production'))==1
    monkeypatch.setattr(S,'submit_one',original)
    monkeypatch.setattr(S,'job_states',lambda jobs:{job:'RUNNING' for job in jobs})
    row=S.dispatch(tmp_path,reviewed=True)
    assert row['jobs']['train_000']=='101' and len(submitted)==5
    assert sum(argv[-1]=='train_000' for argv in submitted)==1


def test_recovery_shortens_requests_but_keeps_original_boundaries_and_total_limit(tmp_path):
    l,p,_=authority(tmp_path);row=seal_recovery(tmp_path,l,p,cap=24)
    assert row['phases']['train_001']['permits_partial_progress']
    assert row['phases']['train_001']['minutes']==24*60
    assert [v['target_attempt'] for v in row['phases'].values()]==[500000,1000000]
    assert R.validate_receipt(tmp_path,l,p,'resume_001')==row
    req=[S.request(tmp_path,l,k,plan=p,allocation_minutes=v['minutes']) for k,v in row['phases'].items()]
    assert R.check_budget(l,row['accounting'],req)['remaining_after_reservations_seconds']>0
    with pytest.raises(ValueError,match='budget exceeded'):R.check_budget(l,dict(elapsed_seconds=959*3600),req)
    with pytest.raises(ValueError,match='shorten'):R.receipt(tmp_path,l,p,state(),dict(elapsed_seconds=0),'resume_001',481)


def test_late_resume_noop_has_safe_warning_room_and_pending_check_is_accounted(tmp_path):
    l,p,b=authority(tmp_path)
    done=R.estimate(p,b,state(750000,37),120)
    req=S.request(tmp_path,l,'train_000',plan=p,allocation_minutes=done['train_000']['minutes'])
    assert int(next(x.split('=')[1] for x in req if x.startswith('--time=')))*60>C.POLICY['shutdown_margin']+60
    assert done['train_000']['minutes']<60
    pending=R.estimate(p,b,state(760000,37),120)
    assert pending['train_000']['minutes']>done['train_000']['minutes']
    huge=deepcopy(b);huge['models']['candidate']['replay_timing']['train_seconds_per_batch']=1.
    with pytest.raises(ValueError,match='too short'):R.estimate(p,huge,state(750000,37),120)


@pytest.mark.parametrize('fault',['counter','checks','source','phases','cost'])
def test_resealed_changed_recovery_authority_cannot_queue(tmp_path,fault):
    l,p,_=authority(tmp_path);row=seal_recovery(tmp_path,l,p)
    if fault=='counter':row['state']['train_batches_consumed']+=1
    if fault=='checks':row['state']['validated_checks']+=1
    if fault=='source':row['source_sha256']='x'*64
    if fault=='phases':row['phases']['train_001']['minutes']-=1
    if fault=='cost':row['accounting']['elapsed_seconds']=960*3600
    row.pop('content_hash');P.write(tmp_path/'resume_001_allocation.json',P.hashed(row))
    with pytest.raises(ValueError):R.validate_receipt(tmp_path,l,p,'resume_001')


def accounting_fixture(tmp_path,monkeypatch,*,state_name='TIMEOUT',elapsed=3600):
    l,p,_=authority(tmp_path)
    monkeypatch.setattr(S,'command',lambda *a,**kw:'100')
    S.submit_one(tmp_path,l,'train_000',prefix='production',plan=p)
    row=S.journal(tmp_path,'production')[0];name='evrelcompiled_sporc_train_000'
    fields=['100','fixture-user',l['account'],name,'tier3',state_name,str(elapsed),
        str(p['recommendation']['train_allocations_minutes'][0]),'cpu=8,node=1,gres/gpu=2,gres/gpu:a100=2',
        shlex.join(row['request']),str(tmp_path/f'logs/{name}_100.out'),str(tmp_path/f'logs/{name}_100.err')]
    monkeypatch.setattr(S,'scheduler_user',lambda:'fixture-user')
    monkeypatch.setattr(S,'command',lambda *a,**kw:'|'.join(fields))
    return l,p,fields


def test_cost_counts_owned_actual_elapsed_not_original_reservation_or_queue_delay(tmp_path,monkeypatch):
    l,p,f=accounting_fixture(tmp_path,monkeypatch)
    result=R.training_accounting(tmp_path,l,S)
    assert result['elapsed_seconds']==3600 and len(result['jobs'])==1
    assert result['jobs'][0]['time_limit_minutes']>60
    f[5]='CANCELLED';f[6]='0';f[8]=''
    assert R.training_accounting(tmp_path,l,S)['elapsed_seconds']==0


@pytest.mark.parametrize('index,value',[(0,'999'),(1,'other'),(2,'other'),(3,'other'),(4,'other'),
    (5,'RUNNING'),(5,'PENDING'),(6,'-1'),(7,'1'),(8,'gres/gpu=4,gres/gpu:a100=4'),
    (8,'gres/gpu=2,gres/gpu:gh200=2'),(9,'sbatch --changed'),(10,'/other/out')])
def test_missing_active_or_changed_accounting_blocks_new_cost_requests(tmp_path,monkeypatch,index,value):
    l,p,f=accounting_fixture(tmp_path,monkeypatch);f[index]=value
    with pytest.raises(ValueError):R.training_accounting(tmp_path,l,S)


def test_empty_duplicate_unknown_and_wrong_launch_records_never_mean_zero_cost(tmp_path,monkeypatch):
    l,p,f=accounting_fixture(tmp_path,monkeypatch)
    for text in ('','|'.join(f)+'\n'+'|'.join(f)):
        monkeypatch.setattr(S,'command',lambda *a,t=text,**kw:t)
        with pytest.raises(ValueError):R.training_accounting(tmp_path,l,S)
    with pytest.raises(ValueError,match='launch identity'):R.training_accounting(tmp_path,dict(l,content_hash='x'),S)
    path=tmp_path/'production_submissions.json';rows=P.read(path);rows[0]['status']='unknown';P.write(path,rows)
    with pytest.raises(ValueError,match='Unknown'):R.training_accounting(tmp_path,l,S)


def test_receipt_binds_every_submitted_request_and_ambiguous_intents_are_not_retried(tmp_path,monkeypatch):
    l,p,_=authority(tmp_path);allocation=seal_recovery(tmp_path,l,p)
    monkeypatch.setattr(S,'command',lambda *a,**kw:'lost acknowledgement')
    minutes=allocation['phases']['train_000']['minutes']
    with pytest.raises(ValueError,match='receipt'):S.submit_one(tmp_path,l,'train_000',prefix='resume_001',plan=p,allocation_minutes=minutes+1)
    with pytest.raises(ValueError,match='immutable'):S.submit_one(tmp_path,l,'train_000',prefix='production',plan=p,allocation_minutes=minutes)
    with pytest.raises(ValueError,match='Ambiguous'):S.submit_one(tmp_path,l,'train_000',prefix='resume_001',plan=p,allocation_minutes=minutes)
    row=P.read(tmp_path/'resume_001_submissions.json')[0]
    assert row['status']=='unknown' and row['recovery_sha256']==P.sha(tmp_path/'resume_001_allocation.json')
    with pytest.raises(ValueError,match='Unknown'):S.submit_one(tmp_path,l,'train_000',prefix='resume_001',plan=p,allocation_minutes=minutes)


def test_reconcile_unknown_recovery_uses_receipt_bound_intent_without_resubmission(tmp_path,monkeypatch):
    l,p,_=authority(tmp_path);allocation=seal_recovery(tmp_path,l,p)
    monkeypatch.setattr(S,'command',lambda *a,**kw:'lost')
    with pytest.raises(ValueError):S.submit_one(tmp_path,l,'train_000',prefix='resume_001',plan=p,
        allocation_minutes=allocation['phases']['train_000']['minutes'])
    row=P.read(tmp_path/'resume_001_submissions.json')[0];name='evrelcompiled_sporc_train_000'
    stdout=str(tmp_path/f'logs/{name}_101.out');stderr=str(tmp_path/f'logs/{name}_101.err')
    text=f'JobId=101 JobName={name} Account={l["account"]} UserId=fixture-user(123) SubmitLine={shlex.join(row["request"])} StdOut={stdout} StdErr={stderr}'
    calls=[]
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:l)
    monkeypatch.setattr(S.os,'getuid',lambda:123,raising=False)
    monkeypatch.setattr(S,'command',lambda argv,**kw:calls.append(argv) or text)
    assert S.reconcile(tmp_path,'resume_001','train_000','101')['status']=='intent_reconciled'
    assert len(calls)==1 and calls[0][0]=='scontrol'
    assert S.journal(tmp_path,'resume_001')[0]['job']=='101'


def test_completed_cost_is_complete_owned_terminal_and_bounded(tmp_path,monkeypatch):
    l,p,f=accounting_fixture(tmp_path,monkeypatch,state_name='COMPLETED',elapsed=10000)
    row=R.completed_cost(tmp_path,l,p,S)
    assert row['training_gpu_hours']==2*10000/3600
    assert R.completed_cost(tmp_path,l,p,S)==row
    f[6]=str(961*3600)
    with pytest.raises(ValueError,match='budget exceeded'):R.completed_cost(tmp_path,l,p,S)


def resume_fixture(tmp_path,monkeypatch):
    from part_ev_relational_compiled_sporc import engine,runtime,restart
    from part_ev_relational_compiled_sporc.retention import CheckpointStore
    import torch
    l,p,_=authority(tmp_path);row=dict(state=state())
    # Controller fixture only. Genuine populated payload restoration is tested
    # separately by the actual CPU/AOT restart tests.
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:l)
    monkeypatch.setattr(P,'load_production',lambda *a,**kw:p)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(CheckpointStore,'load',lambda *a:row)
    monkeypatch.setattr(runtime,'fresh',lambda *a:(object(),object(),object()))
    monkeypatch.setattr(restart,'restore',lambda *a,**kw:row['state'])
    monkeypatch.setattr(engine,'verify_history',lambda *a,**kw:[])
    monkeypatch.setattr(engine,'authority',lambda *a:{})
    monkeypatch.setattr(S,'job_states',lambda jobs:{job:'TIMEOUT' for job in jobs})
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    monkeypatch.setattr(S,'command',lambda *a,**kw:'100')
    S.submit_one(tmp_path,l,'train_000',prefix='production',plan=p)
    monkeypatch.setattr(R,'training_accounting',lambda *a:dict(jobs=[],elapsed_seconds=300*3600))
    return l,p,row


def test_reviewed_resume_queues_shorter_chain_from_same_trajectory_without_reset(tmp_path,monkeypatch):
    l,p,row=resume_fixture(tmp_path,monkeypatch);submitted=[]
    monkeypatch.setattr(S,'command',lambda argv,**kw:submitted.append(argv) or str(200+len(submitted)))
    result=S.resume(tmp_path,allocation_hours=24)
    assert list(result['jobs'])==['train_000','train_001','complete','evaluate','report']
    receipt=P.checked(tmp_path/result['recovery_allocation'])
    assert receipt['state']==row['state'] and receipt['production_sha256']==p['content_hash']
    assert '--time=1440' in submitted[1]
    assert '--dependency=afterany:'+result['jobs']['train_000'] in submitted[1]
    assert S.journal(tmp_path,'resume_001')


@pytest.mark.parametrize('fault',['active','unknown','missing_checkpoint','history','health','cost'])
def test_bad_or_active_resume_never_reaches_sbatch(tmp_path,monkeypatch,fault):
    from part_ev_relational_compiled_sporc import engine
    from part_ev_relational_compiled_sporc.retention import CheckpointStore
    l,p,row=resume_fixture(tmp_path,monkeypatch)
    if fault=='active':monkeypatch.setattr(S,'job_states',lambda jobs:{job:'RUNNING' for job in jobs})
    if fault=='unknown':
        path=tmp_path/'production_submissions.json';rows=P.read(path);rows[0]['status']='unknown';P.write(path,rows)
    if fault=='missing_checkpoint':monkeypatch.setattr(CheckpointStore,'load',lambda *a:None)
    if fault=='history':monkeypatch.setattr(engine,'verify_history',lambda *a:(_ for _ in ()).throw(ValueError('incomplete history')))
    if fault=='health':P.write(P.run_directory(tmp_path)/'health_failure.json',dict(failed=True))
    if fault=='cost':monkeypatch.setattr(R,'training_accounting',lambda *a:dict(jobs=[],elapsed_seconds=960*3600))
    monkeypatch.setattr(S,'command',lambda *a,**kw:pytest.fail('Rejected resume reached sbatch'))
    with pytest.raises(ValueError):S.resume(tmp_path,allocation_hours=24)
    assert not (tmp_path/'resume_001_submissions.json').exists()


def test_constructor_and_execution_source_closure_resolve_locally_with_mocked_remote_compiler(monkeypatch):
    from part_ev_relational_compiled_sporc import execution as X
    monkeypatch.setattr(X.K,'probe',lambda env:dict(policy=X.K.POLICY,compilers={'fixture':'local CPU only'}))
    monkeypatch.setattr(X.H,'attest',lambda:dict(policy=X.H.CORE_POLICY,path='CPU fixture only',
        original_function_ast_sha256='a'*64,fixed_function_ast_sha256='b'*64))
    row=P.runtime_environment()
    assert row['packages']['weaver-core']=='0.4.17'
    assert row['compiled_execution']==X.POLICY
    assert len(row['constructor_compatibility']['candidate']['inventory_sha256'])==64
    assert row['constructor_compatibility']['candidate']['normalization']


@pytest.mark.parametrize('missing',sorted(E.CHECKS))
def test_every_missing_proof_family_blocks_admission(missing):
    records={k:{} for k in E.CHECKS};records.pop(missing)
    with pytest.raises(ValueError,match='Complete A100'):E.validate_checks(records,{})


def test_submission_clears_inherited_distributed_and_compiler_options(monkeypatch,tmp_path):
    for key in ('NCCL_DEBUG','TORCH_NCCL_ASYNC_ERROR_HANDLING','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','RANK','CUDA_VISIBLE_DEVICES'):
        monkeypatch.setenv(key,'contaminated')
    env=S.environment('/existing/bin/python',tmp_path/'source')
    assert not any(k.startswith(('NCCL_','TORCH_NCCL_')) for k in env)
    assert 'RANK' not in env and 'CUDA_VISIBLE_DEVICES' not in env
    assert 'TORCHINDUCTOR_CACHE_DIR' not in env and env['TORCHINDUCTOR_COMPILE_THREADS']=='1'
    assert env['CC'].endswith('gcc-13.2.0-ujqlkatfrjuwgq7wieom4p3bmn5w4atv/bin/gcc')
    assert env['PYTHONPATH']==str(tmp_path/'source')


def test_same_node_joint_host_memory_cannot_use_two_node_thresholds():
    record=lambda n:dict(process_tree_hwm_sum=n*2**30,process_tree_rss=n*2**30)
    E.host([record(50),record(50)])
    with pytest.raises(ValueError,match='joint host'):E.host([record(60),record(60)])


def test_source_closure_compiler_identity_cli_and_shell_syntax():
    root=Path(__file__).resolve().parents[1]
    assert 'part_ev_relational_compiled_sporc' in P.SOURCE_PACKAGES
    assert all((root/name).exists() and P.source_allowed(name) for name in set(P.SOURCE_FILES)|S.REQUIRED_FILES)
    assert 'part_ev_relational_template_gh200' not in P.SOURCE_PACKAGES
    assert C.POLICY['execution']['host_compiler']['target']=='x86_64-pc-linux-gnu'
    parsed=CLI.parse(['--mode','plan','--output','fixture'])
    assert parsed.max_train_hours==960 and parsed.allocation_hours==480
    with pytest.raises(SystemExit):CLI.parse(['--mode','pipeline','--output','fixture','--reviewed','--max-train-hours','961'])
    with pytest.raises(SystemExit):CLI.parse(['--mode','resume','--output','fixture','--reviewed','--resume-allocation-hours','481'])
    for kind in ('run','submit'):
        result=subprocess.run([sys.executable,'-B','-S',str(root/f'scripts/{kind}_part_ev_relational_compiled_sporc.py'),'--help'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path('/bin/bash')
        if bash.exists():
            result=subprocess.run([str(bash),'-n',str(root/f'sbatch/{kind}_part_ev_relational_compiled_sporc.sh')],capture_output=True,text=True)
            assert result.returncode==0,result.stderr
