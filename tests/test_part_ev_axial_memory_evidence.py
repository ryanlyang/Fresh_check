from copy import deepcopy
from pathlib import Path
import sys
import time
import pytest
from part_ev_axial_memory import policy as K,protocol as P,evidence as E,coordinator as C
from part_ev_axial_memory.worker import command

def identities():
    req=dict(content_hash='a'*64,source_sha256='b'*64,python=sys.executable)
    base=dict(runtime={'gpu':{'total_memory':40*2**30}},models={'candidate':{'initial_parameter_sha256':'c'*64}})
    return req,base

def timing(rank,mode,n,rate):
    return dict(rank=rank,mode=mode,health='legacy',particles=n,global_batch=512,local_batch=256,world_size=2,
        profiled=False,actual_ROOT_loading=False,includes_transfer=True,includes_Ranger=True,warmup=10,steps=40,
        windows=[dict(steps=20,seconds=20*rate)]*2,history=[dict(attempt=i,skipped=0) for i in range(11,51)],
        skips=0,peaks=dict(allocated=10*2**30,reserved=13*2**30,ooms=0),
        initial_parameter_sha256='c'*64,input_shapes=[[256,c,n] for c in (2,17,4,1)])

def publish(root,mode,repeat,*,status='complete',rate=1.,ooms=1):
    req,base=identities();identifier=K.phase_id('timing',mode,repeat)
    item=dict(phase='timing',phase_id=identifier,mode=mode,repeat=repeat)
    d=root/'results/phases'/identifier;d.mkdir(parents=True)
    common=dict(schema=K.SCHEMA,request_sha256=req['content_hash'],source_sha256=req['source_sha256'],job='901',phase_id=identifier,authorizes_training=False)
    P.write(d/'intent.json',P.sealed(dict(common,command=command(root,sys.executable,'timing',mode,repeat))))
    P.write(d/'exit.json',P.sealed(dict(common,returncode=0 if status=='complete' else 1,timeout=False)))
    row=dict(common,phase='timing',mode=mode,repeat=repeat,rank=0,world_size=2,gpu=base['runtime']['gpu'],peers=[base['runtime']['gpu']]*2,status=status,
        backend=dict(tf32=False,cudnn_tf32=False,cudnn_benchmark=False,fp16_reduced_precision_reduction=True))
    P.write(d/'started.json',P.sealed(dict(row,status='phase_started')))
    if status=='complete':row['timings']=[[timing(r,mode,n,rate) for n in K.POLICY['shapes']] for r in (0,1)]
    elif status=='memory_limit':row['memory']=[dict(allocated=35*2**30,reserved=37*2**30,ooms=0)]*2
    else:
        row.update(peaks=dict(allocated=35*2**30,reserved=35*2**30,allocation_retries=1,ooms=ooms),
            oom_evidence_policy=K.OOM_EVIDENCE_POLICY,error_type='torch.cuda.OutOfMemoryError',
            origin='before_distributed_error_conversion',local_device_index=0)
        P.write(d/'error_rank0.json',P.sealed(row));return item
    P.write(d/'result.json',P.sealed(row));return item

def bank(root,*,exclude=None):
    rows=[];excluded=set()
    for repeat,mode in K.schedule():
        if mode in excluded:continue
        status='memory_limit' if mode==exclude and repeat==0 else 'complete'
        rows.append(publish(root,mode,repeat,status=status,rate=2-.1*list(K.MODES).index(mode)))
        if status!='complete':excluded.add(mode)
    return rows

def test_all_schedules_rank_coverage_and_worst_window_selection(tmp_path):
    req,base=identities();rows=bank(tmp_path)
    result=E.screen(tmp_path,rows,req,base,'901')
    assert result['selected']=='eager' and not result['failures']
    with pytest.raises(ValueError,match='Missing'):E.screen(tmp_path,rows[:-1],req,base,'901')
    with pytest.raises(ValueError,match='order'):E.screen(tmp_path,list(reversed(rows)),req,base,'901')

def test_expected_memory_exclusion_never_qualifies_or_retries_that_mode(tmp_path):
    req,base=identities();rows=bank(tmp_path,exclude='eager')
    result=E.screen(tmp_path,rows,req,base,'901')
    assert result['selected']=='last_two' and result['memory_excluded']=={'eager':'memory_limit'}
    assert len([r for r in rows if r['mode']=='eager'])==1

@pytest.mark.parametrize('change',['rank','batch','shape','initializer','profiled','missing_window','failed_exit'])
def test_invalid_timing_evidence_cannot_turn_green(tmp_path,change):
    req,base=identities();item=publish(tmp_path,'tile_all',0);d=tmp_path/'results/phases'/item['phase_id']
    if change=='failed_exit':
        p=d/'exit.json';r=P.checked(p);r.pop('content_hash');r['returncode']=1;p.write_text(__import__('json').dumps(P.sealed(r)))
        with pytest.raises(ValueError,match='failed child'):E.phase_result(tmp_path,item,req,base,'901')
        return
    p=d/'result.json';r=P.checked(p);r.pop('content_hash');v=r['timings'][1][0]
    if change=='rank':v['rank']=0
    elif change=='batch':v['local_batch']=128
    elif change=='shape':v['input_shapes'][0][-1]=64
    elif change=='initializer':v['initial_parameter_sha256']='wrong'
    elif change=='profiled':v['profiled']=True
    else:v['windows'].pop()
    p.write_text(__import__('json').dumps(P.sealed(r)))
    with pytest.raises(ValueError):E.timing(E.phase_result(tmp_path,item,req,base,'901'),'tile_all',base)

@pytest.mark.parametrize('ooms',[0,1])
def test_only_actual_recorded_cuda_oom_can_be_capacity_exclusion(tmp_path,ooms):
    req,base=identities();item=publish(tmp_path,'eager',0,status='cuda_oom',ooms=ooms)
    if ooms:assert E.phase_result(tmp_path,item,req,base,'901')['status']=='cuda_oom'
    else:
        with pytest.raises(ValueError,match='Unexplained'):E.phase_result(tmp_path,item,req,base,'901')

def test_profile_qualification_target_cannot_be_changed_after_screening(tmp_path,monkeypatch):
    req,base=identities();rows=bank(tmp_path)
    monkeypatch.setattr(P,'load',lambda output:(req,{},None,base))
    report=dict(schema=K.SCHEMA,complete=True,authorizes_training=False,request_sha256=req['content_hash'],source_sha256=req['source_sha256'],job='901',phases=rows,selected='half')
    with pytest.raises(ValueError,match='Selected execution'):E.review_raw(tmp_path,report,None)

def test_child_lifecycle_captures_exit_and_bounds_logs(tmp_path,monkeypatch):
    result=C.execute(tmp_path,[sys.executable,'-c',"import sys; print('out'); print('err',file=sys.stderr); sys.exit(3)"],'one',deadline=time.monotonic()+30,alive=lambda:None)
    assert result['returncode']==3 and not result['timeout']
    assert (tmp_path/'logs/children/one.out').read_text().strip()=='out'
    monkeypatch.setitem(K.POLICY,'log_limit',1024)
    with pytest.raises(ValueError,match='log budget'):C.execute(tmp_path,[sys.executable,'-c',"print('x'*10000)"],'two',deadline=time.monotonic()+30,alive=lambda:None)

def test_child_timeout_is_terminated_and_never_relabelled_success(tmp_path):
    result=C.execute(tmp_path,[sys.executable,'-c','import time; time.sleep(20)'],'wait',deadline=time.monotonic()+.2,alive=lambda:None)
    assert result['timeout'] and result['returncode']!=0

def test_all_capacity_exclusions_are_complete_screening_without_qualification(tmp_path,monkeypatch):
    req,base=identities();rows=[publish(tmp_path,m,0,status='memory_limit') for m in K.MODES]
    monkeypatch.setattr(P,'load',lambda output:(req,{},None,base))
    report=dict(schema=K.SCHEMA,complete=True,authorizes_training=False,request_sha256=req['content_hash'],source_sha256=req['source_sha256'],job='901',phases=rows,selected=None)
    result=E.review_raw(tmp_path,report,None)
    assert not result['passed'] and result['status']=='screening_complete_no_eligible_execution'
    assert result['numerical_qualification']=='not_run' and not result['authorizes_training']

def test_raw_storage_budget_never_deletes_existing_files(tmp_path,monkeypatch):
    import torch
    keep=tmp_path/'keep';keep.write_text('untouched')
    monkeypatch.setattr(P.shutil,'disk_usage',lambda path:type('Usage',(),{'free':0})())
    with pytest.raises(OSError,match='nothing deleted'):P.save(tmp_path,'sample.pt',{'x':torch.ones(1)})
    assert keep.read_text()=='untouched' and not (tmp_path/'results/sample.pt').exists()
    monkeypatch.setattr(P.shutil,'disk_usage',lambda path:type('Usage',(),{'free':10*2**30})())
    monkeypatch.setitem(K.POLICY,'raw_limit',8*2**20)
    with pytest.raises(ValueError,match='metadata reserve'):P.save(tmp_path,'sample.pt',{'x':torch.ones(1)})
    assert keep.exists()

def test_result_metadata_is_also_inside_the_total_persistent_cap(tmp_path,monkeypatch):
    monkeypatch.setitem(K.POLICY,'raw_limit',32)
    with pytest.raises(ValueError,match='raw budget'):P.write(tmp_path/'results/large.json',P.sealed({'value':'x'*100}))
    assert not (tmp_path/'results/large.json').exists()

@pytest.mark.parametrize('oom,qualification_passed',[(False,True),(True,True),('cuda_oom',True),('both_exclusions',True),(False,False)])
def test_coordinator_only_qualifies_fixed_selected_target_and_never_falls_back(tmp_path,monkeypatch,oom,qualification_passed):
    import json
    import signal
    from types import SimpleNamespace
    from part_ev_axial_memory import cli
    req,base=identities();launch={'python':sys.executable};prepared={'environment':{}}
    monkeypatch.setattr(C,'__file__',str(tmp_path/'source/part_ev_axial_memory/coordinator.py'))
    monkeypatch.setattr(P,'load',lambda output:(req,launch,prepared,base));monkeypatch.setattr(P,'reserve',lambda *a:None)
    protocol=SimpleNamespace(runtime_environment=lambda:{},write=lambda p,r:Path(p).write_text(json.dumps(r)))
    monkeypatch.setattr(cli,'context',lambda output:SimpleNamespace(protocol=protocol))
    monkeypatch.setattr(cli,'authenticate_job',lambda *a,**kw:{'job':'901'})
    monkeypatch.setenv('SLURM_JOB_END_TIME',str(time.time()+7200));monkeypatch.delenv('EVTRANSFORMER_SPORC_STOP_FILE',raising=False)
    calls=[]
    def execute(output,args,identifier,**kwargs):
        value=lambda key:args[args.index(key)+1]
        kind=value('--phase');mode=value('--mode');repeat=int(value('--repeat')) if '--repeat' in args else None
        calls.append((kind,mode,repeat));d=tmp_path/'results/phases'/identifier
        common=dict(schema=K.SCHEMA,request_sha256=req['content_hash'],source_sha256=req['source_sha256'],job='901',phase_id=identifier,
            authorizes_training=False,phase=kind,mode=mode,repeat=repeat,rank=0,world_size=2,gpu=base['runtime']['gpu'],peers=[base['runtime']['gpu']]*2,
            backend=dict(tf32=False,cudnn_tf32=False,cudnn_benchmark=False,fp16_reduced_precision_reduction=True))
        P.write(d/'started.json',P.sealed(dict(common,status='phase_started')))
        result=dict(common,status='complete')
        if kind=='timing':
            if oom=='both_exclusions' and mode=='last_two' or oom is True and mode=='eager':
                result.update(status='memory_limit',memory=[dict(allocated=35*2**30,reserved=37*2**30,ooms=0)]*2)
            elif oom and mode=='eager':
                result.update(status='cuda_oom',error_type='torch.cuda.OutOfMemoryError',
                    oom_evidence_policy=K.OOM_EVIDENCE_POLICY,origin='before_distributed_error_conversion',local_device_index=0,
                    peaks=dict(allocated=38*2**30,reserved=39*2**30,allocation_retries=2,ooms=1))
                P.write(d/'error_rank0.json',P.sealed(result))
                return dict(returncode=1,timeout=False,seconds=1.)
            else:result['timings']=[[timing(r,mode,n,2-.1*list(K.MODES).index(mode)) for n in K.POLICY['shapes']] for r in (0,1)]
        elif kind=='qualification':result['cases']=[[{'checks':{'passed':qualification_passed}}]]*2
        P.write(d/'result.json',P.sealed(result))
        return dict(returncode=1 if result['status']=='memory_limit' else 0,timeout=False,seconds=1.)
    monkeypatch.setattr(C,'execute',execute)
    monkeypatch.setattr(E,'review_raw',lambda *a,**kw:dict(passed=True,authorizes_training=False))
    handler=signal.getsignal(signal.SIGTERM)
    if qualification_passed:C.run_owned(tmp_path)
    else:
        with pytest.raises(ValueError,match='no fallback'):C.run_owned(tmp_path)
    selected='half' if oom=='both_exclusions' else 'last_two' if oom else 'eager'
    tail=[(kind,mode) for kind,mode,_ in calls if kind!='timing']
    assert tail==[(kind,selected) for kind in (('math','qualification','continuation') if qualification_passed else ('math','qualification'))]
    assert signal.getsignal(signal.SIGTERM)==handler
    if oom:assert len([row for row in calls if row[1]=='eager'])==1
    if oom=='both_exclusions':
        assert len([row for row in calls if row[1]=='last_two'])==1
        assert [(r,m) for kind,m,r in calls if kind=='timing' and r==1]==[(1,'half'),(1,'tile_all')]
    if not qualification_passed:assert not (tmp_path/'results/report.json').exists()

@pytest.mark.parametrize('error_type,error,allowed',[('DistBackendError','Connection closed by remote peer',True),('ValueError','invalid gradients',False)])
def test_oom_collateral_peer_abort_is_distinguished_from_other_errors(tmp_path,error_type,error,allowed):
    req,base=identities();item=publish(tmp_path,'eager',0,status='cuda_oom')
    d=tmp_path/'results/phases'/item['phase_id'];row=P.checked(d/'error_rank0.json');row.pop('content_hash')
    row.update(rank=1,status='error',error_type=error_type,error=error);row.pop('peaks')
    P.write(d/'error_rank1.json',P.sealed(row))
    if allowed:assert E.phase_result(tmp_path,item,req,base,'901')['status']=='cuda_oom'
    else:
        with pytest.raises(ValueError,match='Unexplained'):E.phase_result(tmp_path,item,req,base,'901')
