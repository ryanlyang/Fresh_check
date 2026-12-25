"""CPU computations and independent diagnostic plumbing; no CUDA admission."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from part_ev_reciprocal_core_precision import compute as C,protocol as P,policy as K,cli
from part_ev_reciprocal_refinement_v2 import core_probe as O


@pytest.mark.parametrize('scalar',[True,False])
def test_unchanged_default_finite_program_and_every_gradient(scalar):
    torch.set_num_threads(2);case=(3,2409,.01);before=deepcopy(O.QUALIFICATION)
    expected=O.role(case,torch.device('cpu'),scalar=scalar,amp=True)
    actual,_=C.role(O,case,torch.device('cpu'),O.LOSS_SCALE,scalar=scalar)
    restored=C.unpack(actual,3,O.LOSS_SCALE)
    for name in ('force','output'):assert C.same_bits(restored[name],expected[name])
    for name in ('gradients','scaled_gradients'):
        assert all(C.same_bits(a,b) for a,b in zip(restored[name],expected[name]))
    assert O.QUALIFICATION==before and O.LOSS_SCALE==2**-20


def test_reduction_control_is_observed_and_restored_after_error():
    before=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    with pytest.raises(RuntimeError,match='deliberate'):
        with C.reduction(not before):
            assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not before
            raise RuntimeError('deliberate')
    assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is before


def test_real_trace_keeps_complete_program_bits_and_exposes_rounding():
    torch.set_num_threads(2);case=(7,4291,0.)
    a,_=C.role(O,case,torch.device('cpu'),O.LOSS_SCALE,scalar=True)
    b,matrices=C.role(O,case,torch.device('cpu'),O.LOSS_SCALE,scalar=True,capture=True)
    assert C.parity(a,b) and sum(x['phase']=='outer_backward' and x['out'].dtype==torch.float16 for x in matrices)==16
    assert sum(C.matrix_statistics(x)['nonzero_wide_to_zero_output'] for x in matrices)>0
    assert not C.same_bits(torch.tensor(0.),torch.tensor(-0.))
    packet=dict(case=list(case),power=-20,reduction=True,cpu=dict(untraced=a,traced=b,matrices=matrices),cuda=dict(untraced=a,traced=b,matrices=matrices))
    assert C.trace_checks(packet)['first_identical_inputs_different_output'] is None
    packet['cuda']=deepcopy(packet['cuda']);packet['cuda']['traced']['scaled_gradients'][-1].add_(1.)
    with pytest.raises(ValueError,match='Tracing changed'):C.trace_checks(packet)


def raw_case(case=(3,2409,.01)):
    a,_=C.role(O,case,torch.device('cpu'),O.LOSS_SCALE,scalar=False)
    s,_=C.role(O,case,torch.device('cpu'),O.LOSS_SCALE,scalar=True)
    fp=O.role(case,torch.device('cpu'),scalar=False,amp=False)['force']
    return dict(case=list(case),power=-20,reduction=True,roles=dict(analytic_amp=a,scalar_amp=s,cpu_scalar_amp=deepcopy(s)),first_force_fp32=fp)


def test_all_seven_leaves_are_checked_and_nonfinite_is_retained_as_failure():
    torch.set_num_threads(2);r=raw_case();assert not C.failures(C.case_checks(O,r))
    r['roles']['scalar_amp']['scaled_gradients'][-1].fill_(float('inf'))
    checks=C.case_checks(O,r)
    assert '/finite/scalar_amp' in C.failures(checks) and '/cpu_replay/q_raw' in C.failures(checks)
    json.dumps(checks,allow_nan=False)
    r['roles']['analytic_amp']['scaled_gradients'].pop()
    with pytest.raises(ValueError,match='seven-leaf'):C.case_checks(O,r)


def test_old_packet_must_have_exact_case_and_all_original_checks():
    torch.set_num_threads(2);r=raw_case();old=O.run_case(tuple(r['case']),torch.device('cpu'))
    assert not C.failures(C.old_checks(O,r,old))
    old['case'][1]=4291
    with pytest.raises(ValueError,match='case identity'):C.old_checks(O,r,old)


def complete_inventory():
    return dict(banks=[dict(reduction=red,power=p,case=list(c),checks={'passed':True}) for red,p in K.arms() for c in K.CASES],
        traces=[dict(reduction=red,case=list(c),checks={'first_identical_inputs_different_output':None}) for red in K.REDUCTIONS for c in K.TRACE_CASES])


@pytest.mark.parametrize('change',['missing','duplicate','extra','reordered','unknown_arm','integer_bool','missing_trace'])
def test_full_480_case_inventory_rejects_incomplete_or_relabelled_evidence(change):
    r=complete_inventory();assert len(C.summary(r)['arms'])==6
    if change=='missing':r['banks'].pop()
    elif change=='duplicate':r['banks'][-1]=deepcopy(r['banks'][0])
    elif change=='extra':r['banks'].append(deepcopy(r['banks'][0]))
    elif change=='reordered':r['banks'].reverse()
    elif change=='unknown_arm':r['banks'][-1]['power']=-17
    elif change=='integer_bool':r['banks'][0]['reduction']=1
    else:r['traces'].pop()
    with pytest.raises(ValueError):C.summary(r)


def test_collection_storage_roundtrip_and_independent_reconstruction(tmp_path,monkeypatch):
    torch.set_num_threads(2);cases=((3,2409,.01),(7,4291,0.));before=deepcopy(O.QUALIFICATION)
    monkeypatch.setattr(K,'CASES',cases);monkeypatch.setattr(K,'TRACE_CASES',cases);monkeypatch.setattr(O,'cases',lambda:list(cases))
    old=[O.run_case(c,torch.device('cpu')) for c in cases];progress=[]
    raw=C.collect(O,torch.device('cpu'),lambda n,v:P.save(tmp_path,n,v),lambda rank,index:old[index],progress=lambda **r:progress.append(r))
    assert len(raw['banks'])==12 and len(raw['traces'])==4 and progress
    for record in raw['banks']:
        packet=P.tensor_load(tmp_path/'results',record['raw'])
        assert C.case_checks(O,packet)=={k:v for k,v in record['checks'].items() if k!='old_gpu_reproduction'}
        if record['power']==-20 and record['reduction']:
            assert record['checks']['old_gpu_reproduction']==[C.old_checks(O,packet,old[list(cases).index(tuple(record['case']))])]*2
    for record in raw['traces']:assert C.trace_checks(P.tensor_load(tmp_path/'results',record['raw']))==record['checks']
    assert all(not r['failures'] for r in C.summary(raw)['arms']) and O.QUALIFICATION==before
    ref=raw['banks'][0]['raw'];path=tmp_path/'results'/ref['file'];path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Changed packet'):P.tensor_load(tmp_path/'results',ref)


def base_run(root):
    root.mkdir();(root/'source').mkdir();(root/'source/original.py').write_text('# original frozen dependency\n')
    manifest=P.inventory(root/'source');P.write(root/'source_manifest.json',manifest);h=K.digest(manifest)
    launch=P.sealed(dict(schema='part_ev_reciprocal_refinement_v2_sporc_v1',platform='sporc',output=str(root),source_sha256=h,
        science_sha256='science',python=sys.executable,account='account',qos='qos'))
    spec=P.sealed(dict(source_sha256=h,science_sha256='science',launch_sha256=launch['content_hash'],authorizes_training=False,environment={'fixture':True}))
    proofs=[]
    for rank in (0,1):
        rows=[]
        for i,case in enumerate(K.CASES):
            name=f'probes/local_rank{rank}/core/c{i:02d}.pt';path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(f'{rank}:{i}:synthetic'.encode())
            rows.append(dict(case=list(case),raw=dict(file=f'core/c{i:02d}.pt',bytes=path.stat().st_size,sha256=P.sha(path))))
        bank=dict(policy=O.POLICY,qualification_policy=deepcopy(O.QUALIFICATION),loss_scale=O.LOSS_SCALE,case_count=80,
            dtype='torch.float16',device='cuda',replaces_original_gate=True,authorizes_training=False,cases=rows)
        proofs.append(dict(rank=rank,world_size=2,job_id='22252949',root=f'probes/local_rank{rank}',source_package='part_ev_reciprocal_refinement_v2_source',
            gpu={'fixture':True},checks={'active_amp':{'force_bank':bank}}))
    b=P.sealed(dict(source_sha256=h,science_sha256='science',launch_sha256=launch['content_hash'],campaign_sha256=spec['content_hash'],
        job_id='22252949',runtime={'gpu':{'fixture':True}},checks={'independent':proofs}))
    for name,row in (('launch.json',launch),('campaign.json',spec),('benchmark.json',b)):P.write(root/name,row)
    return root


@pytest.fixture
def frozen(tmp_path,monkeypatch):
    root=base_run(tmp_path/'original');repo=Path(__file__).resolve().parents[1]
    files={name:(repo/name).read_bytes() for name in P.FILES}
    monkeypatch.setattr(P,'overlay',lambda repo:('test-commit',files))
    out=tmp_path/'diagnostic';P.prepare(root,out,repo)
    return root,out


def test_frozen_source_is_additive_self_contained_and_status_is_cold(frozen):
    original,out=frozen;r,l,_,_=P.load(out)
    assert len(r['inputs'])==160 and set(P.inventory(out/'source'))==P.FILES|{'original.py'}
    assert P.inventory(original/'source')=={'original.py':P.sha(original/'source/original.py')}
    env=dict(os.environ,PYTHONPATH=str(out/'source'),PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run([sys.executable,'-B',str(out/'source/scripts/manage_part_ev_reciprocal_core_precision.py'),'--mode','status','--output',str(out)],
        cwd=out,env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)==dict(authorizes_training=False,submission=None,report_present=False,error_present=False)
    with pytest.raises(FileExistsError):P.prepare(original,out,Path.cwd())


@pytest.mark.parametrize('change',['source','metadata','input','missing_overlay','science_binding','wrong_rank','duplicate_path'])
def test_changed_snapshot_or_copied_bank_rejected(frozen,change):
    _,out=frozen
    if change=='source':(out/'source/original.py').write_text('# changed')
    elif change=='metadata':(out/'base/launch.json').write_text('{}')
    elif change=='input':(out/'inputs/probes/local_rank0/core/c00.pt').write_bytes(b'bad')
    elif change=='missing_overlay':(out/'source'/next(iter(P.FILES))).unlink()
    else:
        b=P.checked(out/'base/benchmark.json');b.pop('content_hash')
        if change=='science_binding':b['science_sha256']='changed'
        elif change=='wrong_rank':b['checks']['independent'][1]['world_size']=1
        else:b['checks']['independent'][1]['checks']['active_amp']['force_bank']['cases'][1]['raw']=deepcopy(b['checks']['independent'][1]['checks']['active_amp']['force_bank']['cases'][0]['raw'])
        (out/'base/benchmark.json').write_text(json.dumps(P.sealed(b)))
        req=P.checked(out/'request.json');req.pop('content_hash');req['base_metadata']['benchmark.json']=P.sha(out/'base/benchmark.json')
        (out/'request.json').write_text(json.dumps(P.sealed(req)))
    with pytest.raises(ValueError):P.load(out)


def test_original_policy_binding_rejects_incomplete_bank_before_copy(tmp_path):
    root=base_run(tmp_path/'original');b=P.checked(root/'benchmark.json');b.pop('content_hash')
    b['checks']['independent'][1]['checks']['active_amp']['force_bank']['cases'].pop()
    (root/'benchmark.json').write_text(json.dumps(P.sealed(b)))
    with pytest.raises(ValueError,match='complete adopted core'):P.base(root)


@pytest.mark.parametrize('name',['../escape.pt','/absolute','a\\b','a:b','a//b','./a','a/../b'])
def test_noncanonical_packet_paths_rejected(tmp_path,name):
    with pytest.raises(ValueError):P.owned(tmp_path,name)


def test_raw_limits_and_free_reserve_fail_without_deleting(tmp_path,monkeypatch):
    sentinel=tmp_path/'keep';sentinel.write_text('keep')
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=0))
    with pytest.raises(OSError,match='nothing deleted'):P.save(tmp_path,'tiny.pt',{'x':torch.ones(1)})
    assert sentinel.read_text()=='keep' and not (tmp_path/'results/tiny.pt').exists()
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=20*2**30))
    monkeypatch.setattr(K,'PACKET_LIMIT',1)
    with pytest.raises(ValueError,match='budget'):P.save(tmp_path,'tiny.pt',{'x':torch.ones(1)})
    assert sentinel.exists()


def test_git_archive_overlay_requires_exact_committed_dependencies(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();live=Path(__file__).resolve().parents[1]
    subprocess.run(['git','init','-q',str(repo)],check=True)
    for name in P.FILES:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((live/name).read_bytes())
    subprocess.run(['git','-C',str(repo),'add','--all'],check=True,capture_output=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture'],check=True)
    _,files=P.overlay(repo);assert set(files)==P.FILES
    (repo/'part_ev_reciprocal_core_precision/policy.py').write_text('# altered')
    with pytest.raises(ValueError,match='Commit/synchronize'):P.overlay(repo)


@contextmanager
def fake_lock(*args,**kwargs):yield


def scheduler_fixture(frozen,monkeypatch,answer='123456'):
    _,out=frozen;req,launch,spec,_=P.load(out);calls=[]
    def command(args,**kwargs):calls.append(args);return answer
    def write(path,row):Path(path).write_text(json.dumps(row))
    S=SimpleNamespace(command=command,environment=lambda *a:{},preflight=lambda *a:None)
    c=SimpleNamespace(protocol=SimpleNamespace(file_lock=fake_lock,write=write,runtime_environment=lambda:spec['environment']),port=lambda name:S)
    monkeypatch.setattr(cli,'context',lambda root:c)
    return out,req,launch,c,S,calls


def test_single_submission_fixed_resources_and_idempotent_acknowledgement(frozen,monkeypatch):
    out,_,_,_,_,calls=scheduler_fixture(frozen,monkeypatch)
    r=cli.submit(out);again=cli.submit(out)
    assert r['job']==again['job']=='123456' and len(calls)==1 and not r['authorizes_training']
    assert all(v in calls[0] for v in ('--time=45','--gres=gpu:a100:1','--cpus-per-task=4','--mem=16G'))
    assert not any('depend' in v or 'train' in v for v in calls[0])


def test_ambiguous_submission_keeps_durable_unknown_and_blocks_retry(frozen,monkeypatch):
    out,_,_,_,_,calls=scheduler_fixture(frozen,monkeypatch,answer='ambiguous acknowledgement')
    with pytest.raises(ValueError,match='Unknown acknowledgement'):cli.submit(out)
    assert P.checked(out/'submission.json')['status']=='unknown'
    with pytest.raises(ValueError,match='never resubmit'):cli.submit(out)
    assert len(calls)==1


@pytest.mark.parametrize('change',['none','owner','account','qos','state','exit','gpu','cpu','memory','logs','command'])
def test_actual_slurm_identity_and_resource_authentication(frozen,monkeypatch,change):
    out,req,launch,c,S,_=scheduler_fixture(frozen,monkeypatch);cli.submit(out)
    argv=cli.request(out,launch);fields=['123456','owner','account','tier3','qos',K.JOB_NAME,'COMPLETED','0:0',
        'cpu=4,mem=16G,node=1,gres/gpu=1,gres/gpu:a100=1','','',str(out/'logs/reciprocal_core_precision_123456.out'),str(out/'logs/reciprocal_core_precision_123456.err')]
    fields[10]=shlex.join(argv)
    changes={'owner':(1,'foreign'),'account':(2,'foreign'),'qos':(4,'foreign'),'state':(6,'FAILED'),'exit':(7,'1:0'),
        'gpu':(8,'cpu=4,mem=16G,node=1,gres/gpu=2,gres/gpu:a100=2'),'cpu':(8,'cpu=8,mem=16G,node=1,gres/gpu:a100=1'),
        'memory':(8,'cpu=4,mem=8G,node=1,gres/gpu:a100=1'),'logs':(11,'foreign.out'),'command':(10,shlex.join([v.replace('--time=45','--time=60') for v in argv]))}
    if change in changes:i,v=changes[change];fields[i]=v
    S.command=lambda *a,**kw:'|'.join(fields);S.scheduler_user=lambda:'owner'
    # The exact installed helper is also independently tested by port tests;
    # use its real path check here rather than accepting saved boolean flags.
    def logs(output,name,job,args,stdout,stderr):
        if stdout not in (str(out/'logs/%x_%j.out'),str(out/f'logs/{name}_{job}.out')) or stderr not in (str(out/'logs/%x_%j.err'),str(out/f'logs/{name}_{job}.err')):raise ValueError('logs changed')
    S.verify_log_paths=logs
    if change=='none':assert cli.authenticate(out)['job']=='123456'
    else:
        with pytest.raises(ValueError):cli.authenticate(out)


def test_worker_may_authenticate_its_own_running_unknown_intent(frozen,monkeypatch):
    out,req,launch,c,S,_=scheduler_fixture(frozen,monkeypatch)
    P.write(out/'submission.json',P.sealed(dict(status='unknown',diagnostic_sha256=req['content_hash'],request=cli.request(out,launch))))
    fields=['123456','owner','account','tier3','qos',K.JOB_NAME,'RUNNING','0:0','cpu=4,mem=16G,node=1,gres/gpu:a100=1','',shlex.join(cli.request(out,launch)),str(out/'logs/%x_%j.out'),str(out/'logs/%x_%j.err')]
    S.command=lambda *a,**kw:'|'.join(fields);S.scheduler_user=lambda:'owner';S.verify_log_paths=lambda *a:None
    with pytest.raises(ValueError,match='Unknown'):cli.authenticate(out,state='RUNNING',job='123456')
    assert cli.authenticate(out,state='RUNNING',job='123456',unknown=True)['job']=='123456'
    assert P.checked(out/'submission.json')['status']=='unknown'


def test_review_rebuilds_raw_comparisons_and_rejects_agreeing_forged_roles(tmp_path,monkeypatch):
    """Exercise the full reviewer with real math; only scheduler/source binding is mocked."""
    torch.set_num_threads(2);cases=((3,2409,.01),)
    monkeypatch.setattr(K,'CASES',cases);monkeypatch.setattr(K,'TRACE_CASES',())
    monkeypatch.setattr(O,'cases',lambda:list(cases))
    old=O.run_case(cases[0],torch.device('cpu'))
    raw=C.collect(O,torch.device('cpu'),lambda n,v:P.save(tmp_path,n,v),lambda rank,index:old)
    proofs=[]
    for rank in (0,1):
        path=tmp_path/f'inputs/probes/local_rank{rank}/core.pt';path.parent.mkdir(parents=True);torch.save(old,path)
        ref=dict(file='core.pt',bytes=path.stat().st_size,sha256=P.sha(path))
        bank=dict(policy=O.POLICY,qualification_policy=deepcopy(O.QUALIFICATION),loss_scale=O.LOSS_SCALE,
            case_count=1,cases=[dict(case=list(cases[0]),raw=ref)],dtype='torch.float16',device='cuda',
            replaces_original_gate=True,authorizes_training=False)
        proofs.append(dict(checks={'active_amp':{'force_bank':bank}}))
    req=dict(content_hash='request',source_sha256='source');spec=dict(environment={'test':True});b=dict(checks={'independent':proofs})
    monkeypatch.setattr(P,'load',lambda output:(req,{},spec,b))
    monkeypatch.setattr(cli,'context',lambda output:SimpleNamespace(protocol=SimpleNamespace(runtime_environment=lambda:spec['environment'])))
    monkeypatch.setattr(cli,'authenticate',lambda output:dict(job='123456'))
    report=dict(schema=K.SCHEMA,complete=True,scope=K.SCOPE,job='123456',request_sha256='request',source_sha256='source',raw=raw,
        authorizes_training=False,changes_admission=False,adopts_alternative=False)
    P.write(tmp_path/'results/report.json',P.sealed(report))
    result=cli.review(tmp_path)
    assert all(not r['failures'] for r in result['summary']['arms']) and not result['authorizes_training']
    row=raw['banks'][1];packet=P.tensor_load(tmp_path/'results',row['raw'])
    for role in packet['roles'].values():role['scaled_gradients'][-1].add_(1000*2.**row['power'])
    # All saved programs now agree. Recompute their checks to show that this
    # agreement alone is insufficient; the CPU scalar replay must catch it.
    assert not C.failures(C.case_checks(O,packet))
    path=tmp_path/'results'/row['raw']['file'];torch.save(packet,path)
    row['raw'].update(bytes=path.stat().st_size,sha256=P.sha(path))
    (tmp_path/'results/report.json').write_text(json.dumps(P.sealed(report)))
    reviewed=cli.review(tmp_path)
    failure=reviewed['summary']['arms'][1]['failures'][0]
    assert '/regenerated_cpu_reference/q_raw' in failure['failed']
    assert not reviewed['authorizes_training'] and not reviewed['adopts_alternative']
