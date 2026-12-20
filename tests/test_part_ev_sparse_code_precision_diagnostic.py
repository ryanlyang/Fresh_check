"""Disposable diagnostic mathematics, source isolation and fake submission only."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from scripts import diagnose_part_ev_sparse_code_precision as D
from scripts import submit_part_ev_sparse_code_precision_diagnostic as S
from part_ev_sparse_code import model as M,verification as V,packets as Q,protocol as P,config as C

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def seal(row):return dict(row,content_hash=D.digest(row))


def fixture_campaign(tmp_path,*,full=False):
    repo=tmp_path/'repo';campaign=repo/'checkpoints/part_ev_sparse_code/generated';source=campaign/'source'
    source.mkdir(parents=True)
    if full:
        for package in P.SOURCE_PACKAGES:
            for old in (ROOT/package).rglob('*.py'):
                new=source/old.relative_to(ROOT);new.parent.mkdir(parents=True,exist_ok=True);new.write_bytes(old.read_bytes())
        for name in P.SOURCE_FILES:
            new=source/name;new.parent.mkdir(parents=True,exist_ok=True);new.write_bytes((ROOT/name).read_bytes())
    else:(source/'harmless.py').write_text('# synthetic source identity only\n')
    manifest=D.source_inventory(source);D.write_json(campaign/'source_manifest.json',manifest)
    launch=seal(dict(schema='part_ev_sparse_code_v2',source_sha256=D.digest(manifest),science_sha256=C.science_hash(),
        output=str(campaign.resolve()),python=sys.executable,account='fixture',qos='normal',qos_preflight={'cluster':'fixture'}))
    D.write_json(campaign/'launch.json',launch)
    prepared=seal(dict(schema=launch['schema'],source_sha256=launch['source_sha256'],launch_sha256=launch['content_hash'],
        science_sha256=C.science_hash(),authorizes_training=False,environment=P.runtime_environment() if full else {},
        data='/independent_data_must_never_be_opened'))
    D.write_json(campaign/'campaign.json',prepared)
    raw=dict(generated=True)
    if full:
        values=V.values(V.fixtures.batch(2,3,seed=618),torch.device('cpu'));geo=V.geometry(values[2])
        roles={role:D.run_role(M,V,'candidate',3,618,role,values,geo,torch.device('cpu'),instrument=False) for role in D.ROLES}
        raw=dict(n=3,seed=618,inputs=values,geometry=geo,gradients={k:r['gradients'] for k,r in roles.items()},
                 fp16_probe=dict(scale=256,scaled=roles['fp16']['scaled_gradients']),failure='generated fixture, not CUDA evidence')
    file=campaign/D.FAILED_FILE;file.parent.mkdir(parents=True);torch.save(raw,file)
    ref=dict(file=D.FAILED_FILE,bytes=file.stat().st_size,sha256=D.sha(file))
    D.write_json(campaign/'owned_write_index.json',seal(dict(schema='sparse_owned_writes_v1',files={D.FAILED_FILE:ref})))
    output=repo/S.NAMESPACE/'diagnostic'
    return repo,campaign,output


def test_recorded_remote_violation_stays_failed():
    ref=torch.tensor([.44048337958584066],dtype=torch.float64)
    row=D.compare(ref+.005524597675129803,ref,amp=True)
    assert not row['passed'] and row['maximum_tolerance_ratio']==pytest.approx(1.0221586608940998)
    assert row['allowed_l2']==pytest.approx(.0054048337958584065)


@pytest.mark.parametrize('kind',['missing','shape','empty','nan','inf'])
def test_invalid_numerical_arrays_are_json_safe_failures(kind):
    a=b=torch.ones(3)
    if kind=='missing':a=None
    elif kind=='shape':a=torch.ones(4)
    elif kind=='empty':a=b=torch.empty(0)
    else:a=torch.full((3,),float(kind))
    row=D.compare(a,b,amp=True);assert not row['passed'];json.dumps(row,allow_nan=False)


def test_all_violations_collected_instead_of_first_only():
    a={'a':torch.tensor([1.]),'b':torch.tensor([2.])};b={k:torch.zeros_like(v) for k,v in a.items()}
    row=D.gradient_report(a,b,lambda n,v:{n:v},amp=True)
    assert row['failed_units']==['a','b'] and row['failed_count']==2


def test_vjp_error_decomposition_is_exact_with_cancellation():
    g=torch.Generator().manual_seed(719);x=torch.randn(2,64,6,generator=g,dtype=torch.float64)
    y=x+.02*torch.randn(x.shape,generator=g,dtype=x.dtype)
    a=torch.randn(2,8,6,generator=g,dtype=x.dtype);b=a+.01*torch.randn(a.shape,generator=g,dtype=a.dtype)
    wa=D.conv_vjp(x,a)+.001;wb=D.conv_vjp(y,b)-.002
    def raw(xx,gg,w):return dict(traces={'head0_conv':dict(input=xx,cotangent=gg)},gradients={D.TARGET:w})
    row=D.decomposition(raw(x,a,wa),raw(y,b,wb))
    assert row['identity_residual_l2']<1e-12 and row['local_backward_term_l2']>0
    assert row['activation_term_l2']>0 and row['cotangent_term_l2']>0


@pytest.mark.parametrize('role',D.ROLES)
@pytest.mark.parametrize('arm',D.ARMS)
def test_tracing_preserves_values_gradients_BN_and_hooks(role,arm):
    values=V.values(V.fixtures.batch(2,3,seed=618),torch.device('cpu'));geo=V.geometry(values[2])
    traced=D.run_role(M,V,arm,3,618,role,values,geo,torch.device('cpu'))
    plain=D.run_role(M,V,arm,3,618,role,values,geo,torch.device('cpu'),instrument=False)
    assert torch.equal(traced['logits'],plain['logits'])
    assert all(torch.equal(g,plain['gradients'][k]) for k,g in traced['gradients'].items())
    assert len(traced['traces'])==20 and not plain['traces']
    assert D.retained_initialization(M,618)['mapped_dictionaries']==8
    assert traced['scale']==(256 if role=='fp16' else 1)


def test_trace_hooks_removed_on_exception():
    m=M.build_model(trim=False)
    before={n:(len(v._forward_hooks),len(v._forward_pre_hooks)) for n,v in m.named_modules()}
    with pytest.raises(RuntimeError),D.trace(m,256):raise RuntimeError('fault')
    assert before=={n:(len(v._forward_hooks),len(v._forward_pre_hooks)) for n,v in m.named_modules()}


def test_nonfinite_gradient_is_retained_as_failure_not_blamed_on_hooks():
    raw=dict(n=3,seed=618,roles={},trace_fidelity={})
    for role in D.ROLES:
        row=dict(gradients={'probe':torch.tensor([float('inf')])},logits=torch.zeros(2,10),traces={})
        raw['roles'][role]=deepcopy(row);raw['trace_fidelity'][role]=deepcopy(row)
    fidelity=D.summarize_fidelity(raw,lambda n,v:{n:v})
    for row in fidelity.values():
        assert row['nonfinite_units']==['probe'] and not row['numerical_fidelity_assessable']
        assert row['gradient_comparison']['failed_count']==1


@pytest.mark.parametrize('kind',['source','launch','prepared','failure','index'])
def test_original_authority_and_artifact_mutations_rejected(tmp_path,kind):
    repo,campaign,out=fixture_campaign(tmp_path);D.authenticate(campaign)
    if kind=='source':(campaign/'source/harmless.py').write_text('# changed\n')
    elif kind=='failure':(campaign/D.FAILED_FILE).write_bytes(b'changed')
    elif kind=='index':(campaign/'owned_write_index.json').write_text('{}')
    else:
        file=campaign/('launch.json' if kind=='launch' else 'campaign.json');row=D.read(file)
        row['science_sha256']='0'*64
        D.write_json(campaign/'unused.json',row);file.write_text(json.dumps(seal({k:v for k,v in row.items() if k!='content_hash'})))
    with pytest.raises((ValueError,KeyError)):D.authenticate(campaign)


def test_isolated_freeze_and_owned_paths_do_not_modify_original(tmp_path):
    repo,campaign,out=fixture_campaign(tmp_path);auth=D.authenticate(campaign)
    assert S.output_path(out,campaign,root=repo)==out.resolve()
    S.freeze(out,auth);D.verify_diagnostic_files(out)
    assert D.source_inventory(out/'source')==auth['source_manifest']
    assert D.authenticate(campaign)==auth
    with pytest.raises(FileExistsError):S.output_path(out,campaign,root=repo)
    for name in ('../foreign','a\\b','/absolute','C:/foreign'):
        with pytest.raises(ValueError):D.owned(out,name)
    (out/'diagnose.py').write_text('# changed')
    with pytest.raises(ValueError):D.verify_diagnostic_files(out)


def test_resource_request_and_no_production_dependency(tmp_path):
    argv=S.request(tmp_path,dict(account='fixture',qos='normal'))
    assert '--time=00:30:00' in argv and '--gres=gpu:gh200:1' in argv
    assert '--cpus-per-task=4' in argv and '--mem=32G' in argv
    assert not any('dependency' in x or 'train' in x or 'dispatch' in x for x in argv)
    text=S.worker_text(tmp_path,Path('/existing/env/bin/python'),'f'*64)
    assert 'CUDA_VISIBLE_DEVICES=' not in text and 'wait "$sp_diag_child"' in text
    bash='C:/Program Files/Git/bin/bash.exe' if sys.platform=='win32' else shutil.which('bash')
    worker=tmp_path/'worker.sh';worker.write_text(text,newline='\n')
    subprocess.run([bash,'-n',str(worker)],check=True,capture_output=True)


@pytest.mark.parametrize('ack',['12345','', 'unexpected','12345;foreign'])
def test_fake_scheduler_exactly_one_intent_and_no_duplicate(tmp_path,ack):
    repo,campaign,out=fixture_campaign(tmp_path);auth=D.authenticate(campaign);calls=[]
    def runner(argv,**kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv,0,stdout='test passed' if '--test-only' in argv else ack,stderr='')
    if ack=='12345':
        assert S.submit(out,auth,runner=runner)=='12345'
        assert D.read(out/'submission_receipt.json')['job']=='12345'
    else:
        with pytest.raises(ValueError):S.submit(out,auth,runner=runner)
        assert not (out/'submission_receipt.json').exists()
    assert D.read(out/'submission_intent.json')['status']=='unknown'
    with pytest.raises(FileExistsError):S.submit(out,auth,runner=runner)
    assert len(calls)==2 and sum('--test-only' not in c for c in calls)==1


def test_preflight_failure_does_not_submit(tmp_path):
    repo,campaign,out=fixture_campaign(tmp_path);calls=[]
    def runner(argv,**kw):
        calls.append(argv);return subprocess.CompletedProcess(argv,1,stdout='infeasible')
    with pytest.raises(subprocess.CalledProcessError):S.submit(out,D.authenticate(campaign),runner=runner)
    assert len(calls)==1 and not (out/'submission_intent.json').exists()


def test_readonly_plan_does_not_create_diagnostic_directory(tmp_path,monkeypatch,capsys):
    repo,campaign,out=fixture_campaign(tmp_path);monkeypatch.setattr(S,'ROOT',repo)
    original=S.output_path;monkeypatch.setattr(S,'output_path',lambda p,c:original(p,c,root=repo))
    assert S.main(['--mode','plan','--campaign',str(campaign),'--output',str(out)])==0
    assert not out.exists() and '"authorizes_training": false' in capsys.readouterr().out


def test_direct_worker_cannot_write_into_existing_campaign(tmp_path):
    out=tmp_path/'checkpoints/part_ev_sparse_code/existing';out.mkdir(parents=True)
    with pytest.raises(ValueError,match='outside campaigns'):D.execute(ROOT,out)
    assert not list(out.iterdir())


def test_no_native_or_candidate_model_or_gate_changes():
    assert C.SCIENCE['version']=='competitive_sparse_code_state_ev_v2'
    assert C.TURN_ON_WIDTH==.01 and C.AMP_GRADIENT_POLICY['fp16_probe_loss_scale']==256
    assert C.PARITY['amp_gradient_rtol']==.01 and C.PARITY['amp_gradient_atol']==.001
    # Diagnostic status never infers numerical admission from a report marker.
    assert 'authorizes_training=False' in Path(S.__file__).read_text()


def test_complete_frozen_worker_and_independent_raw_review(tmp_path):
    repo,campaign,out=fixture_campaign(tmp_path,full=True);auth=D.authenticate(campaign);S.freeze(out,auth)
    worker=out/'diagnose.py'
    command=[sys.executable,'-B',str(worker),'--mode','run','--source',str(out/'source'),'--output',str(out),'--device','cpu',
             '--expected-manifest-sha256',D.sha(out/'source_manifest.json')]
    done=subprocess.run(command,cwd=tmp_path,env=S.environment(),text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=240)
    assert done.returncode==0,done.stdout+done.stderr
    row=D.checked(out/'report.json');assert row['complete'] and len(row['cases'])==6
    assert row['execution']=='CPU_FP16_diagnostic_not_GPU_evidence' and not row['authorizes_training'] and not row['admission_eligible']
    assert sum(r['packet']['bytes'] for r in row['cases'])<=D.RAW_LIMIT
    reviewed=subprocess.run([sys.executable,'-B',str(worker),'--mode','review','--output',str(out)],cwd=tmp_path,env=S.environment(),text=True,capture_output=True,timeout=120)
    assert reviewed.returncode==0,reviewed.stdout+reviewed.stderr
    assert D.authenticate(campaign)==auth
    # Re-sealing only the top-level comparison cannot fake a clean report.
    report=deepcopy(row);report['cases'][0]['comparisons']['fp16_vs_fp32']['gradients']['failed_count']=99
    report=seal({k:v for k,v in report.items() if k!='content_hash'});(out/'report.json').write_text(json.dumps(report))
    rejected=subprocess.run([sys.executable,'-B',str(worker),'--mode','review','--output',str(out)],cwd=tmp_path,env=S.environment(),text=True,capture_output=True,timeout=120)
    assert rejected.returncode!=0 and 'do not reconstruct' in rejected.stderr
