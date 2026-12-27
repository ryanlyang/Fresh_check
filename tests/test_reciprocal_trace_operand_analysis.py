"""Saved-trace analysis only: synthetic matrices and real CPU trace fixtures."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
import torch
from scripts import analyze_part_ev_reciprocal_core_traces as A

ROOT=Path(__file__).resolve().parents[1]


def event(value=1.,*,dtype=torch.float32,phase='outer_backward',batch=False):
    a=torch.tensor([[value,2.],[3.,4.]],dtype=dtype);b=torch.tensor([[1.,-2.],[.5,3.]],dtype=dtype)
    if batch:a=a.unsqueeze(0).repeat(2,1,1);b=b.unsqueeze(0).repeat(2,1,1)
    return dict(op='aten.bmm.default' if batch else 'aten.mm.default',phase=phase,a=a,b=b,out=a@b)


def test_reordered_independent_events_match_by_operands_and_expose_output_changes():
    a,b,c=event(1.),event(5.),event(9.)
    altered=deepcopy(b);altered['out'][0,1]+=3.
    result=A.match_events([a,b,c],[c,deepcopy(a),altered])
    assert result['counts']['unique_pairs']==3 and result['counts']['bitwise_different_pairs']==1
    changed=[g for g in result['groups'] if g.get('comparison',{}).get('bitwise_equal') is False]
    assert len(changed)==1 and changed[0]['cpu_indices']==[1] and changed[0]['cuda_indices']==[2]
    assert changed[0]['comparison']['l2_difference']==3. and changed[0]['comparison']['max_abs_difference']==3.
    assert 'not a shared causal order' in result['interpretation']


@pytest.mark.parametrize('counts',[(2,2),(2,1),(1,3)])
def test_identical_repeated_operands_are_never_given_an_arbitrary_pairing(counts):
    cpu=[event() for _ in range(counts[0])];cuda=[event() for _ in range(counts[1])]
    cpu[-1]['out'][0,0]+=1.
    result=A.match_events(cpu,cuda);group=result['groups'][0]
    assert result['counts']['unique_pairs']==0 and result['counts']['ambiguous_groups']==1
    assert result['counts']['ambiguous_cpu_events']==counts[0]
    assert result['counts']['ambiguous_cuda_events']==counts[1]
    assert group['status']=='ambiguous_repeated_operands' and 'comparison' not in group


def test_no_common_operands_is_an_explicit_non_result():
    result=A.match_events([event(1.)],[event(5.)])
    assert result['comparison_scope']=='no_unambiguous_comparisons'
    assert result['counts']['unmatched_cpu_events']==result['counts']['unmatched_cuda_events']==1
    assert result['counts']['unique_pairs']==0
    assert 'passed' not in result


@pytest.mark.parametrize('change',['phase','dtype','op','values','signed_zero'])
def test_shape_similarity_cannot_substitute_for_exact_problem_identity(change):
    left=event();right=deepcopy(left)
    if change=='phase':right['phase']='forward_and_internal_force_backward'
    elif change=='dtype':right={k:v.half() if isinstance(v,torch.Tensor) else v for k,v in right.items()}
    elif change=='op':right=event(batch=True)
    elif change=='values':right['a'][0,0]+=1.
    else:left['a'][0,0]=0.;right['a'][0,0]=-0.
    assert A.match_events([left],[right])['counts']['unique_pairs']==0


def test_output_signed_zero_is_distinguished_from_nonzero_numerical_error():
    left=event();right=deepcopy(left);left['out'][0,0]=0.;right['out'][0,0]=-0.
    pair=A.match_events([left],[right])['groups'][0]['comparison']
    assert not pair['bitwise_equal'] and pair['numerically_equal'] and pair['l2_difference']==0.


def test_noncontiguous_copies_match_logical_values_without_claiming_original_layout():
    left=event();right=deepcopy(left)
    right['a']=right['a'].t().contiguous().t();right['b']=right['b'].t().contiguous().t()
    assert left['a'].stride()!=right['a'].stride()
    result=A.match_events([left],[right])
    assert result['counts']['unique_pairs']==1 and result['counts']['bitwise_equal_pairs']==1
    assert 'original device strides' in result['interpretation']


def test_batched_reference_and_error_norms_against_explicit_scalar_arithmetic():
    left=event(batch=True);right=deepcopy(left);right['out'][1,0,1]+=4.
    expected=[[[sum(float(left['a'][q,i,k])*float(left['b'][q,k,j]) for k in range(2)) for j in range(2)] for i in range(2)] for q in range(2)]
    assert torch.equal(left['out'].double(),torch.tensor(expected,dtype=torch.float64))
    result=A.match_events([left],[right]);pair=result['groups'][0]['comparison']
    assert pair['l2_difference']==4. and pair['max_abs_difference']==4.
    assert result['events']['cpu'][0]['wide_reference']['l2_error_to_fp64_product']==0.
    assert result['events']['cuda'][0]['wide_reference']['max_abs_error_to_fp64_product']==4.


@pytest.mark.parametrize('change',['nan','inf','empty','wrong_shape','wrong_operator','unknown_phase','wrong_dtype','missing_key'])
def test_malformed_or_nonfinite_events_cannot_produce_a_comparison(change):
    row=event()
    if change=='nan':row['out'][0,0]=float('nan')
    elif change=='inf':row['a'][0,0]=float('inf')
    elif change=='empty':row['a']=torch.empty(0,2)
    elif change=='wrong_shape':row['out']=torch.ones(2,3)
    elif change=='wrong_operator':row['op']='aten.bmm.default'
    elif change=='unknown_phase':row['phase']='unobserved'
    elif change=='wrong_dtype':row['out']=row['out'].double()
    else:row.pop('a')
    with pytest.raises(ValueError):A.match_events([row],[event()])


def test_bounded_trace_inventory_and_digest_lookup_are_checked_independently(monkeypatch):
    with pytest.raises(ValueError):A.match_events([],[])
    with pytest.raises(ValueError):A.match_events([event()]*(A.MAX_EVENTS+1),[event()])
    monkeypatch.setattr(A,'tensor_id',lambda t:dict(dtype=str(t.dtype),shape=list(t.shape),sha256='simulated_bad_lookup'))
    with pytest.raises(ValueError,match='identical problems'):A.match_events([event(1.)],[event(2.)])


def test_match_analysis_is_read_only_and_does_not_consume_rng_or_cuda(monkeypatch):
    rows=[event(dtype=torch.float16),event(5.)];saved=deepcopy(rows);rng=torch.get_rng_state().clone()
    monkeypatch.setattr(torch.cuda,'is_available',lambda:(_ for _ in ()).throw(AssertionError('CUDA query')))
    result=A.match_events(rows,list(reversed(deepcopy(rows))))
    assert result['counts']['unique_pairs']==2 and torch.equal(rng,torch.get_rng_state())
    for a,b in zip(rows,saved):
        for name in ('a','b','out'):assert A.same_bits(a[name],b[name])


def test_real_cpu_operator_trace_recovers_comparisons_after_scheduling_permutation():
    from part_ev_reciprocal_core_precision import compute as C
    from part_ev_reciprocal_refinement_v2 import core_probe as core
    torch.set_num_threads(2);case=(7,4291,0.)
    value,matrices=C.role(core,case,torch.device('cpu'),core.LOSS_SCALE,scalar=True,capture=True)
    reordered=list(reversed(deepcopy(matrices)))
    packet=dict(case=list(case),power=-20,reduction=True,
        cpu=dict(untraced=value,traced=value,matrices=matrices),cuda=dict(untraced=value,traced=value,matrices=reordered))
    old=C.trace_checks(packet);assert not old['aligned_sequence'] and old['comparisons']==[]
    result=A.match_events(matrices,reordered)
    assert result['cpu_events']==result['cuda_events']==49 and result['counts']['unique_pairs']>0
    assert result['counts']['bitwise_different_pairs']==0
    assert result['counts']['unique_pairs']+result['counts']['ambiguous_cpu_events']==49


def source_fixture(tmp_path):
    d=tmp_path/'saved';(d/'source').mkdir(parents=True)
    (d/'source/a.py').write_text('# immutable source\n')
    manifest={'a.py':A.sha(d/'source/a.py')}
    req=dict(schema=A.DIAGNOSTIC_SCHEMA,output=str(d),python=sys.executable,original=str(tmp_path/'campaign'),source_sha256=A.digest(manifest))
    (d/'source_manifest.json').write_text(json.dumps(manifest))
    (d/'request.json').write_text(json.dumps(dict(req,content_hash=A.digest(req))))
    return d,req


@pytest.mark.parametrize('change',['source','extra','metadata','escape','duplicate_json'])
def test_bootstrap_rejects_changed_source_before_import(tmp_path,change):
    d,req=source_fixture(tmp_path);assert A.authenticate_source(d)['source_sha256']==req['source_sha256']
    if change=='source':(d/'source/a.py').write_text('# changed')
    elif change=='extra':(d/'source/b.py').write_text('# unlisted')
    elif change=='metadata':(d/'request.json').write_text('{}')
    elif change=='duplicate_json':(d/'source_manifest.json').write_text('{"a.py":"one","a.py":"two"}')
    else:
        manifest={'../escape.py':'x'};req['source_sha256']=A.digest(manifest)
        (d/'source_manifest.json').write_text(json.dumps(manifest));(d/'request.json').write_text(json.dumps(dict(req,content_hash=A.digest(req))))
    with pytest.raises(ValueError):A.authenticate_source(d)


def test_report_is_small_exclusive_and_outside_all_input_directories(tmp_path,monkeypatch):
    d,req=source_fixture(tmp_path);before={p:A.sha(p) for p in d.rglob('*') if p.is_file()}
    for bad in (d/'report.json',Path(req['original'])/'report.json'):
        with pytest.raises(ValueError):A.report_path(d,bad,req)
    target=A.report_path(d,tmp_path/'analysis.json',req);A.write_report(target,{'analysis_complete':True,'authorizes_training':False})
    assert A.checked(target)['authorizes_training'] is False
    with pytest.raises(ValueError):A.report_path(d,target,req)
    with pytest.raises(FileExistsError):A.write_report(target,{})
    monkeypatch.setattr(A,'REPORT_LIMIT',8)
    with pytest.raises(ValueError,match='2-MiB'):A.write_report(tmp_path/'large.json',{'x':'x'*20})
    assert not (tmp_path/'large.json').exists()
    assert before=={p:A.sha(p) for p in d.rglob('*') if p.is_file()}


def test_json_nonfinite_metadata_and_python310_syntax(tmp_path):
    p=tmp_path/'bad.json';p.write_text('{"x":NaN}')
    with pytest.raises(ValueError,match='Nonfinite'):A.read(p)
    import ast
    ast.parse((ROOT/'scripts/analyze_part_ev_reciprocal_core_traces.py').read_text(),feature_version=(3,10))


@pytest.fixture
def archive(tmp_path,monkeypatch):
    """Real packet hashing/validators, reduced synthetic inventory; no scheduler."""
    from part_ev_reciprocal_core_precision import protocol as P,compute as C,policy as K
    from part_ev_reciprocal_refinement_v2 import core_probe as core
    case=(65,4291,0.);n=65;d=tmp_path/'saved';d.mkdir()
    monkeypatch.setattr(K,'CASES',(case,));monkeypatch.setattr(K,'TRACE_CASES',(case,))
    shapes=((2,n,128),(2,n,128),(2,8,n,n),(8,16,128),(512,128),(),())
    role=dict(force=torch.zeros(2,n,128),output=torch.zeros(2,n,128),scaled_gradients=[torch.zeros(s) for s in shapes])
    raw=dict(banks=[],traces=[])
    for red,power in K.arms():
        packet=dict(case=list(case),power=power,reduction=red,roles={name:deepcopy(role) for name in ('analytic_amp','scalar_amp','cpu_scalar_amp')},first_force_fp32=role['force'].clone())
        ref=P.save(d,f'banks/{red}_{power}.pt',packet)
        raw['banks'].append(dict(case=list(case),power=power,reduction=red,raw=ref,checks=C.case_checks(core,packet)))
    for red in K.REDUCTIONS:
        rows=[event(dtype=torch.float16),event(5.,batch=True)]
        packet=dict(case=list(case),power=-20,reduction=red,cpu=dict(untraced=role,traced=role,matrices=rows),
            cuda=dict(untraced=role,traced=role,matrices=list(reversed(deepcopy(rows)))))
        raw['traces'].append(dict(case=list(case),reduction=red,raw=P.save(d,f'traces/{red}.pt',packet),checks=C.trace_checks(packet)))
    req=dict(source_sha256='b'*64,content_hash='a'*64)
    report=dict(schema=A.DIAGNOSTIC_SCHEMA,job='22263279',complete=True,raw=raw)
    P.write(d/'results/report.json',P.sealed(report))
    api=SimpleNamespace(load=lambda path:(req,None,None,None),checked=P.checked,sha=P.sha,tensor_load=P.tensor_load,verify_ref=P.verify_ref)
    reviewed=dict(schema=A.DIAGNOSTIC_SCHEMA,complete=True,source_sha256=req['source_sha256'],allocation={'job':'22263279'},
        authorizes_training=False,changes_admission=False,adopts_alternative=False,summary=C.summary(raw))
    return SimpleNamespace(d=d,P=api,C=C,core=core,reviewed=reviewed,report=report,sha=P.sha(d/'results/report.json'))


def analyze(f):return A.analyze_archive(f.d,f.P,f.C,f.core,f.reviewed,reviewed_report_sha256=f.sha)


def test_archive_reconstructs_trace_and_six_case_values_without_changing_any_input(archive):
    f=archive;before={p:A.sha(p) for p in f.d.rglob('*') if p.is_file()}
    result=analyze(f)
    assert result['analysis_complete'] and all(result[k] is False for k in ('authorizes_training','changes_admission','adopts_alternative'))
    assert len(result['persistent_case'])==6 and len(result['traces'])==2
    assert all(not v['original_positional_alignment'] and v['analysis']['counts']['unique_pairs']==2 for v in result['traces'])
    assert result['higher_precision_derivative_reference'].startswith('not_run')
    assert before=={p:A.sha(p) for p in f.d.rglob('*') if p.is_file()}
    assert A.summary(result)['arm_failed_cases'][0]['failed_cases']==0


@pytest.mark.parametrize('field',['complete','source_sha256','authorizes_training','changes_admission','adopts_alternative','job'])
def test_full_review_authority_cannot_be_replaced_by_producer_flags(archive,field):
    f=archive
    if field=='job':f.reviewed['allocation']['job']='foreign'
    elif field=='source_sha256':f.reviewed[field]='foreign'
    elif field=='complete':f.reviewed[field]=False
    else:f.reviewed[field]=True
    with pytest.raises(ValueError,match='independently rebuilt'):analyze(f)


def test_changed_packet_and_changed_reviewed_report_are_rejected(archive):
    f=archive;ref=f.report['raw']['traces'][0]['raw'];path=f.d/'results'/ref['file'];saved=path.read_bytes()
    path.write_bytes(saved+b'changed')
    with pytest.raises(ValueError,match='Changed packet'):analyze(f)
    path.write_bytes(saved)
    with pytest.raises(ValueError,match='independently reviewed bytes'):
        A.analyze_archive(f.d,f.P,f.C,f.core,f.reviewed,reviewed_report_sha256='wrong')


def test_mid_analysis_report_change_blocks_publication(archive):
    f=archive;original=f.P.load;calls=[]
    def load(path):
        calls.append(path)
        if len(calls)==2:
            p=f.d/'results/report.json';p.write_text(p.read_text()+'\n')
        return original(path)
    f.P.load=load
    with pytest.raises(ValueError,match='changed during analysis'):analyze(f)


def test_cold_cli_reaches_frozen_reviewer_and_never_bypasses_its_failure(tmp_path):
    d,req=source_fixture(tmp_path)
    root=d/'source/part_ev_reciprocal_core_precision';root.mkdir()
    for name in ('__init__.py','protocol.py','compute.py'):(root/name).write_text('')
    (root/'protocol.py').write_text("from pathlib import Path\nimport hashlib\ndef sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()\n")
    (root/'cli.py').write_text("def review(directory):raise RuntimeError('FROZEN_REVIEW_REQUIRED_AND_NOT_BYPASSED')\n")
    manifest={p.relative_to(d/'source').as_posix():A.sha(p) for p in (d/'source').rglob('*') if p.is_file()}
    req['source_sha256']=A.digest(manifest)
    (d/'source_manifest.json').write_text(json.dumps(manifest));(d/'request.json').write_text(json.dumps(dict(req,content_hash=A.digest(req))))
    (d/'results').mkdir();(d/'results/report.json').write_text('{}')
    before={p:A.sha(p) for p in d.rglob('*') if p.is_file()}
    target=tmp_path/'analysis.json'
    result=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/analyze_part_ev_reciprocal_core_traces.py'),
        '--diagnostic',str(d),'--report',str(target)],cwd=tmp_path,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),text=True,capture_output=True)
    assert result.returncode!=0 and 'FROZEN_REVIEW_REQUIRED_AND_NOT_BYPASSED' in result.stderr
    assert not target.exists() and before=={p:A.sha(p) for p in d.rglob('*') if p.is_file()}
