from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from scripts import review_part_ev_reciprocal_v2_core_replay as R
from part_ev_reciprocal_refinement_v2 import core_probe as C


def bank(cases):
    return dict(policy=C.POLICY,qualification_policy=deepcopy(C.QUALIFICATION),loss_scale=C.LOSS_SCALE,
        case_count=len(cases),cases=[dict(case=list(case),raw={'case_index':i}) for i,case in enumerate(cases)],
        dtype='torch.float16',device='cuda',replaces_original_gate=True,authorizes_training=False)


@pytest.mark.parametrize('change',['missing','reordered','duplicate','cpu','scale','policy','qualification','count','legacy'])
def test_entire_actual_80_case_identity_is_mandatory(change):
    row=bank(C.cases());assert len(R.bank_identity(C,row))==80
    if change=='missing':row['cases'].pop()
    elif change=='reordered':row['cases'].reverse()
    elif change=='duplicate':row['cases'][-1]=deepcopy(row['cases'][0])
    elif change=='cpu':row['device']='cpu'
    elif change=='scale':row['loss_scale']=1.
    elif change=='policy':row['policy']='legacy'
    elif change=='count':row['case_count']=79
    elif change=='legacy':row['replaces_original_gate']=False
    else:row['qualification_policy']['loss_scale']=1.
    with pytest.raises(ValueError,match='ordered'):R.bank_identity(C,row)


def test_real_scalar_math_and_full_array_gradient_comparisons():
    torch.set_num_threads(2);case=(3,2409,.01)
    raw=C.run_case(case,torch.device('cpu'));reference=C.role(case,torch.device('cpu'),scalar=True,amp=True)
    result=R.compare_case(C,raw,reference)
    assert not result['same_device_failures'] and not result['cpu_replay_failures']
    assert set(result['cpu_replay'])=={'force','output',*C.NAMES}
    # Mutually consistent forged arrays must still fail independent replay.
    forged=deepcopy(raw)
    for role in forged['roles'].values():
        role['force'].zero_();role['output'].zero_()
        for key in ('gradients','scaled_gradients'):
            for tensor in role[key]:tensor.zero_()
    result=R.compare_case(C,forged,reference)
    assert not result['same_device_failures'] and result['cpu_replay_failures']
    assert result['largest_errors']


def test_diagnostic_continues_past_first_failure_for_all_80_cases_and_both_ranks():
    # Cheap synthetic per-case arrays isolate loop/coverage behavior; the test
    # above independently exercises the real scalar program and exact bounds.
    rows=[bank(C.cases()),bank(C.cases())];visited=[];generated=[]
    fake=SimpleNamespace(cases=C.cases,POLICY=C.POLICY,QUALIFICATION=C.QUALIFICATION,LOSS_SCALE=C.LOSS_SCALE,
        NAMES=C.NAMES,compare=C.compare,comparisons=lambda raw:{'finite':{'passed':True}})
    def role():return dict(force=torch.ones(2,1,1),output=torch.ones(2,1,1),gradients=[torch.ones(1) for _ in C.NAMES])
    def reference(case):generated.append(case);return role()
    def load(rank,ref):
        index=ref['case_index'];visited.append((rank,index));value=role()
        if index in (0,79):value['gradients'][1].add_(1)
        return dict(case=list(C.cases()[index]),roles={'scalar_amp':value})
    result=R.analyze(fake,rows,load,reference)
    assert len(generated)==80 and len(visited)==160 and len(set(visited))==160
    assert [len(r['cases']) for r in result]==[80,80]
    assert [r['cpu_replay_failures'] for r in result[0]['cases'] if r['cpu_replay_failures']]==[['/anchor'],['/anchor']]
    report=dict(schema=R.SCHEMA,complete=True,authorizes_training=False,changes_admission=False,
        job_id='synthetic',torch=torch.__version__,source_sha256='fixture',ranks=result)
    summary=R.summary(report)
    assert not summary['authorizes_training'] and not summary['changes_admission']
    assert all(len(r['cpu_replay_failed_cases'])==2 for r in summary['ranks'])


def test_wrong_case_is_rejected_instead_of_relabelled():
    rows=[bank(C.cases()),bank(C.cases())]
    with pytest.raises(ValueError,match='case identity'):
        R.analyze(C,rows,lambda rank,ref:{'case':[1,4291,0.]},lambda case:{})


def test_fresh_output_guard_precedes_torch_binding_or_campaign_access(tmp_path,monkeypatch):
    root=tmp_path/'repo/checkpoints/family/run';root.mkdir(parents=True)
    out=tmp_path/'repo/diagnostics/report.json';out.parent.mkdir();out.write_text('preserve')
    def forbidden(*args):raise AssertionError('Must not access source or compute for an existing output')
    monkeypatch.setattr(R,'bind',forbidden)
    with pytest.raises(FileExistsError):R.main(['--run',str(root),'--output',str(out)])
    assert out.read_text()=='preserve'


def test_recursive_failure_paths_are_not_hidden_by_parent_flags():
    assert R.failures({'a':[{'passed':True},{'passed':False}],'b':{'gradient':{'passed':False}}})==['/a/1','/b/gradient']
