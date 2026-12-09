"""Source/report closure and tamper tests; all controller records are synthetic."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from part_ev_covariance_continuation import protocol as P
from scripts import submit_part_ev_covariance_continuation as S
from tests.test_part_ev_covariance_continuation_launcher import campaign,submission


def authorities():return dict(authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,changes_comparison_rules=False)


def fake_report(output,plan):
    ranks=[]
    for rank in range(2):
        phases=[]
        for phase in ('low','traced'):
            trials=[]
            for name in P.POLICY['trials']:
                filename=f'{phase}_{name}_rank_{rank}.json'
                P.write_result(output,filename,dict(phase=phase,trial=name,rank=rank,**authorities()))
                trials.append(dict(file=filename,sha256=P.sha(output/filename),trial=name))
            phases.append(dict(phase=phase,trials=trials))
        filename=f'rank_{rank}.json'
        P.write_result(output,filename,dict(rank=rank,world_size=2,complete=True,phases=phases,retained=None,
            runtime={'gpu':{'name':'SYNTHETIC A100 TEST FIXTURE','capability':[8,0]}},**authorities()))
        ranks.append(dict(rank=rank,file=filename,sha256=P.sha(output/filename)))
    P.write_result(output,'report.json',dict(schema=P.SCHEMA,complete=True,campaign_sha256=plan['campaign_sha256'],
        ranks=ranks,policy=P.POLICY,**authorities()))


def rewrite(path,row):
    row={k:v for k,v in row.items() if k!='content_hash'};row['content_hash']=P.digest(row)
    path.write_text(json.dumps(row));return row


@pytest.mark.parametrize('fault',('leaf_hash','authority','rank_world','trial_coverage','gpu','donor_change'))
def test_review_authenticates_all_rank_trial_evidence_and_never_grants_authority(fault,submission,campaign):
    args,_=submission;S.launch(args);plan=P.load_plan(args.output);fake_report(args.output,plan)
    assert P.review(args.output)['complete']
    root=args.output;report=P.read(root/'report.json')
    if fault=='leaf_hash':(root/'low_uninterrupted_rank_0.json').write_text('{}')
    elif fault=='authority':report['authorizes_training']=True;rewrite(root/'report.json',report)
    elif fault=='donor_change':
        row=P.read(campaign/'benchmark.json');row['added']='changed';rewrite(campaign/'benchmark.json',row)
    else:
        row=P.read(root/'rank_0.json')
        if fault=='rank_world':row['world_size']=1
        elif fault=='trial_coverage':row['phases'][0]['trials'].pop()
        elif fault=='gpu':row['runtime']['gpu']['name']='GH200'
        rewrite(root/'rank_0.json',row);report['ranks'][0]['sha256']=P.sha(root/'rank_0.json');rewrite(root/'report.json',report)
    with pytest.raises((ValueError,KeyError)):P.review(root)


def test_frozen_diagnostic_protocol_does_not_need_live_checkout(submission,tmp_path):
    args,_=submission;S.launch(args)
    code="from pathlib import Path; import sys; from part_ev_covariance_continuation import protocol as P; P.load_plan(Path(sys.argv[1])); print('FROZEN_PROTOCOL_OK')"
    env=dict(os.environ,PYTHONPATH=str(args.output/'source'),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    result=subprocess.run([sys.executable,'-B','-c',code,str(args.output)],cwd=tmp_path,env=env,text=True,capture_output=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'FROZEN_PROTOCOL_OK' in result.stdout


def test_cli_review_uses_frozen_reader_even_if_live_policy_changes(submission,monkeypatch,capsys):
    args,_=submission;S.launch(args);plan=P.load_plan(args.output);fake_report(args.output,plan)
    monkeypatch.setitem(P.POLICY,'maximum_optimizer_attempts_per_rank',999)
    args.mode='review';S.launch(args)
    assert '"complete": true' in capsys.readouterr().out


def publish_fake_core(output,plan):
    from scripts.diagnose_part_ev_covariance_continuation import publish_core
    class Runtime:
        @staticmethod
        def all_call(fn,world):return fn()
        @staticmethod
        def root_call(fn,rank,world):return fn() if rank==0 else None
        @staticmethod
        def gather(row,world):
            if row['rank']==1:return []
            return [row,dict(rank=1,file='core_rank_1.json',sha256=P.sha(output/'core_rank_1.json'))]
    for rank in (1,0):
        old=P.checked(output/f'rank_{rank}.json')
        publish_core(output,plan,Runtime,rank,2,old['phases'],old['runtime'],42,60.)


@pytest.mark.parametrize('fault',('none','trial_hash','authority','rank_world','trial_identity','coverage'))
def test_durable_core_survives_optional_failure_without_claiming_full_completion(fault,submission):
    args,_=submission;S.launch(args);plan=P.load_plan(args.output);fake_report(args.output,plan)
    publish_fake_core(args.output,plan)
    P.write_result(args.output,'error_rank_0.json',dict(error='optional deadline',complete=False,**authorities()))
    report=P.review_core(args.output)
    assert report['core_complete'] and report['complete'] is False and report['authorizes_training'] is False
    if fault=='none':return
    root=args.output
    if fault=='trial_hash':(root/'low_uninterrupted_rank_0.json').write_text('{}')
    elif fault=='authority':
        report['authorizes_training']=True;rewrite(root/'core_report.json',report)
    else:
        row=P.read(root/'core_rank_0.json')
        if fault=='rank_world':row['world_size']=1
        elif fault=='coverage':row['phases'][0]['trials'].pop()
        else:row['phases'][0]['trials'][0]['trial']='wrong'
        rewrite(root/'core_rank_0.json',row);report['ranks'][0]['sha256']=P.sha(root/'core_rank_0.json');rewrite(root/'core_report.json',report)
    with pytest.raises(ValueError):P.review_core(root)


def test_review_reports_authenticated_core_and_optional_error_if_final_report_missing(submission,capsys):
    args,_=submission;S.launch(args);plan=P.load_plan(args.output);fake_report(args.output,plan)
    publish_fake_core(args.output,plan);(args.output/'report.json').unlink()
    P.write_result(args.output,'error_rank_0.json',dict(error='optional deadline',complete=False,**authorities()))
    args.mode='review';S.launch(args)
    text=capsys.readouterr().out
    assert '"core_complete": true' in text and 'optional deadline' in text and 'No complete report' in text


def test_own_diagnostic_plus_frozen_real_science_import_and_backward(tmp_path):
    from part_ev_readouts_sporc.protocol import SOURCE_PACKAGES,SOURCE_FILES,source_allowed
    donor=tmp_path/'donor/source';own=tmp_path/'diag/source';root=S.ROOT
    names=set(SOURCE_FILES)
    for package in SOURCE_PACKAGES:
        names.update(p.relative_to(root).as_posix() for p in (root/package).rglob('*') if p.is_file() and source_allowed(p.relative_to(root).as_posix()))
    for base,files in ((donor,names),(own,P.FILES)):
        for name in files:
            target=base/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/name,target)
    code=r'''
from pathlib import Path
import sys,torch
torch.set_num_threads(1)
from part_ev_covariance_continuation.engine import Experiment
from part_ev_readouts_sporc.context import Context
ctx=Context('covariance');R=ctx.runtime
b,m,o,s=R.fresh('candidate',torch.device('cpu'),1,trim=False)
x,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
from part_ev_covariance_continuation.trace import observe
with observe(b,True) as recorder:
    R.step(b,m,o,s,x,y,0,1)
    values=recorder.take(b)
assert values['projection_calls']==1
for name,module in list(sys.modules.items()):
    if getattr(module,'__file__',None):
        where=Path(module.__file__).resolve()
        if name.split('.')[0] in ctx.protocol.SOURCE_PACKAGES:assert where.is_relative_to(Path(sys.argv[1])),name
        if name.split('.')[0] in ('part_ev_covariance_continuation','part_ev_depth_identity'):assert where.is_relative_to(Path(sys.argv[2])),name
ctx.model.close(b)
print('TWO_SEPARATE_SNAPSHOTS_BACKWARD_OK')
'''
    env=dict(os.environ,PYTHONPATH=str(own)+os.pathsep+str(donor),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    result=subprocess.run([sys.executable,'-B','-c',code,str(donor),str(own)],cwd=tmp_path,env=env,text=True,capture_output=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'TWO_SEPARATE_SNAPSHOTS_BACKWARD_OK' in result.stdout
