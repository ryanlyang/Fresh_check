from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
from part_ev_frontier_sporc.context import Context
from part_ev_frontier_sporc.config import ALLOCATION,REGISTRY,SUBMISSION_ORDER

ROOT=Path(__file__).resolve().parents[1]


def script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


@pytest.mark.parametrize('method',REGISTRY)
@pytest.mark.parametrize('estimate',(12,192,600))
def test_192_hour_train_not_a_falsified_total_estimate(method,estimate):
    ctx=Context(method);P=ctx.protocol;S=ctx.submission
    plan=dict(authorizes_training=True,tasks=[ctx.config.TASK],allocation=deepcopy(ALLOCATION),
        recommendation=dict(train_hours=192,estimated_total_train_hours=estimate,evaluate_hours=4))
    launch={'account':'reu-aisocial'}
    argv=S.request(Path('/owned'),launch,'train',plan=plan)
    assert '--time=11520' in argv and '--gres=gpu:a100:2' in argv and '--signal=B:TERM@3600' in argv
    assert '--partition=tier3' in argv and '--mem=128G' in argv and '--no-requeue' in argv
    assert '--cpus-per-task='+str(16 if method=='grammar' else 8) in argv
    evaluate=S.request(Path('/owned'),launch,'evaluate',plan=plan,dependency='afterok:123')
    assert '--time=240' in evaluate and '--gres=gpu:a100:1' in evaluate
    assert '--dependency=afterok:123' in evaluate and '--kill-on-invalid-dep=yes' in evaluate
    assert plan['recommendation']['estimated_total_train_hours']==estimate
    bad=deepcopy(plan);bad['allocation']['train_hours']=estimate+1
    with pytest.raises(ValueError):S.request(Path('/owned'),launch,'train',plan=bad)


def test_partition_checks_allocation_not_total_and_rejects_short_live_limit(monkeypatch):
    ctx=Context('frames');S=ctx.submission
    plan=dict(authorizes_training=True,tasks=[ctx.config.TASK],allocation=ALLOCATION,recommendation=dict(train_hours=192,estimated_total_train_hours=700))
    request=S.request(Path('/owned'),{'account':'a'},'train',plan=plan)
    monkeypatch.setattr(S,'command',lambda *a,**k:'PartitionName=tier3 State=UP MaxTime=8-00:00:00')
    # Factory closures reference their own functions; patch globals through the closure namespace.
    command_cell=next(c for c in S.check_partition.__closure__ if callable(c.cell_contents) and c.cell_contents.__name__=='command')
    old=command_cell.cell_contents
    command_cell.cell_contents=S.command
    try:
        S.check_partition({},[request])
        command_cell.cell_contents=lambda *a,**k:'State=UP MaxTime=7-23:59:59'
        with pytest.raises(ValueError):S.check_partition({},[request])
    finally:command_cell.cell_contents=old


@pytest.mark.parametrize('method',REGISTRY)
def test_preview_proposal_is_read_only_and_no_controls(method,tmp_path,monkeypatch):
    cli=script('submit_part_ev_frontier_sporc');monkeypatch.setattr(cli,'ROOT',tmp_path)
    output=tmp_path/'checkpoints/part_ev_frontier_sporc'/method
    args=cli.parse(['--mode','plan','--model',method,'--output',str(output)])
    ctx=Context(method);proposal=cli.proposal(args,ctx,inspect_environment=False)
    assert not output.exists() and proposal['environment'] is None
    assert proposal['tasks']==[ctx.config.TASK] and proposal['allocation']==ALLOCATION
    assert proposal['platform']=='sporc' and proposal['resources']['gpus']==2
    assert SUBMISSION_ORDER==('grammar','template','manybody','frames')


@pytest.mark.parametrize('mode',('pipeline','dispatch','resume','reconcile'))
def test_explicit_authority_and_no_fake_walltime_options(mode):
    cli=script('submit_part_ev_frontier_sporc')
    with pytest.raises(SystemExit):cli.parse(['--mode',mode,'--model','frames','--output','x'])
    with pytest.raises(SystemExit):cli.parse(['--mode','plan','--model','frames','--output','x','--max-train-hours','192'])


def test_source_isolation_and_complete_workers():
    from part_ev_frontier_sporc.protocol import SOURCE_FILES,source_allowed
    for name in SOURCE_FILES:assert source_allowed(name) and (ROOT/name).is_file()
    assert source_allowed('part_ev_shower_grammar/csrc/shower_tree_v1.cpp')
    assert source_allowed('part_ev_ideas_sporc/runtime.py')
    assert not source_allowed('part_ev_origin_tracking/model.py')
    assert not source_allowed('checkpoints/old/campaign.json')
    for name in ('run_part_ev_frontier_sporc.sh','submit_part_ev_frontier_sporc.sh'):
        data=(ROOT/'sbatch'/name).read_bytes();assert b'\r' not in data and not data.startswith(b'\xef\xbb\xbf')
    shell=(ROOT/'sbatch/run_part_ev_frontier_sporc.sh').read_text()
    assert '--nproc_per_node=2' in shell and '--max_restarts=0' in shell
    assert 'EVFRONT_STOP_FILE' in shell and 'trap evfront_stop' in shell and 'CUDA_VISIBLE_DEVICES' in shell


def test_worker_cpu_environment_no_gpu_setup_for_review(monkeypatch,tmp_path):
    from part_ev_frontier_sporc import artifacts
    worker=script('run_part_ev_frontier_sporc');ctx=Context('frames')
    monkeypatch.setattr(artifacts,'checked',lambda path:{'method':'frames'})
    monkeypatch.setattr(ctx.protocol,'load_launch',lambda *a,**k:{})
    monkeypatch.setattr(ctx.protocol,'review',lambda *a:dict(passed=False,complete=False,authorizes_training=False))
    monkeypatch.setattr(worker,'Context',lambda method:ctx)
    assert worker.main(worker.parse(['--phase','review','--output',str(tmp_path)]))==1


def test_dispatch_requires_substantive_admission_not_summary_completion(monkeypatch,tmp_path):
    ctx=Context('frames');P=ctx.protocol
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:dict(auto_production=True))
    monkeypatch.setattr(P,'production_spec',lambda *a:(_ for _ in ()).throw(ValueError('Benchmark not admitted')))
    with pytest.raises(ValueError,match='not admitted'):ctx.submission.dispatch(tmp_path)
    assert not list(tmp_path.glob('*submissions.json'))
