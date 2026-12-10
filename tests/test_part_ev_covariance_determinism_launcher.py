"""Fake Slurm, real frozen reader, raw-trial authentication and controller tests."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
from part_ev_covariance_determinism import protocol as P
from scripts import submit_part_ev_covariance_determinism as S
from scripts import diagnose_part_ev_covariance_determinism as D
from tests.test_part_ev_covariance_continuation_launcher import campaign, fingerprints
from tests.test_part_fullscale_launcher import BASH, shell_path


@pytest.fixture
def submission(tmp_path, campaign, monkeypatch):
    repo = tmp_path/'repo'
    for name in P.FILES:
        target = repo/name;target.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(S.ROOT/name, target)
    subprocess.run(['git', 'init', str(repo)], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), 'config', 'core.autocrlf', 'false'], check=True)
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                    'commit', '-m', 'fixture'], check=True, capture_output=True)
    monkeypatch.setattr(S, 'ROOT', repo)
    monkeypatch.setattr(S.platform, 'system', lambda:'Linux');monkeypatch.setattr(S.platform, 'machine', lambda:'x86_64')
    monkeypatch.setattr(S.shutil, 'which', lambda name:'/tools/'+name)
    monkeypatch.setattr(S.shutil, 'disk_usage', lambda path:SimpleNamespace(free=3*2**30))
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a:None))
    real = S.command;calls = []
    def command(argv, **kw):
        if argv[0] == 'scontrol':return 'PartitionName=tier3 State=UP MaxTime=20-00:00:00'
        if argv[0] == 'sbatch':calls.append((argv, kw));return 'test' if '--test-only' in argv else '12345;sporc'
        return real(argv, **kw)
    monkeypatch.setattr(S, 'command', command)
    args = S.parse(['--mode', 'submit', '--campaign', str(campaign), '--output',
                    str(repo/'checkpoints/part_ev_covariance_determinism/ab'), '--reviewed'])
    return args, calls


def fake_worker(output, name, *, fail=False, fingerprint='a'*64, input_hash='a'*64):
    (output/name).mkdir(exist_ok=True)
    mode, repeat = P.identity(name)
    ranks = []
    for rank in (0, 1):
        trials = []
        for trial in P.POLICY['trials']:
            comparison = dict(traced=[], full_inspection_completed=True, existing_local_continuation_rules_passed=not fail,
                input_hashes_all_equal=True, full_state=dict(groups={}, first_existing_rule_failure='fixture' if fail else None))
            row = dict(rank=rank, world_size=2, phase='low', trial=trial, comparison=comparison,
                restoration={'exact_restore':True} if trial in ('same_model_memory', 'rebuilt_memory', 'rebuilt_disk') else {},
                fresh_prefix_comparison=dict(existing_rules_passed=not fail) if trial == 'fresh_uninterrupted' else None, **P.AUTHORITY)
            path = f'{name}/low_{trial}_rank_{rank}.json';P.write_result(output, path, row)
            trials.append(dict(trial=trial, **P.reference(output, path)))
        runtime = dict(gpu=dict(name='SYNTHETIC A100 FIXTURE', capability=[8, 0]), settings=P.MODES[mode],
            deterministic_warn_only=False, cudnn_benchmark=False, tf32=False, cudnn_tf32=False, hash_seed='101')
        row = dict(name=name, rank=rank, world_size=2, complete=True, traced=False, attempts=21,
            settings=P.MODES[mode], runtime=runtime, fingerprints=dict(actual=fingerprint, reference=fingerprint), trials=trials, **P.AUTHORITY)
        row['input_sequence']=[dict(attempt=i, input_sha256=input_hash) for i in [1,2,3,4,5,6,4,5,6,4,5,6,4,5,6,1,2,3,4,5,6]]
        path = f'{name}/rank_{rank}.json';P.write_result(output, path, row)
        ranks.append(dict(rank=rank, **P.reference(output, path)))
    row = dict(schema=P.SCHEMA, name=name, mode=mode, repeat=repeat, complete=True, ranks=ranks, **P.AUTHORITY)
    P.write_result(output, f'{name}/worker.json', row)


def fake_result(output, name, **kwargs):
    fake_worker(output, name, **kwargs)
    row = dict(name=name, status='collected', returncode=0, worker=P.reference(output, f'{name}/worker.json'),
               inspection=P.inspect_worker(output, name), **P.AUTHORITY)
    P.write_result(output, f'{name}/result.json', row)
    return dict(name=name, **P.reference(output, f'{name}/result.json'))


def test_readonly_plan_and_four_hour_request_no_production(tmp_path, campaign, capsys):
    args = SimpleNamespace(mode='plan', campaign=campaign, output=tmp_path/'new')
    before = fingerprints(tmp_path);S.launch(args)
    assert before == fingerprints(tmp_path) and 'Evidence only' in capsys.readouterr().out
    cmd = S.request(tmp_path, 'reu-aisocial')
    for flag in ('--time=04:00:00', '--mem=128G', '--gres=gpu:a100:2', '--partition=tier3', '--no-requeue'):assert flag in cmd
    assert not any(x.startswith(('--array', '--dependency')) for x in cmd)
    assert P.POLICY['maximum_attempts_per_rank'] == 6*21


def test_frozen_submit_review_and_duplicate_safety(submission, campaign, capsys):
    args, calls = submission;before = fingerprints(campaign);S.launch(args)
    assert before == fingerprints(campaign) and len(calls) == 2
    assert P.load_plan(args.output)['artifacts'] == P.donor(campaign)[2]
    assert (args.output/'submitted_job_ids.tsv').read_text() == 'diagnostic\t12345\n'
    with pytest.raises(FileExistsError):S.launch(args)
    # Frozen protocol and driver can be imported without PyTorch.
    code = 'import sys; from part_ev_covariance_determinism.protocol import load_plan; from pathlib import Path; load_plan(Path(sys.argv[1])); assert "torch" not in sys.modules'
    result = subprocess.run([sys.executable, '-B', '-c', code, str(args.output)], cwd=args.output,
        env=dict(os.environ, PYTHONPATH=str(args.output/'source'), PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args.mode = 'review';S.launch(args);assert 'No completed diagnostic' in capsys.readouterr().out


@pytest.mark.parametrize('reason', ('reviewed', 'space', 'ambiguous', 'partition'))
def test_submission_failures_never_blindly_submit(submission, monkeypatch, reason):
    args, calls = submission;real = S.command
    if reason == 'reviewed':args.reviewed = False
    elif reason == 'space':monkeypatch.setattr(S.shutil, 'disk_usage', lambda p:SimpleNamespace(free=1))
    elif reason == 'partition':monkeypatch.setattr(S, 'command', lambda argv, **kw:
        'PartitionName=tier3 State=UP MaxTime=01:00:00' if argv[0] == 'scontrol' else real(argv, **kw))
    else:monkeypatch.setattr(S, 'command', lambda argv, **kw:'123\n124' if argv[0] == 'sbatch' and '--test-only' not in argv else real(argv, **kw))
    with pytest.raises((ValueError, OSError)):S.launch(args)
    if reason == 'ambiguous':
        assert (args.output/'submission_intent.json').exists()
        with pytest.raises(FileExistsError):S.launch(args)
    else:assert not args.output.exists()


@pytest.mark.parametrize('fail,different,strict', ((False,False,False),(True,False,True),(False,True,True)))
def test_controller_abba_order_conditional_isolated_runs_and_raw_review(submission, monkeypatch, fail, different, strict):
    args, _ = submission;S.launch(args);plan=P.load_plan(args.output);order=[]
    def run(output, saved, name, deadline):
        assert saved == plan;order.append(name)
        return fake_result(output, name, fail=fail and name.startswith('cudnn'),
            fingerprint='b'*64 if different and name == 'cudnn_1' else 'a'*64)
    monkeypatch.setattr(D, 'run_process', run)
    # The controller's standard-library-only contract is tested in a separate interpreter above.
    monkeypatch.delitem(sys.modules, 'torch')
    monkeypatch.setenv('SLURM_JOB_END_TIME', str(D.time.time()+14400))
    monkeypatch.setattr(D, '__file__', str(args.output/'source/scripts/diagnose_part_ev_covariance_determinism.py'))
    D.driver(args.output)
    assert order == P.ORDER+(P.POLICY['conditional_order'] if strict else [])
    report=P.review(args.output);assert report['strict_required'] is strict
    assert all(report[k] is False for k in P.AUTHORITY)
    # Even complete, internally rehashed changes to saved summaries do not bypass raw-trial inspection.
    row=deepcopy(report);row['comparisons']['cudnn']['original_rules_passed']=not row['comparisons']['cudnn']['original_rules_passed']
    row.pop('content_hash');row['content_hash']=P.digest(row)
    (args.output/'report.json').write_text(json.dumps(row))
    with pytest.raises(ValueError, match='raw evidence'):P.review(args.output)


def test_tampered_trial_and_effective_settings_rejected(tmp_path):
    fake_worker(tmp_path, 'cudnn_0')
    assert P.inspect_worker(tmp_path, 'cudnn_0')['original_rules_passed']
    (tmp_path/'cudnn_0/low_rebuilt_disk_rank_0.json').write_text('{}')
    with pytest.raises(ValueError, match='hash'):P.inspect_worker(tmp_path, 'cudnn_0')


def test_different_inputs_cannot_be_interpreted_as_a_backend_effect(tmp_path):
    fake_worker(tmp_path, 'baseline_0')
    fake_worker(tmp_path, 'cudnn_0', input_hash='b'*64)
    with pytest.raises(ValueError, match='input sequence differs across settings'):
        P.check_process_inputs(tmp_path, ['baseline_0', 'cudnn_0'])


def test_effective_runtime_flags_are_checked_independently_of_declared_settings(tmp_path):
    fake_worker(tmp_path, 'cudnn_0')
    path=tmp_path/'cudnn_0/rank_0.json';row=P.checked(path);row.pop('content_hash')
    row['runtime']['deterministic_warn_only']=True;row['content_hash']=P.digest(row);path.write_text(json.dumps(row))
    worker=tmp_path/'cudnn_0/worker.json';entry=P.checked(worker);entry.pop('content_hash')
    entry['ranks'][0]['sha256']=P.sha(path);entry['content_hash']=P.digest(entry);worker.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match='settings changed'):P.inspect_worker(tmp_path, 'cudnn_0')


def test_output_path_and_storage_bounds(tmp_path, monkeypatch):
    for name in ('../escape.json', 'other/result.json', '/escape.json'):
        with pytest.raises(ValueError):P.write_result(tmp_path, name, {})
    monkeypatch.setitem(P.POLICY, 'json_file_budget_bytes', 12)
    with pytest.raises(OSError, match='JSON budget'):P.write_result(tmp_path, 'large.json', dict(data='x'*20))
    assert not list(tmp_path.iterdir())


def test_worker_processes_get_fresh_launches_and_mode_specific_environment(tmp_path, monkeypatch):
    calls=[]
    class Process:
        def __init__(self, argv, **kw):
            calls.append((argv, kw));self.returncode=0
            fake_worker(tmp_path, argv[-1])
        def poll(self):return 0
    monkeypatch.setattr(D.subprocess, 'Popen', Process)
    monkeypatch.setenv('EVREADOUTS_STOP_FILE', str(tmp_path/'stop'))
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', 'inherited-wrong')
    for name in ('baseline_0', 'cudnn_0', 'strict_0'):
        result=D.run_process(tmp_path, {'python':'frozen-python'}, name, D.time.time()+60)
        assert P.evidence(tmp_path, result)['status'] == 'collected'
    assert len(calls) == 3
    for (argv, kw), name in zip(calls, ('baseline_0', 'cudnn_0', 'strict_0')):
        assert argv[:4] == ['frozen-python', '-B', '-m', 'torch.distributed.run']
        assert '--nproc-per-node=2' in argv and '--max-restarts=0' in argv
        assert argv[-1] == name and kw['start_new_session'] is True
        assert kw['env'].get('CUBLAS_WORKSPACE_CONFIG') == (':4096:8' if name.startswith('strict') else None)


@pytest.mark.parametrize('specific', (False, True))
def test_strict_errors_never_turn_generic_failures_into_success(tmp_path, monkeypatch, specific):
    class Process:
        def __init__(self, argv, **kw):
            self.returncode=1
            row=dict(name='strict_0', mode='strict', rank=0, complete=False, settings=P.MODES['strict'],
                error='RuntimeError: op does not have a deterministic implementation' if specific else 'RuntimeError: out of memory',
                unsupported_deterministic_operation=specific, **P.AUTHORITY)
            P.write_result(tmp_path, 'strict_0/error_rank_0.json', row)
        def poll(self):return 1
    monkeypatch.setattr(D.subprocess, 'Popen', Process)
    monkeypatch.setenv('EVREADOUTS_STOP_FILE', str(tmp_path/'stop'))
    if specific:
        ref=D.run_process(tmp_path, {'python':'frozen-python'}, 'strict_0', D.time.time()+60)
        result=P.evidence(tmp_path, ref)
        assert result['status'] == 'unsupported_operation' and result['comparisons_complete'] is False
        assert result['missing_rank_errors'] == [1] and result['authorizes_training'] is False
    else:
        with pytest.raises(RuntimeError, match='worker failed'):
            D.run_process(tmp_path, {'python':'frozen-python'}, 'strict_0', D.time.time()+60)
        assert not (tmp_path/'strict_0/result.json').exists()


def test_prestart_deadline_cannot_launch_gpu_work(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):raise AssertionError('No worker should launch')
    monkeypatch.setattr(D.subprocess, 'Popen', forbidden)
    monkeypatch.setenv('EVREADOUTS_STOP_FILE', str(tmp_path/'stop'))
    with pytest.raises(TimeoutError):D.run_process(tmp_path, {'python':'frozen-python'}, 'baseline_0', 0)
    assert not list(tmp_path.iterdir())


def test_mandatory_core_survives_failed_strict_work_and_authenticates_summaries(submission, monkeypatch):
    args, _=submission;S.launch(args)
    def run(output, plan, name, deadline):
        if name.startswith('strict'):raise RuntimeError('non-determinism unrelated worker failure')
        return fake_result(output, name, fail=name.startswith('cudnn'))
    monkeypatch.setattr(D, 'run_process', run)
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    monkeypatch.setenv('SLURM_JOB_END_TIME', str(D.time.time()+14400))
    monkeypatch.setattr(D, '__file__', str(args.output/'source/scripts/diagnose_part_ev_covariance_determinism.py'))
    with pytest.raises(RuntimeError):D.driver(args.output)
    core=P.review_core(args.output)
    assert core['core_complete'] and core['complete'] is False and core['strict_required'] is True
    assert not (args.output/'report.json').exists() and (args.output/'driver_error.json').exists()
    core.pop('content_hash');core['comparisons']['cudnn']['original_rules_passed']=True
    core['content_hash']=P.digest(core);(args.output/'core_report.json').write_text(json.dumps(core))
    with pytest.raises(ValueError, match='raw evidence'):P.review_core(args.output)


def test_review_delegates_to_old_frozen_policy(submission, monkeypatch, capsys):
    args, _=submission;S.launch(args)
    monkeypatch.setitem(P.POLICY, 'maximum_attempts_per_rank', 999)
    args.mode='review';S.launch(args)
    assert 'No completed diagnostic' in capsys.readouterr().out


def test_frozen_observer_with_dependency_complete_frozen_science(tmp_path):
    from part_ev_readouts_sporc.protocol import SOURCE_PACKAGES, SOURCE_FILES, source_allowed
    donor=tmp_path/'science';observer=tmp_path/'observer'
    names=set(SOURCE_FILES)
    for package in SOURCE_PACKAGES:
        names.update(p.relative_to(S.ROOT).as_posix() for p in (S.ROOT/package).rglob('*')
                     if p.is_file() and source_allowed(p.relative_to(S.ROOT).as_posix()))
    for folder, files in ((donor, names), (observer, P.FILES)):
        for name in files:
            target=folder/name;target.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(S.ROOT/name, target)
    code='''
import sys,torch
from pathlib import Path
torch.set_num_threads(1)
from part_ev_covariance_determinism.engine import Experiment,apply_settings
apply_settings('baseline')
from part_ev_readouts_sporc.context import Context
ctx=Context('covariance');R=ctx.runtime
b,m,o,s=R.fresh('candidate',torch.device('cpu'),1,trim=False)
x,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
row=R.step(b,m,o,s,x,y,0,1)
assert not row['skipped']
for name,module in list(sys.modules.items()):
    if getattr(module,'__file__',None):
        path=Path(module.__file__).resolve()
        if name.split('.')[0] in ctx.protocol.SOURCE_PACKAGES:assert path.is_relative_to(Path(sys.argv[1])),name
        if name.split('.')[0] in ('part_ev_covariance_determinism','part_ev_covariance_continuation','part_ev_depth_identity'):
            assert path.is_relative_to(Path(sys.argv[2])),name
ctx.model.close(b)
'''
    env=dict(os.environ, PYTHONPATH=os.pathsep.join((str(observer), str(donor))),
             PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env.pop('CUBLAS_WORKSPACE_CONFIG', None)
    result=subprocess.run([sys.executable, '-B', '-c', code, str(donor), str(observer)], cwd=tmp_path,
                           env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout+result.stderr


@pytest.mark.skipif(not BASH, reason='Bash unavailable')
def test_shells_syntax_and_no_implicit_production_or_tracing():
    for name in ('sbatch/run_part_ev_covariance_determinism.sh', 'sbatch/submit_part_ev_covariance_determinism.sh'):
        result=subprocess.run([BASH, '-n', shell_path(S.ROOT/name)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    text=(S.ROOT/'sbatch/run_part_ev_covariance_determinism.sh').read_text()
    assert 'submit_part_ev_readouts_sporc' not in text and 'torch.distributed.run' not in text
    assert 'EVREADOUTS_STOP_FILE=' in text
