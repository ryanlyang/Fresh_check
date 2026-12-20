"""Exercise the four direct routes without an RC host, Slurm processes or jet data."""
from importlib import import_module
import json
import shlex
import time
from types import SimpleNamespace

import pytest

from part_ev_tigris_direct import pipeline as direct

ARMS = ('measurement_axial', 'sparse_code', 'mixed_orthogonal', 'reciprocal_refinement')


@pytest.fixture(params=ARMS)
def cli(request):
    return import_module('scripts.submit_part_ev_' + request.param)


def arguments(cli, mode='plan'):
    pkg = cli.P.__package__
    path = cli.ROOT / 'checkpoints' / pkg / 'direct_fixture_20'
    return ['--mode', mode, '--output', str(path), '--platform', 'tigris', '--skip-benchmark']


def test_explicit_new_campaign_only(cli, capsys, monkeypatch):
    args = cli.parse(arguments(cli))
    monkeypatch.setattr(cli.platform, 'machine', lambda: 'fixture')
    monkeypatch.setattr(cli.S, 'command', lambda *a, **kw: 'example')
    monkeypatch.setattr(cli.S, 'dirty_relevant', lambda *a: [])
    cli.launch(args)
    preview, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert list(preview['phases_minutes']) == ['prepare', 'dispatch', 'train', 'complete', 'evaluate', 'report']
    assert preview['phases_minutes']['prepare'] == 60
    assert preview['phases_minutes']['train'] == 28800
    assert preview['direct_training']['benchmark_admitted'] is False
    assert not args.output.exists()
    with pytest.raises(SystemExit):
        cli.parse(arguments(cli, 'pipeline'))
    with pytest.raises(SystemExit):
        cli.parse(['--mode', 'dispatch', '--output', str(args.output), '--reviewed', '--skip-benchmark'])
    with pytest.raises(SystemExit):
        cli.parse(arguments(cli)[:-1] + ['--skip'])
    with pytest.raises(ValueError, match='480'):
        cli.proposal(cli.parse(arguments(cli) + ['--max-train-hours', '479']), inspect_environment=False)
    ordinary = cli.parse(arguments(cli)[:-1] + ['--max-train-hours', '480'])
    launch = cli.proposal(ordinary, inspect_environment=False)
    assert 'direct_training' not in launch
    assert direct.phases(launch) == ['prepare', 'benchmark', 'summary', 'dispatch']
    assert '--time=60' in cli.S.request(args.output, dict(launch, allocation_limit_hours=480), 'prepare')
    with pytest.raises(ValueError):
        cli.S.request(args.output, launch, 'train', plan={'direct_training': direct.policy()})


@pytest.fixture
def run(cli, tmp_path, monkeypatch):
    """Fabricate host, validated preparation inputs and live scheduler responses only."""
    S, P = cli.S, cli.P
    pkg = P.__package__
    output = tmp_path / 'checkpoints' / pkg / 'fixture'
    output.mkdir(parents=True)
    args = cli.parse(arguments(cli, 'pipeline') + ['--reviewed'])
    proposed = cli.proposal(args, inspect_environment=False)
    qos = dict(cluster='cluster', account=args.account, qos='normal', associations=[],
               qos_policy='normal|20-00:00:00|||100|')
    proposed.update(output=str(output), repo=str(tmp_path), qos='normal', qos_preflight=qos,
                    source_sha256='frozen', environment={'cudnn_version': 9911})
    sim = SimpleNamespace(S=S, P=P, output=output, calls=[], previews=[], state='COMPLETED',
                          limit='20-00:00:00', unknown=None, qos=qos, pkg=pkg, calibrations=[])

    def command(argv, **kwargs):
        if argv[0] == 'squeue' or argv[:3] == ['scontrol', 'show', 'reservation']:
            return ''
        if argv[:3] == ['scontrol', 'show', 'partition']:
            return 'State=UP MaxTime=' + sim.limit
        if argv[:2] == ['sbatch', '--test-only']:
            sim.previews.append(argv)
            return ''
        if argv[0] == 'sbatch':
            sim.calls.append(argv)
            return 'ambiguous' if argv[-1] == sim.unknown else str(1000 + len(sim.calls)) + ';cluster'
        assert argv[0] == 'sacct'
        job = next(v[7:] for v in argv if v.startswith('--jobs='))
        request = sim.calls[int(job) - 1001]
        flags = dict(v[2:].split('=', 1) for v in request if v.startswith('--') and '=' in v)
        state = sim.state if job == '1001' else 'RUNNING'
        if 'JobName' not in argv[-1]:
            return job + '|' + state
        tres = 'node=1,cpu=' + flags['cpus-per-task'] + ',mem=' + flags['mem']
        if 'gres' in flags:
            tres += ',gres/gpu:gh200=1'
        return '|'.join([job, flags['job-name'], 'owner', args.account, 'tigris', state, tres, '0:0',
                         shlex.join(request), flags['output'], flags['error'], 'normal'])

    monkeypatch.setattr(S, 'command', command)
    monkeypatch.setattr(S, 'resolve_qos', lambda *a: sim.qos)
    monkeypatch.setattr(S, 'scheduler_user', lambda: 'owner')
    monkeypatch.setattr(S.shutil, 'which', lambda n: n)
    proposed['allocation_limit_hours'] = S.allocation_limit(proposed)
    P.write(output / 'launch.json', P.hashed(proposed))
    monkeypatch.setattr(P, 'verify_snapshot', lambda path: 'frozen')
    load_launch = P.load_launch
    sim.launch = load_launch(output)
    assert sim.launch['policy']['production_walltime'] == 'direct_20_days_v1'
    assert sim.launch['policy']['allow_segmented'] is False
    monkeypatch.setattr(P, 'load_launch', lambda path, **kw: load_launch(path))
    monkeypatch.setattr(P, 'check_storage', lambda *a, **kw: {})
    prepared = dict(schema=cli.SCHEMA, source_sha256='frozen', launch_sha256=sim.launch['content_hash'],
                    environment=proposed['environment'], science=cli.SCIENCE, science_sha256=cli.science_hash(),
                    parameters=cli.COUNTS, tasks=[cli.TASK], resources=cli.PLATFORM, inventory={},
                    data_contents_sha256='data', input_quality_sha256='quality', data_config_sha256='yaml',
                    model_inventories={}, initial_parameter_sha256={}, recipes={}, amp_gradient_policy={},
                    amp_gradient_fixtures={}, authorizes_training=False)
    if pkg.endswith('reciprocal_refinement'):
        prepared['control_calibration'] = 'calibration'
        monkeypatch.setattr(import_module(pkg + '.packets'), 'load', lambda output, record: record)
        monkeypatch.setattr(import_module(pkg + '.controls'), 'reconstruct', sim.calibrations.append)
    sim.prepared = P.hashed(prepared)
    monkeypatch.setattr(P, 'load', lambda *a, **kw: sim.prepared)
    monkeypatch.setenv('SLURM_JOB_ID', '1002')
    return sim


def queue(run):
    S, path, launch = run.S, run.output, run.launch
    assert S.finish_pipeline(path, launch)['jobs'] == {'prepare': '1001', 'dispatch': '1002'}
    assert S.finish_pipeline(path, launch)['status'] == 'already_queued'
    assert '--time=60' in run.calls[0]
    assert '--dependency=afterok:1001' in run.calls[1]
    assert all('--gres=gpu:gh200:1' not in argv for argv in run.calls)


def test_pipeline_cli_preflights_only_two_initial_jobs(cli, run, monkeypatch):
    """Exercise the public submit path and its second preflight with a fake frozen root."""
    args = cli.parse(arguments(cli, 'pipeline') + ['--reviewed'])
    args.output = run.output
    checkout = run.output.parents[2]
    monkeypatch.setattr(cli, 'ROOT', checkout)
    monkeypatch.setattr(cli.S, 'dirty_relevant', lambda path: [])
    observed = []
    real_command = cli.S.command

    def command(argv, **kwargs):
        return 'fixture' if argv[0] == 'git' else real_command(argv, **kwargs)

    def freeze(repo, output, launch):
        assert output == run.output and repo == checkout
        assert launch['allocation_limit_hours'] == 480
        assert launch['direct_training'] == direct.policy()
        observed.append(launch)
        return run.launch

    monkeypatch.setattr(cli.S, 'command', command)
    monkeypatch.setattr(cli.S, 'freeze', freeze)
    monkeypatch.setattr(cli, 'proposal', lambda args: dict(run.launch))
    run.limit = '19-23:59:59'
    with pytest.raises(ValueError, match='480'):
        cli.launch(args)
    assert not run.calls and not observed
    run.limit = '20-00:00:00'
    cli.launch(args)
    assert len(observed) == 1
    assert [row[-1] for row in run.previews] == ['prepare', 'dispatch'] * 2
    assert [row[-1] for row in run.calls] == ['prepare', 'dispatch']
    assert '--dependency=afterok:1001' in run.calls[1]


def test_direct_dispatch_worker_and_recovery(run, monkeypatch):
    s, p, root = run.S, run.P, run.output
    queue(run)
    assert s.dispatch(root)['jobs'] == dict(train='1003', complete='1004', evaluate='1005', report='1006')
    assert [argv[-1] for argv in run.calls] == ['prepare', 'dispatch', 'train', 'complete', 'evaluate', 'report']
    assert len(run.previews) == 6
    assert all(any(v.endswith('_direct') for v in argv if v.startswith('--job-name=')) for argv in run.calls)
    assert {'--time=28800', '--gres=gpu:gh200:1', '--signal=B:TERM@900'} <= set(run.calls[2])
    assert '--dependency=afterany:1003' in run.calls[3]
    assert '--time=1440' in run.calls[4] and '--dependency=afterok:1004' in run.calls[4]
    assert '--dependency=afterok:1005' in run.calls[5]
    assert not any((root / name).exists() for name in ('benchmark.json', 'summary.json', 'production.json'))
    review = p.review(root)
    assert review['preparation_verified'] and not review['passed'] and not review['benchmark_admitted']
    if run.pkg.endswith('reciprocal_refinement'):
        assert run.calibrations == ['calibration', 'calibration']
    request = p.checked(root / 'direct_request.json')
    assert 'runtime' not in request and 'benchmark_sha256' not in request
    assert s.dispatch(root)['status'] == 'already_submitted'
    worker = import_module('scripts.run_' + run.pkg)
    engine = import_module(run.pkg + '.engine')
    r = import_module(run.pkg + '.runtime')
    runtime = dict(resources=run.launch['resources'], platform='tigris', global_batch=512, tf32=False,
                   cudnn_benchmark=False, fp16_reduced_precision_reduction=True, cudnn_version=9911,
                   cudnn_enabled=True, cudnn_deterministic=False,
                   gpu=dict(name='fixture GH200', driver='test', total_memory=80*2**30,
                            capability=[9, 0], cuda_rng_state_bytes=1024))
    calls = []
    monkeypatch.setattr(r, 'setup', lambda launch: ('device', runtime))
    monkeypatch.setattr(r, 'DEADLINE', None, raising=False)
    monkeypatch.setattr(r, 'ATTEMPT_LIMIT', None, raising=False)
    monkeypatch.setattr(engine, 'train', lambda path, spec, device: calls.append(spec))
    monkeypatch.setenv('SLURM_JOB_ID', '1003')
    monkeypatch.setenv('SLURM_JOB_END_TIME', str(int(time.time()) + 1728000))
    def invoke(phase):
        return worker.main(worker.parse(['--phase', phase, '--output', str(root)]))
    with pytest.raises(ValueError):
        invoke('benchmark')
    assert invoke('train') == 0
    plan = p.load_production(root)
    assert calls == [plan] and plan['original_train_job'] == '1003' and r.ATTEMPT_LIMIT == 1000000
    assert plan['runtime'] == runtime and plan['request_sha256'] == request['content_hash']
    assert s.dispatch(root, reviewed=True)['status'] == 'already_submitted' and len(run.calls) == 6
    assert p.load_production(root) == plan
    monkeypatch.setenv('SLURM_JOB_ID', '1004')
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        invoke('complete')  # No checkpoint, let the actual completion gate reject it.
    with pytest.raises(ValueError, match='Runtime differs'):
        direct.bind_runtime(s, root, request, dict(runtime, gpu=dict(runtime['gpu'], driver='changed')))
    pointer = p.run_directory(root) / 'restart_index.json'
    p.write(pointer, {'fixture': True})
    monkeypatch.setenv('SLURM_JOB_ID', '1003')
    with pytest.raises(ValueError, match='progress'):
        invoke('train')
    prefix = 'resume_001'
    p.write(root / (prefix + '_origin.json'), p.hashed(dict(production_sha256=plan['content_hash'],
            reviewed=True, first_phase='train', restart_index_sha256=p.sha(pointer))))
    job = s.submit_one(root, run.launch, 'train', prefix=prefix, plan=plan)
    monkeypatch.setenv('SLURM_JOB_ID', job)
    assert invoke('train') == 0 and calls == [plan, plan]
    assert '--time=28800' in run.calls[-1]
    with pytest.raises(ValueError, match='changed|differs'):
        p.write(root / 'direct_request.json', p.hashed({'arbitrary': 'replacement'}))
        p.load_production(root)


def test_no_production_on_failed_preparation_or_changed_limits(run):
    queue(run)
    run.state = 'FAILED'
    with pytest.raises(ValueError, match='preparation'):
        run.S.dispatch(run.output)
    run.state = 'COMPLETED'
    run.limit = '19-23:59:59'
    with pytest.raises(ValueError, match='480'):
        run.S.dispatch(run.output)
    run.limit = 'UNLIMITED'
    run.qos = dict(run.qos, qos_policy='normal|10-00:00:00|||100|')
    with pytest.raises(ValueError, match='480'):
        run.S.dispatch(run.output)
    assert len(run.calls) == 2
    with pytest.raises(ValueError):
        run.S.request(run.output, run.launch, 'summary')
    with pytest.raises(ValueError):
        run.S.request(run.output, run.launch, 'train_000')
    run.prepared['launch_sha256'] = 'different'
    with pytest.raises(ValueError, match='belong'):
        run.S.dispatch(run.output)


def test_review_status_and_pending_validation_stop(run, monkeypatch, capsys):
    queue(run)
    run.S.dispatch(run.output)
    worker = import_module('scripts.run_' + run.pkg)
    status = import_module(run.pkg + '.status')
    runtime = import_module(run.pkg + '.runtime')
    monkeypatch.setattr(status.subprocess, 'check_output', lambda *args, **kw: 'fixture')
    capsys.readouterr()
    for phase in ('status', 'review'):
        args = worker.parse(['--phase', phase, '--output', str(run.output)])
        assert worker.main(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert result['direct_training']['benchmark'] == 'skipped'
        if phase == 'status':
            assert result['current_admission']['benchmark_admitted'] is False
            assert result['recorded_summary'] is None
        else:
            assert result['preparation_verified'] and not result['passed']
    plan = run.P.checked(run.output / 'direct_request.json')
    state = dict(phase='validation_pending', step=20000, validated_checks=0)
    directory = run.P.run_directory(run.output)
    run.P.write(directory / 'restart_index.json', run.P.hashed({'latest': {'state': state}}))
    monkeypatch.setenv('SLURM_JOB_ID', '1003')
    monkeypatch.setattr(runtime, 'ATTEMPT_LIMIT', 1000000)
    monkeypatch.setattr(runtime, 'DEADLINE', 0)
    run.S.record_stop(run.output, plan, 'train')
    stop = run.P.checked(directory / 'stops/1003.json')
    assert stop['controlled'] and stop['reason'] == 'allocation_deadline'
    recovery = direct.recovery(plan, state)
    assert recovery['remaining_attempts'] == 980000 and recovery['remaining_checks'] == 50
    assert recovery['requested_minutes'] == 28800 and recovery['projected_replay_seconds'] is None


def test_unknown_train_ack_never_retries(run):
    queue(run)
    run.unknown = 'train'
    with pytest.raises(ValueError, match='Ambiguous'):
        run.S.dispatch(run.output)
    with pytest.raises(ValueError, match='Unknown'):
        run.S.dispatch(run.output, reviewed=True)
    assert len(run.calls) == 3


def test_reviewed_partial_tail_and_changed_dependency(run, monkeypatch):
    queue(run)
    s, p, root = run.S, run.P, run.output
    submit = s.submit_one

    def interrupted(*args, **kwargs):
        if args[2] == 'complete':
            raise OSError('stopped before next submission intent')
        return submit(*args, **kwargs)

    monkeypatch.setattr(s, 'submit_one', interrupted)
    with pytest.raises(OSError, match='stopped'):
        s.dispatch(root)
    monkeypatch.setattr(s, 'submit_one', submit)
    with pytest.raises(ValueError, match='Partial chain'):
        s.dispatch(root)
    assert s.dispatch(root, reviewed=True)['jobs']['train'] == '1003'
    assert [r[-1] for r in run.calls].count('train') == 1
    assert '--dependency=afterany:1003' in run.calls[3]
    rows = s.journal(root, 'production')
    evaluate = rows[2]
    evaluate['request'].remove('--dependency=afterok:1004')
    evaluate['intent_sha256'] = p.digest({k: evaluate[k] for k in ('phase', 'request', 'cluster', 'launch_sha256')})
    p.write(root / 'production_submissions.json', rows)
    with pytest.raises(ValueError, match='dependency changed'):
        s.dispatch(root, reviewed=True)
    assert len(run.calls) == 6


def test_no_implicit_fallback_or_mutable_exception(run, monkeypatch):
    p, root, launch = run.P, run.output, run.launch
    with pytest.raises(ValueError):
        direct.enabled(dict(launch, direct_training=dict(direct.policy(), train_minutes=28799)))
    normal = dict(launch)
    del normal['direct_training']
    monkeypatch.setattr(p, 'load_launch', lambda *a, **kw: normal)
    p.write(root / 'summary.json', p.hashed({'passed': True}))
    with pytest.raises(FileNotFoundError):
        p.production_spec(root)
