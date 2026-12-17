"""A direct request is frozen before preparation. Only training observes the GPU.

The normal dispatchers still require their own complete benchmark evidence.
Never infer an exception from a missing file, failed benchmark or live CLI flag.
"""
import os
from pathlib import Path
import re
import subprocess

TRAIN_HOURS = 20 * 24
EVALUATE_HOURS = 24
TRAIN_MINUTES = 60 * TRAIN_HOURS
NOTICE = ('Benchmark skipped by explicit request. GH200 qualification and runtime '
          'feasibility are unverified. Existing campaigns can independently launch training.')


def policy():
    return dict(route='relational_two_GH200_direct_20_days_v1', benchmark='skipped', benchmark_admitted=False,
                train_minutes=TRAIN_MINUTES, evaluate_minutes=60 * EVALUATE_HOURS,
                runtime_source='first_production_train', measured_runtime=False)


def enabled(record):
    if 'direct_training' not in record:
        return False
    value = record['direct_training']
    expected = policy()
    if value != expected or any(type(value[k]) is not type(v) for k, v in expected.items()):
        raise ValueError('Changed direct training policy')
    return True


def check_limits(launch):
    if not enabled(launch):
        return
    for field, required in (('allocation_limit_hours', TRAIN_HOURS),
                            ('max_train_hours', TRAIN_HOURS),
                            ('max_evaluate_hours', EVALUATE_HOURS)):
        limit = launch.get(field)
        if limit is not None and limit < required:
            raise ValueError(f'Direct request requires {required} hours but {field} is {limit}. '
                             'No shortened or split request will be submitted.')


def configure(args, launch):
    if args.skip_benchmark:
        launch.update(direct_training=policy(),auto_production=True)
        check_limits(launch)
    return launch


def phases(launch):
    if enabled(launch):
        return ['prepare', 'dispatch']
    return ['prepare', 'benchmark', 'summary', 'dispatch']


def preflight_plan(launch):
    from .config import TASK
    return dict(authorizes_training=True,tasks=[TASK],direct_training=policy(),
        launch_sha256=launch.get('content_hash'),recommendation=allocation())


def preview(launch, minutes):
    if not enabled(launch):
        return {}
    stages = {key: minutes[key] for key in phases(launch)}
    stages.update(train=TRAIN_MINUTES, complete=minutes['complete'],
                  evaluate=60 * EVALUATE_HOURS, report=minutes['report'])
    return dict(phases_minutes=stages, direct_training=policy(), automatic_production=True,note=NOTICE)


def suffix(launch):
    return '_direct' if enabled(launch) else ''


def allocation():
    # No invented throughput, validation duration, margin or replay measurements.
    return dict(segments=1, train_allocations_minutes=[TRAIN_MINUTES],
                continuation_attempt_boundaries=[0, 1_000_000], train_hours=TRAIN_HOURS,
                requested_train_seconds=TRAIN_MINUTES * 60, shutdown_margin_seconds=900,
                evaluate_hours=EVALUATE_HOURS, evaluate_minutes=60 * EVALUATE_HOURS,
                basis='fixed_request_without_benchmark')


def validate_phase(launch, phase, plan):
    if not enabled(launch):
        if plan is not None and enabled(plan):
            raise ValueError('Direct request cannot authorize a benchmark campaign')
        return
    check_limits(launch)
    if phase in phases(launch):
        return
    if phase=='benchmark' or phase=='summary':raise ValueError('Direct output never runs benchmark or summary')
    if phase not in ('train', 'complete', 'evaluate', 'report'):
        raise ValueError('Unexpected phase for the direct training route')
    if (not plan or not enabled(plan) or plan.get('launch_sha256') != launch.get('content_hash')
            or plan.get('recommendation') != allocation() or plan.get('authorizes_training') is not True):
        raise ValueError('Direct production requires the frozen 20-day request')


def training_request(scheduler, output, launch, prepared):
    """Bind the actual completed preparation and exact afterok dispatch to a request."""
    protocol = scheduler.P
    if (not enabled(launch) or prepared['launch_sha256'] != launch['content_hash']
            or prepared['authorizes_training'] is not False):
        raise ValueError('Preparation does not belong to the direct launch')
    check_limits(launch)
    rows = scheduler.journal(output, 'pipeline')
    if [row['phase'] for row in rows] != phases(launch):
        raise ValueError('Expected only preparation and dependent dispatch')
    prepare = rows[0]['job']
    for row in rows:
        dependency = None if row['phase'] == 'prepare' else 'afterok:' + prepare
        if (row['launch_sha256'] != launch['content_hash'] or row['cluster'] != 'tigris'
                or row['request'] != scheduler.request(output, launch, row['phase'], dependency=dependency)):
            raise ValueError('Direct initial request or dependency changed')
    if scheduler.job_states({prepare}) != {prepare: 'COMPLETED'}:
        raise ValueError('Direct training requires successful preparation')
    evidence = scheduler.allocation_identity({prepare: 'prepare'}, launch)
    fields = ('schema', 'science', 'science_sha256', 'launch_sha256', 'source_sha256',
              'tasks', 'parameters', 'environment', 'inventory', 'data_contents_sha256',
              'data_config_sha256', 'model_inventories', 'initial_parameter_sha256',
              'recipes', 'identity_policy','input_quality_sha256')
    request = protocol.hashed(dict(
        {key: prepared[key] for key in fields}, platform='tigris',resources=launch['resources'], direct_training=policy(),benchmark_admitted=False,
        authorizes_training=True, campaign_sha256=prepared['content_hash'],
        preparation=dict(job=prepare, allocation_sha256=protocol.digest(evidence)),
        dispatch_job=rows[1]['job'], recommendation=allocation(), note=NOTICE))
    verify_production_rows(scheduler, output, launch, request, scheduler.journal(output, 'production'))
    return request


def dispatch_file(output, launch):
    return Path(output) / ('direct_request.json' if enabled(launch) else 'production.json')


def verify_production_rows(scheduler, output, launch, plan, rows):
    if not enabled(launch):
        return
    order = ['train', 'complete', 'evaluate', 'report']
    if [r['phase'] for r in rows] != order[:len(rows)]:
        raise ValueError('Unexpected direct production order')
    previous = None
    for row in rows:
        phase = row['phase']
        dependency = None if previous is None else ('afterany:' if phase == 'complete' else 'afterok:') + previous
        expected = scheduler.request(output, launch, phase, dependency=dependency, plan=plan)
        if (row['cluster'] != 'tigris' or row['launch_sha256'] != launch['content_hash']
                or row['request'] != expected):
            raise ValueError('Direct production request or dependency changed')
        previous = row['job']


def write_request(protocol, output, launch, plan, rows):
    path = dispatch_file(output, launch)
    if not enabled(launch):
        protocol.write(path, plan)
        protocol.write(Path(output) / 'production/campaign.json', plan)
        return
    if not rows and any((Path(output) / name).exists() for name in
                        ('production.json', 'production/campaign.json', 'production_job_ids.tsv')):
        raise ValueError('Existing direct training artifacts without a submission journal')
    if path.exists():
        load_request(protocol, output, plan)
    else:
        protocol.write(path, plan)


def load_request(protocol, output, expected):
    saved = protocol.checked(Path(output) / 'direct_request.json')
    if not enabled(expected) or saved != expected:
        raise ValueError('Direct dispatch request differs from authenticated preparation')
    return saved


def worker_request(protocol, output):
    # A very fast job can start while sbatch acknowledgements are still being written.
    with protocol.file_lock(Path(output) / '.dispatch.lock'):
        return load_request(protocol, output, protocol.production_spec(output))


def verify_origin(protocol, journal, output, plan, phase):
    job = os.environ.get('SLURM_JOB_ID')
    matches = []
    for path in Path(output).glob('*_submissions.json'):
        prefix = path.name[:-len('_submissions.json')]
        for row in journal(output, prefix):
            if row['job'] == job and row['phase'] == phase:
                matches.append(prefix)
    if phase != 'train' or len(matches) != 1:
        raise ValueError('Expected one direct training allocation')
    pointer = protocol.run_directory(output) / 'restart_index.json'
    if matches[0] == 'production':
        if pointer.exists():
            raise ValueError('Existing progress requires reviewed recovery')
    else:
        if not re.fullmatch(r'resume_\d{3}', matches[0]):
            raise ValueError('Unreviewed training allocation')
        origin = protocol.checked(Path(output) / (matches[0] + '_origin.json'))
        if (origin.get('production_sha256') != plan['content_hash']
                or origin.get('reviewed') is not True or origin.get('first_phase') != 'train'
                or origin.get('restart_index_sha256') != protocol.sha(pointer)):
            raise ValueError('Unverified reviewed recovery origin')
    return 1_000_000


def authenticate_allocations(scheduler,jobs,launch,*,required_state='COMPLETED',plan=None):
    """Owned actual Slurm identity, exact command/dependencies and two-node resources."""
    import shlex
    records=[]
    for path in Path(launch['output']).glob('*_submissions.json'):
        records.extend(scheduler.journal(launch['output'],path.name[:-len('_submissions.json')]))
    by_job={r['job']:r for r in records}
    if len(by_job)!=len(records):raise ValueError('Duplicate direct job identity')
    text=scheduler.command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2',
        '--jobs='+','.join(sorted(jobs)),
        '--format=JobIDRaw%32,JobName%128,User%64,Account%128,Partition%64,State%64,AllocTRES%512,ExitCode%32,SubmitLine%8192,StdOut%2048,StdErr%2048'])
    result={};owner=scheduler.scheduler_user()
    for line in text.splitlines():
        fields=[v.strip() for v in line.split('|')]
        if len(fields)<11 or fields[0] not in jobs or fields[0] in result:raise ValueError('Unexpected direct accounting row')
        job,name,user,account,partition,state,tres,exitcode,submitline,stdout,stderr=fields[:11]
        phase=jobs[job];row=by_job.get(job)
        if (row is None or row['phase']!=phase or row['launch_sha256']!=launch['content_hash']
            or name!='evrelational_gh200_'+phase+'_direct' or user!=owner or account!=launch['account']
            or partition!='tigris' or state!=required_state or exitcode!='0:0'):
            raise ValueError('Direct allocation ownership/state changed')
        args=row['request'];flags=dict(a[2:].split('=',1) for a in args if a.startswith('--') and '=' in a)
        expected=scheduler.request(Path(launch['output']),launch,phase,dependency=flags.get('dependency'),plan=plan)
        actual=shlex.split(submitline)
        if args!=expected or not actual or Path(actual[0]).name!=Path(args[0]).name or actual[1:]!=args[1:]:
            raise ValueError('Direct actual allocation command/dependency changed')
        scheduler.verify_log_paths(launch['output'],name,job,args,stdout,stderr)
        resources=dict(x.split('=',1) for x in tres.split(',') if '=' in x)
        nodes=int(flags['nodes']);cpu=nodes*int(flags['cpus-per-task'])
        memory=re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KMGT]?)',resources.get('mem',''))
        if (int(resources.get('node','0'))!=nodes or int(resources.get('cpu','0'))!=cpu or memory is None):
            raise ValueError('Direct allocated node/CPU/memory changed')
        memory_bytes=float(memory.group(1))*1024**({'':0,'K':1,'M':2,'G':3,'T':4}[memory.group(2)])
        if memory_bytes!=nodes*int(flags['mem'][:-1])*2**30:raise ValueError('Direct allocated host memory changed')
        gpus={k:int(v) for k,v in resources.items() if k=='gres/gpu' or k.startswith('gres/gpu:')}
        if 'gres' in flags:
            if not gpus or any(k not in ('gres/gpu','gres/gpu:gh200') or v!=nodes for k,v in gpus.items()):
                raise ValueError('Direct allocated GH200 count changed')
        elif any(gpus.values()):raise ValueError('Direct CPU stage allocated a GPU')
        result[job]=dict(phase=phase,user=user,account=account,state=state,resources=resources,command=actual)
    if set(result)!=set(jobs):raise ValueError('Incomplete direct allocation accounting')
    return result


def authenticate_worker(scheduler,output,launch,request):
    job=os.environ.get('SLURM_JOB_ID','')
    return authenticate_allocations(scheduler,{job:'train'},launch,required_state='RUNNING',plan=request)


def _bound(scheduler, output, request, runtime):
    """Build the immutable checkpoint authority from the original training allocation."""
    protocol = scheduler.P
    gpu = runtime['gpu']
    if (runtime['resources'] != request['resources'] or runtime['platform'] != 'tigris'
            or runtime['world_size']!=2 or runtime['global_batch']!=512 or runtime['local_batch']!=256
            or runtime['tf32'] is not False or runtime['cudnn_benchmark'] is not False
            or runtime['nccl_environment']!={} or 'GH200' not in gpu['name']
            or gpu['capability']!=[9,0] or not gpu['driver'] or gpu['total_memory']<=0
            or type(gpu['cuda_rng_state_bytes']) is not int or gpu['cuda_rng_state_bytes']<=0):
        raise ValueError('Invalid direct two-GH200 runtime')
    rows = scheduler.journal(output, 'production')
    if not rows or rows[0]['phase'] != 'train' or rows[0]['launch_sha256'] != request['launch_sha256']:
        raise ValueError('Missing original direct training job')
    fields = {k: v for k, v in request.items() if k != 'content_hash'}
    return protocol.hashed(dict(fields, runtime=runtime, original_train_job=rows[0]['job'],
                                request_sha256=request['content_hash']))


def bind_runtime(scheduler, output, request, runtime):
    """Called after allocation authentication and setup, before any training exposure."""
    protocol = scheduler.P
    load_request(protocol, output, request)
    plan = _bound(scheduler, output, request, runtime)
    path = Path(output) / 'production.json'
    copy = Path(output) / 'production/campaign.json'
    with protocol.file_lock(Path(output) / '.runtime.lock', blocking=False):
        if path.exists() or copy.exists():
            if protocol.checked(path) != plan or protocol.checked(copy) != plan:
                raise ValueError('Runtime differs from the original direct training allocation')
        else:
            if (os.environ.get('SLURM_JOB_ID') != plan['original_train_job']
                    or (protocol.run_directory(output) / 'restart_index.json').exists()):
                raise ValueError('Only the original fresh allocation can establish the runtime')
            protocol.write(copy, plan)
            protocol.write(path, plan)
    return plan


def verify_bound(scheduler, output, expected, saved):
    request = load_request(scheduler.P, output, expected)
    if saved != _bound(scheduler, output, request, saved['runtime']):
        raise ValueError('Direct training runtime or campaign changed')


def review(protocol, output):
    result = dict(schema=protocol.SCHEMA, direct_training=policy(), passed=False,
                  benchmark_admitted=False, preparation_verified=False, note=NOTICE)
    try:
        request = protocol.production_spec(output)
        if (Path(output) / 'direct_request.json').exists():
            load_request(protocol, output, request)
        result.update(preparation_verified=True, preparation=request['preparation'],
                      dispatch_job=request['dispatch_job'], allocation=request['recommendation'])
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        result['failures'] = [str(exc)]
    return result


def recovery(plan, state):
    """A reviewed new allocation uses the same fixed time. No throughput was measured."""
    if not enabled(plan) or plan['recommendation'] != allocation():
        raise ValueError('Expected direct training recovery')
    return dict(remaining_attempts=1_000_000 - state['step'],
                remaining_checks=50 - state['validated_checks'], requested_minutes=TRAIN_MINUTES,
                projected_replay_seconds=None, measured_feasibility=False)
