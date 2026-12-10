#!/usr/bin/env python3
"""Queue one isolated covariance determinism diagnostic, never production."""
import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part_ev_covariance_determinism import protocol as P

ROOT = Path(__file__).resolve().parents[1]


def command(argv, **kwargs):
    return subprocess.check_output([str(x) for x in argv], text=True, **kwargs).strip()


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('plan', 'submit', 'review'), required=True)
    parser.add_argument('--campaign', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--account', default='reu-aisocial')
    parser.add_argument('--reviewed', action='store_true')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.account):
        parser.error('Invalid account')
    args.output = P.canonical(args.output)
    if args.output.parent != ROOT/'checkpoints/part_ev_covariance_determinism':
        parser.error('Use a fresh direct child of checkpoints/part_ev_covariance_determinism')
    if args.mode != 'review':
        if args.campaign is None:
            parser.error('--campaign is required')
        args.campaign = P.canonical(args.campaign)
        if args.output == args.campaign or args.output.is_relative_to(args.campaign) or args.campaign.is_relative_to(args.output):
            parser.error('Donor and diagnostic must be disjoint')
    return args


def request(output, account):
    return ['sbatch', '--parsable', '--job-name=evcov_determinism', '--partition=tier3', '--account='+account,
        '--nodes=1', '--ntasks=1', '--cpus-per-task=8', '--mem=128G', '--gres=gpu:a100:2',
        '--time=04:00:00', '--signal=B:USR1@300', '--no-requeue', '--export=ALL',
        '--output='+str(output/'logs/%x_%j.out'), '--error='+str(output/'logs/%x_%j.err'),
        str(output/'source/sbatch/run_part_ev_covariance_determinism.sh'), str(output)]


def check_partition():
    fields = dict(x.split('=', 1) for x in command(['scontrol', 'show', 'partition', 'tier3', '-o']).split() if '=' in x)
    if fields.get('PartitionName') != 'tier3' or fields.get('State') != 'UP':
        raise ValueError('tier3 is not UP')
    limit = fields.get('MaxTime', '')
    if limit in ('UNLIMITED', 'INFINITE'):
        return
    match = re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)', limit)
    if not match:
        raise ValueError('Unparseable partition limit')
    d, h, m, s = (int(x or 0) for x in match.groups())
    if d*86400+h*3600+m*60+s < P.POLICY['walltime_seconds']:
        raise ValueError('tier3 does not permit the four-hour diagnostic; no automatic fallback')


def launch(args):
    if args.mode == 'review':
        saved = P.checked(args.output/'plan.json')
        if (saved.get('output') != str(args.output)
                or not saved.get('schema', '').startswith('covariance_sporc_determinism_diagnostic_')):
            raise ValueError('Review location/schema changed')
        P.verify_inventory(args.output/'source', saved['diagnostic_source'])
        print(command([sys.executable, '-B', args.output/'source/scripts/diagnose_part_ev_covariance_determinism.py',
                       '--review-only', '--output', args.output]))
        return
    if args.output.exists():
        raise FileExistsError('Output exists; inspect its intent/ledger, never blindly retry')
    spec, settings, artifacts = P.donor(args.campaign)
    print('One tier3 diagnostic: two same-node A100s, 8 CPUs, 128 GiB RAM, 04:00:00 allocation cap.')
    print('Non-traced baseline/cudnn A-B-B-A in fresh processes; conditional strict repeats. At most 126 attempts per rank.')
    print('Original numerical bounds/exact restoration unchanged. Evidence only: no benchmark retry or production authority.')
    if args.mode == 'plan':
        print('Read-only. Submission rechecks immutable donor/source, live Slurm limits and 2 GiB free space.')
        return
    if not args.reviewed:
        raise ValueError('Submission requires --reviewed')
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('Submit on SPORC x86_64, not Tigris')
    if not os.access(settings['python'], os.X_OK):
        raise ValueError('Frozen donor Python unavailable')
    for name in ('git', 'sbatch', 'scontrol'):
        if not shutil.which(name):
            raise ValueError('Missing '+name)
    if command(['git', '-C', ROOT, 'status', '--porcelain', '--', *P.FILES]):
        raise ValueError('Commit/push/pull diagnostic files before submission')
    commit = command(['git', '-C', ROOT, 'rev-parse', 'HEAD'])
    frozen = {name:subprocess.check_output(['git', '-C', str(ROOT), 'show', commit+':'+name]) for name in P.FILES}
    if any((ROOT/name).read_bytes() != data for name, data in frozen.items()):
        raise ValueError('Diagnostic working files differ from frozen commit')
    env = {k:v for k,v in os.environ.items() if not k.startswith(('SBATCH_', 'SLURM_', 'NCCL_', 'TORCH_NCCL_'))}
    for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
                'PYTHONPATH', 'PYTHONHOME', 'CUDA_VISIBLE_DEVICES'):
        env.pop(key, None)
    check_partition()
    probe = request(args.output, args.account)
    probe[-2] = str(ROOT/'sbatch/run_part_ev_covariance_determinism.sh')
    command([probe[0], '--test-only', *probe[1:]], env=env, stderr=subprocess.STDOUT)
    registry = args.output.parent
    registry.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (registry/'.submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.output.exists():
            raise FileExistsError('Output exists; no duplicate submission')
        if shutil.disk_usage(registry).free < 2*P.POLICY['output_budget_bytes']:
            raise OSError('Keep 2 GiB free for diagnostic output and safety; nothing deleted')
        args.output.mkdir()
        (args.output/'logs').mkdir()
        for name, data in frozen.items():
            target = args.output/'source'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(data)
        inventory = {name:P.sha(args.output/'source'/name) for name in P.FILES}
        plan = dict(schema=P.SCHEMA, policy=P.POLICY, modes=P.MODES, output=str(args.output), campaign=str(args.campaign),
            campaign_sha256=spec['content_hash'], artifacts=artifacts, account=args.account, python=settings['python'],
            diagnostic_commit=commit, diagnostic_source=inventory, **P.AUTHORITY)
        P.write_new(args.output/'plan.json', dict(plan, content_hash=P.digest(plan)))
        with (args.output/'diagnostic.sha256').open('x') as stream:
            for name in ('plan.json', *('source/'+n for n in P.FILES)):
                stream.write(P.sha(args.output/name)+'  '+name+'\n')
        argv = request(args.output, args.account)
        P.write_new(args.output/'submission_intent.json', dict(status='unknown_until_ledger_written', request=argv))
        answer = command(argv, env=env)
        match = re.fullmatch(r'(\d+)(?:;[A-Za-z0-9_.-]+)?', answer)
        if not match:
            raise ValueError('Ambiguous sbatch reply; inspect scheduler/intent before another submission: '+answer)
        job = match.group(1)
        with (args.output/'submitted_job_ids.tsv').open('x') as stream:
            stream.write('diagnostic\t'+job+'\n')
            stream.flush()
            os.fsync(stream.fileno())
    print('Diagnostic job:', job)
    print('Output:', args.output)
    print('Old campaigns, queued jobs and environments unchanged.')


if __name__ == '__main__':
    launch(parse())
