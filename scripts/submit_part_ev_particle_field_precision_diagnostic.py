#!/usr/bin/env python3
"""Prepare one isolated SPORC A100 precision diagnostic; default is a read-only preview."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def authenticate(campaign):
    source = campaign / 'source'
    if source.is_symlink() or not source.is_dir():
        raise ValueError('Existing campaign with a real frozen source directory is required')
    expected = json.loads((campaign / 'source_manifest.json').read_text(encoding='utf-8'))
    actual = {}
    for path in source.rglob('*'):
        if path.is_symlink():
            raise ValueError('Frozen source symlink is forbidden')
        if path.is_file():
            actual[path.relative_to(source).as_posix()] = digest(path)
    if not actual or actual != expected:
        raise ValueError('Original source manifest does not match the frozen campaign')
    launch = json.loads((campaign / 'launch.json').read_text(encoding='utf-8'))
    python = Path(launch['python'])
    account = launch['account']
    if not python.is_absolute() or not re.fullmatch(r'[A-Za-z0-9_.-]+', account):
        raise ValueError('Invalid original interpreter/account')
    if not (source / 'part_ev_particle_field_sporc' / 'config.py').is_file():
        raise ValueError('Original SPORC particle-field source is required')
    return python, account


def output_path(path, campaign):
    path = Path(path).absolute()
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise ValueError('Output cannot traverse a symlink')
    path = path.resolve()
    if path.exists():
        raise FileExistsError('Use a new diagnostic directory; never resubmit in place')
    if (path.is_relative_to(campaign) or any(p in ('source', 'checkpoints') for p in path.parts) or
            path.is_relative_to(ROOT / 'part_ev_particle_field') or path.is_relative_to(ROOT / 'scripts')):
        raise ValueError('Diagnostic output must be outside campaigns and model/tool source')
    return path


def environment():
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith(('SBATCH_', 'SLURM_')) or key in ('PYTHONHOME', 'PYTHONPATH'):
            env.pop(key, None)
    return env


def worker_text(output, source, python):
    q = shlex.quote
    return f'''#!/usr/bin/env bash
set -euo pipefail
cd -- {q(str(output))}
sha256sum --check diagnostic.sha256
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH={q(str(source))}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH={q(str(python.parent.parent / 'lib'))}"${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
unset PYTHONHOME RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for pf_diag_name in ${{!NCCL_@}} ${{!TORCH_NCCL_@}}; do unset "$pf_diag_name"; done
[[ "$(uname -m)" == x86_64 ]]
exec {q(str(python))} -B -s -u {q(str(output / 'diagnose.py'))} \\
  --source {q(str(source))} --device cuda --threads 2 \\
  --expected-manifest-sha256 {q(digest(source.parent / 'source_manifest.json'))} \\
  --output {q(str(output / 'report.json'))}
'''


def request(output, account):
    return ['sbatch', '--parsable', '--account=' + account, '--partition=tier3',
            '--job-name=evpf_precision_diag', '--nodes=1', '--ntasks=1',
            '--gres=gpu:a100:1', '--cpus-per-task=4', '--mem=32G', '--time=00:30:00',
            '--no-requeue', '--export=ALL', '--chdir=' + str(output),
            '--output=' + str(output / 'diagnostic_%j.out'),
            '--error=' + str(output / 'diagnostic_%j.err'), str(output / 'worker.sh')]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--submit', action='store_true', help='Freeze the diagnostic and submit exactly one GPU job')
    args = parser.parse_args(argv)
    if args.campaign.is_symlink():
        raise ValueError('Symlinked campaign is forbidden')
    campaign = args.campaign.resolve(strict=True)
    python, account = authenticate(campaign)
    output = output_path(args.output, campaign)
    command = request(output, account)
    tool = ROOT / 'scripts/diagnose_part_ev_particle_field_precision.py'
    if not tool.is_file():
        raise ValueError('Diagnostic script is missing')
    print(json.dumps(dict(preview_only=not args.submit, authorizes_training=False,
                          source=str(campaign / 'source'), python=str(python), output=str(output),
                          request=command), indent=2), flush=True)
    if not args.submit:
        return 0
    if not shutil.which('sbatch') or not shutil.which('sha256sum') or not python.is_file():
        raise ValueError('SPORC sbatch, sha256sum and the original interpreter are required')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(tool, output / 'diagnose.py')
    (output / 'worker.sh').write_text(worker_text(output, campaign / 'source', python), encoding='utf-8', newline='\n')
    checks = ''.join(digest(output / name) + '  ' + name + '\n' for name in ('diagnose.py', 'worker.sh'))
    (output / 'diagnostic.sha256').write_text(checks, encoding='utf-8', newline='\n')
    provenance = dict(diagnostic_only=True, authorizes_training=False, campaign=str(campaign),
                      source_manifest_sha256=digest(campaign / 'source_manifest.json'),
                      launch_sha256=digest(campaign / 'launch.json'), launcher_sha256=digest(__file__),
                      request=command)
    (output / 'request.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    env = environment()
    preflight = subprocess.run([command[0], '--test-only', *command[1:]], env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (output / 'preflight.txt').write_text(preflight.stdout, encoding='utf-8')
    preflight.check_returncode()
    # A durable intent plus exclusive output directory prevents automatic retries
    # after an ambiguous scheduler response. No production/controller is called.
    (output / 'submission_intent.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    submitted = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    (output / 'sbatch_stdout.txt').write_text(submitted.stdout, encoding='utf-8')
    (output / 'sbatch_stderr.txt').write_text(submitted.stderr, encoding='utf-8')
    submitted.check_returncode()
    response = submitted.stdout.strip()
    if not re.fullmatch(r'[1-9][0-9]*(?:;[A-Za-z0-9_.-]+)?', response):
        raise ValueError('Ambiguous sbatch response: inspect saved response and queue before any new submission')
    job = response.split(';', 1)[0]
    (output / 'job_id.txt').write_text(job + '\n', encoding='utf-8')
    print(f'Diagnostic job: {job}\nReport: {output / "report.json"}\n'
          f'Logs: {output}/diagnostic_{job}.out and .err\nNo production submission.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
