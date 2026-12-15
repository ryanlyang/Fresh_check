#!/usr/bin/env python3
"""Freeze/queue one four-way GH200 precision diagnostic, never production."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part_ev_particle_field import protocol as P, submission as S
from scripts.part_ev_particle_field_precision_isolation_policy import DECLARATION

ROOT = Path(__file__).resolve().parents[1]
FILES = ('diagnose_part_ev_particle_field_precision_isolation.py',
    'part_ev_particle_field_precision_isolation_policy.py', 'diagnose_part_ev_particle_field_precision.py')
NOTE = 'part_ev_particle_field/GH200_PRECISION_ISOLATION_DIAGNOSTIC.md'


def write_lf(path, text):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text); stream.flush(); os.fsync(stream.fileno())


def authenticate(campaign):
    launch = P.checked(campaign/'launch.json'); source = P.verify_snapshot(campaign)
    if (launch.get('source_sha256') != source or launch.get('platform') != 'tigris'
        or launch.get('resources', {}).get('machine') != 'aarch64'
        or launch['resources'].get('gpu') != 'gh200' or launch['resources'].get('gpus') != 1
        or not re.fullmatch(r'[A-Za-z0-9_.-]+', launch.get('account', ''))
        or not (campaign/'source/part_ev_particle_field/model.py').is_file()):
        raise ValueError('Original single-GH200 particle-field source/launch required')
    return launch


def request(output, launch):
    return ['sbatch', '--parsable', '--job-name=evpf_gh_precision_diag', '--partition=tigris',
        '--account='+launch['account'], '--nodes=1', '--ntasks=1', '--gres=gpu:gh200:1',
        '--cpus-per-task=12', '--mem=128G', '--time=30', '--export=ALL', '--no-requeue',
        '--output='+str(output/'diagnostic_%j.out'), '--error='+str(output/'diagnostic_%j.err'), str(output/'worker.sh')]


def freeze(campaign, output, launch):
    if output.exists(): raise FileExistsError('Fresh diagnostic output required; never blindly retry unknown submission')
    output.mkdir(parents=True)
    for name in FILES: shutil.copyfile(ROOT/'scripts'/name, output/name)
    shutil.copyfile(ROOT/NOTE, output/'DIAGNOSTIC.md')
    identity = dict(schema='particle_field_tigris_precision_isolation_submission_v1',
        campaign=str(campaign), output=str(output), source_sha256=P.verify_snapshot(campaign),
        source_manifest_sha256=P.sha(campaign/'source_manifest.json'), launch_sha256=P.sha(campaign/'launch.json'),
        declared_original_environment_sha256=P.digest(launch['environment']), python=launch['python'],
        declaration=DECLARATION, declaration_sha256=P.digest(DECLARATION), request=request(output, launch),
        diagnostic_only=True, authorizes_training=False, optimizer_updates=0, backward_calls=0,
        root_data_opened=False, native_fp16_reduced_precision_reduction=True)
    P.write(output/'request.json', identity)
    argv = [launch['python'], '-B', '-s', '-u', str(output/FILES[0]), '--source', str(campaign/'source'),
        '--device', 'cuda', '--threads', '4', '--expected-manifest-sha256', identity['source_manifest_sha256'],
        '--output', str(output/'report.json')]
    lines = ['#!/usr/bin/env bash', 'set -euo pipefail', 'cd -- '+shlex.quote(str(output)),
        'sha256sum --quiet -c diagnostic.sha256', 'export PYTHONPATH='+shlex.quote(str(campaign/'source')),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1',
        'export LD_LIBRARY_PATH='+shlex.quote(str(Path(launch['python']).parent.parent/'lib'))+'"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
        'unset PYTHONHOME RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT',
        'unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG',
        'for pf_diag_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$pf_diag_name"; done',
        '[[ "$(uname -m)" == aarch64 ]]', 'exec '+shlex.join(argv), '']
    write_lf(output/'worker.sh', '\n'.join(lines))
    names = (*FILES, 'DIAGNOSTIC.md', 'worker.sh', 'request.json')
    write_lf(output/'diagnostic.sha256', ''.join(P.sha(output/name)+'  '+name+'\n' for name in names))
    return identity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--submit', action='store_true'); args = parser.parse_args(argv)
    if any(p.is_symlink() for p in (args.campaign, *args.campaign.parents, args.output, *args.output.parents)):
        raise ValueError('Canonical campaign/output paths required')
    campaign = args.campaign.resolve(strict=True); output = args.output.resolve()
    if campaign.parent != ROOT/'checkpoints/part_ev_particle_field' or not output.is_relative_to(ROOT/'diagnostics') or output == ROOT/'diagnostics':
        raise ValueError('Use an existing particle-field campaign and fresh owned diagnostics output')
    launch = authenticate(campaign)
    print(json.dumps(dict(campaign=str(campaign), output=str(output), request=request(output, launch),
        declaration=DECLARATION, preview_only=not args.submit, diagnostic_only=True,
        authorizes_training=False, optimizer_updates=0, backward_calls=0, root_data_opened=False), indent=2), flush=True)
    if not args.submit: return 0
    if platform.system() != 'Linux' or platform.machine() != 'aarch64': raise ValueError('Submit on Tigris Linux aarch64')
    expected = '/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python'
    if Path(launch['python']).resolve() != Path(expected).resolve(): raise ValueError('Use the recorded existing Tigris interpreter')
    identity = freeze(campaign, output, launch); argv = request(output, launch)
    S.preflight(output, launch, [argv])
    P.write(output/'submission_intent.json', dict(identity, status='unknown'))
    answer = S.command(argv, env=S.environment(launch['python'], campaign/'source'))
    match = re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?', answer)
    if not match: raise ValueError('Unknown sbatch acknowledgement; do not blindly retry')
    P.write(output/'submission.json', dict(identity, status='recorded', job_id=match.group(1)))
    print('Diagnostic job: '+match.group(1)+'\nReport: '+str(output/'report.json')+'\nNo production submission.', flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
