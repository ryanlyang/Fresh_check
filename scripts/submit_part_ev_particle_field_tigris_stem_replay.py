#!/usr/bin/env python3
"""Freeze one saved-input GH200 diagnosis; never submits candidate production."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_particle_field_stem import protocol as P,submission as S
from scripts.part_ev_particle_field_stem_replay_policy import DECLARATION,evidence

ROOT=Path(__file__).resolve().parents[1]
FILES=('diagnose_part_ev_particle_field_stem_replay.py','part_ev_particle_field_stem_replay_policy.py',
    'diagnose_part_ev_particle_field_precision_isolation.py','part_ev_particle_field_precision_isolation_policy.py',
    'diagnose_part_ev_particle_field_precision.py')
NOTE='part_ev_particle_field_stem/GH200_SAVED_INPUT_REPLAY.md'


def write_lf(path,text):
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(text);stream.flush();os.fsync(stream.fileno())


def request(output,launch):
    return ['sbatch','--parsable','--job-name=evpf_gh_stem_replay','--partition=tigris',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--gres=gpu:gh200:1',
        '--cpus-per-task=12','--mem=128G','--time=30','--export=ALL','--no-requeue',
        '--output='+str(output/'diagnostic_%j.out'),'--error='+str(output/'diagnostic_%j.err'),str(output/'worker.sh')]


def freeze(bundle,output):
    if output.exists():raise FileExistsError('Fresh diagnostic output required; no blind retry')
    output.mkdir(parents=True);campaign=bundle['campaign'];launch=bundle['launch']
    for name in FILES:shutil.copyfile(ROOT/'scripts'/name,output/name)
    shutil.copyfile(ROOT/NOTE,output/'DIAGNOSTIC.md')
    identity=dict(schema='particle_field_stem_replay_submission_v1',campaign=str(campaign),output=str(output),
        original_benchmark_job=bundle['benchmark']['job_id'],evidence_sha256=bundle['evidence_sha256'],
        evidence_files_sha256=bundle['evidence_files_sha256'],source_manifest_sha256=bundle['source_manifest_sha256'],
        source_sha256=launch['source_sha256'],declaration=DECLARATION,declaration_sha256=P.digest(DECLARATION),
        python=launch['python'],request=request(output,launch),diagnostic_only=True,authorizes_training=False,
        optimizer_updates=0,backward_calls=0,root_event_payloads_opened=False)
    P.write(output/'request.json',identity)
    argv=[launch['python'],'-B','-s','-u',str(output/FILES[0]),'--campaign',str(campaign),'--device','cuda',
        '--threads','4','--expected-evidence-sha256',bundle['evidence_sha256'],'--output',str(output/'report.json')]
    lines=['#!/usr/bin/env bash','set -euo pipefail','cd -- '+shlex.quote(str(output)),
        'sha256sum --quiet -c diagnostic.sha256','export PYTHONPATH='+shlex.quote(str(campaign/'source')),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1',
        'export LD_LIBRARY_PATH='+shlex.quote(str(Path(launch['python']).parent.parent/'lib'))+'"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
        'unset PYTHONHOME RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT',
        'unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG',
        'for pf_replay_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$pf_replay_name"; done',
        '[[ "$(uname -m)" == aarch64 ]]','exec '+shlex.join(argv),'']
    write_lf(output/'worker.sh','\n'.join(lines))
    names=(*FILES,'DIAGNOSTIC.md','worker.sh','request.json')
    write_lf(output/'diagnostic.sha256',''.join(P.sha(output/n)+'  '+n+'\n' for n in names))
    return identity


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--submit',action='store_true');args=parser.parse_args(argv)
    if any(p.is_symlink() for p in (args.campaign,*args.campaign.parents,args.output,*args.output.parents)):
        raise ValueError('Canonical campaign/output paths required')
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve()
    if campaign.parent!=ROOT/'checkpoints/part_ev_particle_field_stem' or not output.is_relative_to(ROOT/'diagnostics') or output==ROOT/'diagnostics':
        raise ValueError('Use an existing stem campaign and fresh owned diagnostics output')
    bundle=evidence(campaign);launch=bundle['launch']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',launch['account']):raise ValueError('Invalid original account')
    print(json.dumps(dict(campaign=str(campaign),output=str(output),request=request(output,launch),declaration=DECLARATION,
        evidence_sha256=bundle['evidence_sha256'],preview_only=not args.submit,diagnostic_only=True,
        authorizes_training=False,optimizer_updates=0,backward_calls=0),indent=2),flush=True)
    if not args.submit:return 0
    if platform.system()!='Linux' or platform.machine()!='aarch64':raise ValueError('Submit on Tigris Linux aarch64')
    expected='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python'
    if Path(launch['python']).resolve()!=Path(expected).resolve():raise ValueError('Use the recorded existing Tigris interpreter')
    identity=freeze(bundle,output);argv=request(output,launch)
    S.preflight(output,launch,[argv]);P.write(output/'submission_intent.json',dict(identity,status='unknown'))
    answer=S.command(argv,env=S.environment(launch['python'],campaign/'source'))
    match=re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?',answer)
    if not match:raise ValueError('Unknown sbatch acknowledgement; do not blindly retry')
    P.write(output/'submission.json',dict(identity,status='recorded',job_id=match.group(1)))
    print('Diagnostic job: '+match.group(1)+'\nSummary: '+str(output/'summary.json')+'\nNo production submission.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
