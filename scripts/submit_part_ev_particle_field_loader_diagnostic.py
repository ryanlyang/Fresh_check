#!/usr/bin/env python3
"""Freeze/preview one short two-A100 loader-only diagnostic; never production."""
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
from part_ev_particle_field_sporc import protocol as P,submission as S

ROOT=Path(__file__).resolve().parents[1]


def write_lf(path,text):
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(text);stream.flush();os.fsync(stream.fileno())


def request(output,launch):
    return ['sbatch','--parsable','--job-name=evpf_loader_diag','--partition=tier3','--account='+launch['account'],
        '--nodes=1','--ntasks=1','--gres=gpu:a100:2','--cpus-per-task=8','--mem=128G','--time=15',
        '--export=ALL','--no-requeue','--output='+str(output/'diagnostic_%j.out'),
        '--error='+str(output/'diagnostic_%j.err'),str(output/'worker.sh')]


def freeze(campaign,output,launch,mode):
    if output.exists():raise FileExistsError('Fresh diagnostic output required; never blindly resubmit')
    output.mkdir(parents=True);shutil.copyfile(ROOT/'scripts/diagnose_part_ev_particle_field_loader.py',output/'worker.py')
    identity=dict(schema='particle_field_loader_submission_v1',campaign=str(campaign),output=str(output),mode=mode,
        source_sha256=P.verify_snapshot(campaign),python=launch['python'],request=request(output,launch),
        diagnostic_only=True,authorizes_training=False,model_updates=0,cycles=2,
        replay_windows=[20,64,128,64],retained_primary_streams=True,
        train_val_payloads_opened=True,independent_test_opened=False)
    P.write(output/'request.json',identity)
    argv=[launch['python'],'-B','-m','torch.distributed.run','--standalone','--nproc_per_node=2','--max_restarts=0',
        str(output/'worker.py'),'--campaign',str(campaign),'--output',str(output),'--mode',mode]
    lines=['#!/usr/bin/env bash','set -euo pipefail','cd -- '+shlex.quote(str(output)),
        'sha256sum --quiet -c diagnostic.sha256','export PYTHONPATH='+shlex.quote(str(campaign/'source')),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1',
        'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME',
        'unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG',
        'unset EVPARTICLEFIELD_STOP_FILE EVPARTICLEFIELD_SPORC_STOP_FILE',
        'for diag_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$diag_name"; done',
        'exec '+shlex.join(argv),'']
    write_lf(output/'worker.sh','\n'.join(lines))
    write_lf(output/'diagnostic.sha256',''.join(P.sha(output/n)+'  '+n+'\n' for n in ('worker.py','worker.sh','request.json')))
    return identity


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('original','main_thread_close'),default='main_thread_close')
    p.add_argument('--submit',action='store_true');args=p.parse_args(argv)
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve()
    if (campaign.parent!=ROOT/'checkpoints/part_ev_particle_field_sporc'
            or not output.is_relative_to(ROOT/'diagnostics') or output==ROOT/'diagnostics'
            or any(p.is_symlink() for p in (output,*output.parents))):raise ValueError('Use canonical campaign and fresh diagnostics output')
    launch=P.checked(campaign/'launch.json')
    if P.verify_snapshot(campaign)!=launch['source_sha256']:raise ValueError('Frozen source changed')
    if Path(launch['python']).resolve()!=Path('/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python').resolve():
        raise ValueError('Use the recorded SPORC environment')
    print(json.dumps(dict(campaign=str(campaign),output=str(output),mode=args.mode,request=request(output,launch),
        authorizes_training=False,model_updates=0,train_val_payloads_opened=True,independent_test_opened=False),indent=2),flush=True)
    if not args.submit:return 0
    if platform.system()!='Linux' or platform.machine()!='x86_64':raise ValueError('Submit on Linux x86_64 SPORC')
    identity=freeze(campaign,output,launch,args.mode);S.preflight(output,launch,[request(output,launch)])
    P.write(output/'submission_intent.json',dict(identity,status='unknown'))
    answer=S.command(request(output,launch),env=S.environment(launch['python'],campaign/'source'))
    found=re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?',answer)
    if not found:raise ValueError('Unknown sbatch acknowledgement; do not blindly resubmit')
    P.write(output/'submission.json',dict(identity,status='recorded',job_id=found.group(1)))
    print('Diagnostic job: '+found.group(1)+'\nReport: '+str(output/'report.json')+'\nNo production submitted.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
