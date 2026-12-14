#!/usr/bin/env python3
"""Freeze/queue two fresh audit attempts in one 15-minute job; never production."""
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
from part_ev_relational_template_sporc import protocol as P,submission as S

ROOT=Path(__file__).resolve().parents[1]


def write_lf(path,text):
    """Explicit LF files, including on submit hosts with older Python."""
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(text);stream.flush();os.fsync(stream.fileno())


def request(output,launch):
    return ['sbatch','--parsable','--job-name=evrel_shape_diag','--partition=tier3',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--gres=gpu:a100:2',
        '--cpus-per-task=8','--mem=128G','--time=15','--export=ALL','--no-requeue',
        '--output='+str(output/'diagnostic_%j.out'),'--error='+str(output/'diagnostic_%j.err'),
        str(output/'worker.sh')]


def freeze(campaign,output,launch):
    if output.exists():raise FileExistsError('Use a fresh diagnostic output; never retry an unknown submission')
    output.mkdir(parents=True)
    shutil.copyfile(ROOT/'scripts/diagnose_part_ev_relational_shape.py',output/'worker.py')
    candidate=output/'updated_audit';candidate.mkdir();(candidate/'__init__.py').write_text('',encoding='utf-8')
    for name in ('precision.py','shape_audit.py'):shutil.copyfile(ROOT/'part_ev_relational_template_sporc'/name,candidate/name)
    shutil.copyfile(ROOT/'part_ev_relational_template/observations.py',candidate/'observations.py')
    identity=dict(schema='relational_shape_diagnostic_submission_v2',campaign=str(campaign),
        source_sha256=P.verify_snapshot(campaign),output=str(output),python=launch['python'],
        request=request(output,launch),diagnostic_only=True,authorizes_training=False,
        attempts=2,fresh_updated_attempt=True,root_data_opened=False,checkpoint_payloads_opened=False)
    P.write(output/'request.json',identity)
    command=[launch['python'],'-B','-m','torch.distributed.run','--standalone','--nproc_per_node=2',
        '--max_restarts=0',str(output/'worker.py'),'--campaign',str(campaign),'--output',str(output)]
    lines=['#!/usr/bin/env bash','set -euo pipefail','cd -- '+shlex.quote(str(output)),
        'sha256sum --quiet -c diagnostic.sha256',
        'export PYTHONPATH='+shlex.quote(str(campaign/'source')+os.pathsep+str(output)),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1',
        'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME',
        'unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG',
        'unset EVRELATIONAL_STOP_FILE EVRELATIONALTEMPLATE_STOP_FILE EVRELATIONAL_SPORC_STOP_FILE',
        'for diag_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$diag_name"; done',
        'exec '+shlex.join(command),'']
    write_lf(output/'worker.sh','\n'.join(lines))
    files=['worker.py','worker.sh','request.json','updated_audit/__init__.py','updated_audit/precision.py','updated_audit/shape_audit.py','updated_audit/observations.py']
    write_lf(output/'diagnostic.sha256',''.join(P.sha(output/name)+'  '+name+'\n' for name in files))
    return identity


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--submit',action='store_true');args=p.parse_args(argv)
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve()
    if (campaign.parent!=ROOT/'checkpoints/part_ev_relational_template_sporc'
            or not output.is_relative_to(ROOT/'diagnostics') or output==ROOT/'diagnostics'
            or any(parent.is_symlink() for parent in [output,*output.parents])):
        raise ValueError('Use a canonical existing relational campaign and fresh owned diagnostics output')
    launch=P.checked(campaign/'launch.json');source_sha=P.verify_snapshot(campaign)
    if source_sha!=launch['source_sha256']:raise ValueError('Frozen campaign source changed')
    preview=dict(campaign=str(campaign),output=str(output),source_sha256=source_sha,
        request=request(output,launch),diagnostic_only=True,authorizes_training=False)
    print(json.dumps(preview,indent=2),flush=True)
    if not args.submit:return 0
    if platform.system()!='Linux' or platform.machine()!='x86_64':raise ValueError('Submit on Linux x86_64 SPORC')
    if Path(launch['python']).resolve()!=Path('/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python').resolve():
        raise ValueError('Use the existing recorded SPORC interpreter')
    identity=freeze(campaign,output,launch);argv=request(output,launch)
    S.preflight(output,launch,[argv])
    P.write(output/'submission_intent.json',dict(identity,status='unknown'))
    answer=S.command(argv,env=S.environment(launch['python'],campaign/'source'))
    match=re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?',answer)
    if not match:raise ValueError('Unknown sbatch acknowledgement; do not blindly submit again')
    P.write(output/'submission.json',dict(identity,status='recorded',job_id=match.group(1)))
    print('Diagnostic job: '+match.group(1)+'\nReport: '+str(output/'report.json')+'\nNo production submission.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
