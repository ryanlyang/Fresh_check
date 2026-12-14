#!/usr/bin/env python3
"""Preview/queue one isolated two-A100 observer diagnostic; never production."""
import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_fullscale.protocol import file_sha256,write_json

ROOT=Path(__file__).resolve().parents[1]
FAMILIES=('scalar_vector','particle_field')


def write_lf(path,text):
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(text);stream.flush();os.fsync(stream.fileno())


def request(output,launch,family):
    return ['sbatch','--parsable','--job-name=ev'+('sv' if family=='scalar_vector' else 'pf')+'_observer_diag',
        '--partition=tier3','--account='+launch['account'],'--nodes=1','--ntasks=1','--gres=gpu:a100:2',
        '--cpus-per-task=8','--mem=128G','--time=15','--export=ALL','--no-requeue',
        '--output='+str(output/'diagnostic_%j.out'),'--error='+str(output/'diagnostic_%j.err'),str(output/'worker.sh')]


def freeze(campaign,output,launch,family,P):
    if output.exists():raise FileExistsError('Use a fresh diagnostic output; never retry an unknown submission')
    output.mkdir(parents=True);shutil.copyfile(ROOT/'scripts/diagnose_part_ev_sporc_observers.py',output/'worker.py')
    bundle=output/'updated_audit';bundle.mkdir();(bundle/'__init__.py').write_text('',encoding='utf-8')
    precision_package='part_ev_particle_field_sporc' if family=='particle_field' else 'part_ev_scalar_vector'
    shutil.copyfile(ROOT/precision_package/'precision.py',bundle/'precision.py')
    shutil.copyfile(ROOT/('part_ev_'+family)/'observations.py',bundle/'observations.py')
    identity=dict(schema='sporc_autograd_observer_submission_v1',family=family,campaign=str(campaign),output=str(output),
        source_sha256=P.verify_snapshot(campaign),python=launch['python'],request=request(output,launch,family),
        diagnostic_only=True,authorizes_training=False,attempts_per_rank=4,arms=['control','candidate'],
        root_data_opened=False,checkpoint_payloads_opened=False)
    write_json(output/'request.json',identity)
    argv=[launch['python'],'-B','-m','torch.distributed.run','--standalone','--nproc_per_node=2','--max_restarts=0',
        str(output/'worker.py'),'--family',family,'--campaign',str(campaign),'--output',str(output)]
    lines=['#!/usr/bin/env bash','set -euo pipefail','cd -- '+shlex.quote(str(output)),
        'sha256sum --quiet -c diagnostic.sha256',
        'export PYTHONPATH='+shlex.quote(str(campaign/'source')+os.pathsep+str(output)),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1',
        'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME',
        'unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG',
        'unset EVSCALARVECTOR_STOP_FILE EVSCALARVECTOR_SPORC_STOP_FILE',
        'unset EVPARTICLEFIELD_STOP_FILE EVPARTICLEFIELD_SPORC_STOP_FILE',
        'for diag_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$diag_name"; done',
        'exec '+shlex.join(argv),'']
    write_lf(output/'worker.sh','\n'.join(lines))
    files=['worker.py','worker.sh','request.json','updated_audit/__init__.py','updated_audit/precision.py','updated_audit/observations.py']
    write_lf(output/'diagnostic.sha256',''.join(file_sha256(output/n)+'  '+n+'\n' for n in files))
    return identity


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family',choices=FAMILIES,required=True)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--submit',action='store_true');args=p.parse_args(argv)
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve()
    if (campaign.parent!=ROOT/('checkpoints/part_ev_'+args.family+'_sporc')
            or not output.is_relative_to(ROOT/'diagnostics') or output==ROOT/'diagnostics'
            or any(parent.is_symlink() for parent in (output,*output.parents))):
        raise ValueError('Use the matching existing campaign and fresh canonical diagnostics output')
    package='part_ev_'+args.family+'_sporc';P=importlib.import_module(package+'.protocol');S=importlib.import_module(package+'.submission')
    launch=P.checked(campaign/'launch.json')
    if P.verify_snapshot(campaign)!=launch['source_sha256']:raise ValueError('Frozen campaign source changed')
    if Path(launch['python']).resolve()!=Path('/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python').resolve():
        raise ValueError('Use the recorded existing SPORC interpreter')
    print(json.dumps(dict(family=args.family,campaign=str(campaign),output=str(output),source_sha256=launch['source_sha256'],
        request=request(output,launch,args.family),diagnostic_only=True,authorizes_training=False,attempts_per_rank=4),indent=2),flush=True)
    if not args.submit:return 0
    if platform.system()!='Linux' or platform.machine()!='x86_64':raise ValueError('Submit on Linux x86_64 SPORC')
    identity=freeze(campaign,output,launch,args.family,P);argv=request(output,launch,args.family)
    S.preflight(output,launch,[argv]);write_json(output/'submission_intent.json',dict(identity,status='unknown'))
    answer=S.command(argv,env=S.environment(launch['python'],campaign/'source'))
    match=re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?',answer)
    if not match:raise ValueError('Unknown sbatch acknowledgement; never blindly resubmit')
    write_json(output/'submission.json',dict(identity,status='recorded',job_id=match.group(1)))
    print('Diagnostic job: '+match.group(1)+'\nReport: '+str(output/'report.json')+'\nNo production submission.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
