#!/usr/bin/env python3
"""Preview or queue one-/two-node GH200 diagnostics only; never production."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
TIGRIS_PYTHON='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python'
FILES=('part_ev_relational_gh_scaling_policy.py','diagnose_part_ev_relational_gh_scaling.py',
       'submit_part_ev_relational_gh_scaling_diagnostic.py')


def policy():
    spec=importlib.util.spec_from_file_location('_gh_scaling_policy',Path(__file__).with_name(FILES[0]))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def request(output,launch,world,dependency=None):
    if world not in (1,2):raise ValueError('Only fixed one-/two-node probes')
    args=['sbatch','--parsable',f'--job-name=evrel_gh{world}_scaling_diag','--partition=tigris',
        '--account='+launch['account'],f'--nodes={world}',f'--ntasks={world}','--ntasks-per-node=1',
        '--gres=gpu:gh200:1','--cpus-per-task=12','--mem=128G','--time=30','--export=ALL',
        '--no-requeue','--kill-on-invalid-dep=yes',
        '--output='+str(output/f'world_{world}_%j.out'),'--error='+str(output/f'world_{world}_%j.err')]
    if dependency is not None:
        if not re.fullmatch('[1-9][0-9]*',dependency):raise ValueError('Exact dependency job ID required')
        args.append('--dependency=afterok:'+dependency)
    return [*args,str(output/f'worker_{world}.sh')]


def write_lf(path,value):
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(value);stream.flush();os.fsync(stream.fileno())


def worker_text(campaign,output,launch,world):
    python=Path(launch['python']);quote=shlex.quote
    command=[str(python),'-B',str(output/FILES[1]),'--campaign',str(campaign),'--output',str(output),'--world',str(world)]
    return '\n'.join(['#!/usr/bin/env bash','set -euo pipefail','cd -- '+quote(str(output)),
        'sha256sum --quiet -c diagnostic.sha256',
        'export PATH='+quote(str(python.parent))+':"$PATH"',
        'export LD_LIBRARY_PATH='+quote(str(python.parent.parent/'lib'))+'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}',
        'export PYTHONPATH='+quote(str(campaign/'source')),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1',
        'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE PYTHONHOME MASTER_ADDR MASTER_PORT',
        'unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG',
        'unset EVRELATIONAL_STOP_FILE EVRELATIONALTEMPLATE_STOP_FILE EVRELATIONAL_SPORC_STOP_FILE',
        'for diag_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$diag_name"; done',
        'export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"',
        'export MASTER_PORT="$((20000 + SLURM_JOB_ID % 30000))"',
        f'exec srun --kill-on-bad-exit=1 --ntasks={world} --ntasks-per-node=1 --cpu-bind=cores '+shlex.join(command),''])


def environment(launch,source):
    env=os.environ.copy();python=Path(launch['python'])
    for key in list(env):
        if key.startswith(('NCCL_','TORCH_NCCL_')) or key in ('PYTHONHOME','RANK','LOCAL_RANK','WORLD_SIZE',
                'LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE',
                'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','CUBLAS_WORKSPACE_CONFIG'):
            env.pop(key,None)
    env.update(PATH=str(python.parent)+os.pathsep+env.get('PATH',''),PYTHONPATH=str(source),
        PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    env['LD_LIBRARY_PATH']=str(python.parent.parent/'lib')+(os.pathsep+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    return env


def command(args,*,env):
    result=subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=180)
    if result.returncode:raise RuntimeError('Command failed: '+shlex.join(args)+'\n'+result.stdout+'\n'+result.stderr)
    return result.stdout.strip()


def freeze(identity,output):
    P=policy();output.mkdir(parents=True,exist_ok=False)
    for name in FILES:shutil.copyfile(ROOT/'scripts'/name,output/name)
    record=dict(schema=P.SCHEMA,campaign=str(identity['campaign']),output=str(output),
        evidence_sha256=identity['evidence_sha256'],evidence_files_sha256=identity['evidence_files_sha256'],
        declaration=P.DECLARATION,authorizes_training=False,production_submission=False,
        requests={str(world):request(output,identity['launch'],world) for world in (1,2)})
    P.write_new(output/'request.json',record)
    files=[*FILES,'request.json']
    for world in (1,2):
        name=f'worker_{world}.sh';write_lf(output/name,worker_text(identity['campaign'],output,identity['launch'],world));files.append(name)
    write_lf(output/'diagnostic.sha256',''.join(P.sha(output/name)+'  '+name+'\n' for name in files))
    return record


def preflight(identity,output,requests):
    P=policy();launch=identity['launch'];env=environment(launch,identity['source'])
    P.require(platform.system()=='Linux' and platform.machine()=='aarch64','Submit on Linux aarch64 Tigris')
    # The original launcher records Path(...).resolve(): bin/python can be
    # stored as bin/python3.10. Match executable identity, as the frozen worker
    # does, without granting a different environment or changing recorded argv.
    recorded=Path(launch['python']).resolve();expected=Path(TIGRIS_PYTHON).resolve()
    P.require(recorded==expected,'Existing recorded interpreter required: '
        f'recorded={launch["python"]!r} resolves to {str(recorded)!r}; '
        f'expected={TIGRIS_PYTHON!r} resolves to {str(expected)!r}')
    P.require(shutil.disk_usage(output).free>=4*2**30+512*2**20,'Need 4-GiB reserve plus 512-MiB diagnostic headroom')
    partition=command(['scontrol','show','partition','tigris','-o'],env=env)
    fields=dict(part.split('=',1) for part in partition.split() if '=' in part)
    P.require(fields.get('PartitionName')=='tigris' and fields.get('State')=='UP','Tigris partition unavailable')
    P.require(fields.get('MaxNodes')=='UNLIMITED' or int(fields['MaxNodes'])>=2,'Two-node allocation not allowed')
    # Both exact initial resource requests, account and inherited QoS must pass
    # Slurm's own check before submitting either allocation. No budget inference.
    command(['squeue','--me','-h','-o','%i|%j|%T'],env=env)
    script=('import json,torch; from part_ev_relational_template.protocol import runtime_environment; '
        'print(json.dumps(dict(environment=runtime_environment(),nccl=torch.distributed.is_nccl_available(),cuda=torch.version.cuda)))')
    observed=json.loads(command([launch['python'],'-B','-c',script],env=env))
    P.require(observed['environment']==identity['spec']['environment'] and observed['nccl'] is True
        and observed['cuda'] is not None,'Actual recorded environment/CUDA/NCCL compatibility failed')
    for args in requests:command([args[0],'--test-only',*args[1:]],env=env)
    P.require(P.authenticate(identity['campaign'])['evidence_sha256']==identity['evidence_sha256'],'Evidence changed during preflight')
    return env


def queue(identity,output):
    P=policy();freeze(identity,output)
    env=preflight(identity,output,[request(output,identity['launch'],world) for world in (1,2)])
    jobs={}
    for world in (1,2):
        args=request(output,identity['launch'],world,jobs.get('1') if world==2 else None)
        P.write_new(output/f'world_{world}_submission_intent.json',dict(status='unknown',request=args,
            evidence_sha256=identity['evidence_sha256'],authorizes_training=False))
        answer=command(args,env=env);match=re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?',answer)
        P.require(match is not None,'Unknown sbatch acknowledgement; inspect intent/accounting, never blindly retry')
        jobs[str(world)]=match.group(1)
        P.write_new(output/f'world_{world}_submission.json',dict(status='recorded',job_id=match.group(1),
            request=args,evidence_sha256=identity['evidence_sha256'],authorizes_training=False))
        print(f'{world}-GH200 diagnostic job: '+match.group(1),flush=True)
    return dict(status='queued_diagnostics_only',jobs=jobs,authorizes_training=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--submit',action='store_true');args=parser.parse_args(argv);P=policy()
    P.require(not any(p.is_symlink() for p in (args.output,*args.output.parents,args.campaign,*args.campaign.parents)),'Canonical paths required')
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve()
    P.require(campaign.parent==ROOT/'checkpoints/part_ev_relational_template','Original owned Tigris relational campaign required')
    P.require(output.is_relative_to(ROOT/'diagnostics') and output!=ROOT/'diagnostics' and not output.exists(),'Fresh owned diagnostic output required; no blind retry')
    identity=P.authenticate(campaign)
    preview=dict(schema=P.SCHEMA,campaign=str(campaign),output=str(output),declaration=P.DECLARATION,
        evidence_sha256=identity['evidence_sha256'],requests={str(w):request(output,identity['launch'],w) for w in (1,2)},
        two_node_dependency='afterok:one_node_job',authorizes_training=False)
    print(json.dumps(preview,indent=2),flush=True)
    if args.submit:print(json.dumps(queue(identity,output),indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
