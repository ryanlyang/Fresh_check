#!/usr/bin/env python3
"""Preview/queue one 60-minute SPORC allocation: compiled 2 A100s then 4 A100s."""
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

ROOT=Path(__file__).resolve().parents[1]

def local(name):
    spec=importlib.util.spec_from_file_location('_a100_submit_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

P=local('part_ev_relational_a100_scaling_policy')
K=local('part_ev_relational_a100_compiler')
L=local('submit_part_ev_relational_gh_scaling_diagnostic')
S=local('submit_part_ev_relational_solver_efficiency')


def request(output,launch):
    return ['sbatch','--parsable','--job-name=evrel_a100_2v4_diag','--partition=tier3',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--gres=gpu:a100:4',
        '--cpus-per-task=16','--mem=128G','--time=60','--export=ALL','--no-requeue',
        '--output='+str(output/'a100_pair_%j.out'),'--error='+str(output/'a100_pair_%j.err'),str(output/'worker.sh')]


def environment(identity):
    env=L.environment(identity['launch'],identity['source'])
    for key in list(env):
        if key.startswith(('TORCHINDUCTOR_','TORCHDYNAMO_','TRITON_')):env.pop(key)
    env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    return K.environment(env)


def worker_text(campaign,output,launch):
    quote=shlex.quote;python=Path(launch['python'])
    lines=['#!/usr/bin/env bash','set -euo pipefail','cd -- '+quote(str(output)),
        'sha256sum --quiet -c diagnostic.sha256',
        'export PATH='+quote(str(python.parent))+':"$PATH"',
        'export LD_LIBRARY_PATH='+quote(str(python.parent.parent/'lib'))+'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}',
        'export PYTHONPATH='+quote(str(campaign/'source')),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1',
        'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE PYTHONHOME MASTER_ADDR MASTER_PORT',
        'unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG',
        'for pair_name in ${!NCCL_@} ${!TORCH_NCCL_@} ${!TORCHINDUCTOR_@} ${!TORCHDYNAMO_@} ${!TRITON_@}; do unset "$pair_name"; done',
        'export TORCHINDUCTOR_COMPILE_THREADS=1']
    lines.extend('export '+key+'='+quote(value) for key,value in K.paths().items())
    for world in (2,4):
        command=[str(python),'-B','-m','torch.distributed.run','--standalone','--nnodes=1',f'--nproc-per-node={world}',
            str(output/'diagnose_part_ev_relational_a100_scaling.py'),'--campaign',str(campaign),'--output',str(output),'--world',str(world)]
        lines.append(shlex.join(command)+' > '+quote(str(output/f'world_{world}.out'))+' 2> '+quote(str(output/f'world_{world}.err')))
    lines.append('cat -- '+quote(str(output/'comparison.json')))
    return '\n'.join([*lines,''])


def freeze(identity,output):
    output.mkdir(parents=True,exist_ok=False)
    for name in P.FILES:shutil.copyfile(ROOT/'scripts'/name,output/name)
    record=dict(schema=P.SCHEMA,campaign=str(identity['campaign']),output=str(output),
        declaration=P.DECLARATION,evidence_sha256=identity['evidence_sha256'],
        evidence_files_sha256=identity['evidence_files_sha256'],cost_anchor=identity['cost_anchor'],
        authorizes_training=False,production_submission=False,
        diagnostic_sources_sha256={name:P.sha(output/name) for name in P.FILES},request=request(output,identity['launch']))
    P.write_new(output/'request.json',record)
    L.write_lf(output/'worker.sh',worker_text(identity['campaign'],output,identity['launch']))
    L.write_lf(output/'diagnostic.sha256',''.join(P.sha(output/n)+'  '+n+'\n' for n in [*P.FILES,'request.json','worker.sh']))
    P.verify_bundle(output,identity)
    return record


def runtime_probe_script(identity):
    script=S.environment_probe()
    replacements=(
        # Python -c puts the current checkout ahead of PYTHONPATH. Select the
        # authenticated archive before any Torch or project import; keep the
        # real worker source-closure guard below fully enabled.
        ('import json,sys\n','import json,sys\nsys.path.insert(0,'+repr(str(identity['source']))+')\n'),
        ('from part_ev_relational_template.protocol import runtime_environment',
         'from part_ev_relational_template_sporc.protocol import runtime_environment,load_launch\nload_launch('+repr(str(identity['campaign']))+',worker=True)'),
        ('cuda=torch.version.cuda,compiler_modules=modules',
         'cuda=torch.version.cuda,nccl=torch.distributed.is_nccl_available(),compiler_modules=modules'))
    for old,new in replacements:
        P.require(script.count(old)==1,'Expected exact metadata-only runtime probe')
        script=script.replace(old,new,1)
    return script


def runtime_probe(identity,output,env):
    script=runtime_probe_script(identity)
    try:return json.loads(L.command([identity['launch']['python'],'-B','-c',script],env=env))
    except (subprocess.TimeoutExpired,RuntimeError,ValueError) as error:
        def decoded(value):return value.decode(errors='replace') if isinstance(value,bytes) else value or ''
        stderr=decoded(getattr(error,'stderr',None)) or str(error)
        stages=[line.split(':',1)[1] for line in stderr.splitlines() if line.startswith('rel_solver_preflight:')]
        P.write_new(output/'preflight_runtime_failure.json',dict(before_submission=True,authorizes_training=False,
            error=type(error).__name__+': '+str(error),last_stage=stages[-1] if stages else 'unknown',
            stdout_tail=decoded(getattr(error,'output',None))[-8192:],stderr_tail=stderr[-8192:],
            timeout_seconds=getattr(error,'timeout',None)))
        raise RuntimeError('Runtime/compiler preflight failed before sbatch; inspect preflight_runtime_failure.json') from error


def preflight(identity,output):
    P.require(platform.system()=='Linux' and platform.machine()=='x86_64','Submit on Linux x86_64 sporcsubmit')
    P.require(Path(identity['launch']['python']).resolve()==Path(P.PYTHON).resolve(),'Existing archived SPORC interpreter required')
    P.require(shutil.disk_usage(output).free>=P.DECLARATION['reserve_bytes']+P.DECLARATION['diagnostic_budget_bytes'],
        'Need four-GiB reserve plus one-GiB shared diagnostic headroom')
    env=environment(identity)
    try:compiler=K.probe(env)
    except K.ToolchainError as error:
        P.write_new(output/'preflight_compiler_failure.json',dict(error.report,before_submission=True));raise
    P.write_new(output/'preflight_compiler.json',dict(compiler,before_submission=True))
    partition=L.command(['scontrol','show','partition','tier3','-o'],env=env)
    fields=dict(x.split('=',1) for x in partition.split() if '=' in x)
    P.require(fields.get('PartitionName')=='tier3' and fields.get('State')=='UP','tier3 partition unavailable')
    limit=fields.get('MaxTime','')
    if limit!='UNLIMITED':
        match=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',limit)
        P.require(match is not None,'Unknown partition time limit')
        days,hours,minutes,seconds=(int(x or 0) for x in match.groups())
        P.require(days*86400+hours*3600+minutes*60+seconds>=3600,'Partition cannot fit 60-minute diagnostic')
    nodes=L.command(['sinfo','-p','tier3','-N','-h','-o','%N|%G|%t'],env=env)
    P.require(any(re.search(r'gpu:a100:(\d+)',line) and int(re.search(r'gpu:a100:(\d+)',line).group(1))>=4
        for line in nodes.splitlines()),'No four-A100 node in tier3 inventory')
    L.command(['squeue','--me','-h','-o','%i|%j|%T'],env=env)
    observed=runtime_probe(identity,output,env)
    valid=(observed.get('environment')==identity['spec']['environment'] and observed.get('cuda') is not None
        and observed.get('nccl') is True and observed.get('compiler_modules')=={'compile_fx':True,'backend_registry':True})
    P.write_new(output/'preflight_runtime.json',dict(before_submission=True,passed=valid,authorizes_training=False,
        observed_environment_sha256=P.digest(observed.get('environment')),cuda=observed.get('cuda'),
        nccl=observed.get('nccl'),compiler_modules=observed.get('compiler_modules')))
    P.require(valid,'Archived environment/CUDA/NCCL/compiler module metadata differs; never install dependencies')
    args=request(output,identity['launch']);L.command([args[0],'--test-only',*args[1:]],env=env)
    P.write_new(output/'preflight_resources.json',dict(partition=partition,nodes=nodes,request=args,
        account_qos_request_test_passed=True,actual_GPU_NCCL_codegen='pending_allocated_worker',authorizes_training=False))
    P.require(P.authenticate(identity['campaign'])['evidence_sha256']==identity['evidence_sha256'],'Archive changed during preflight')
    P.verify_bundle(output,identity)
    return env


def queue(identity,output):
    freeze(identity,output);env=preflight(identity,output);args=request(output,identity['launch'])
    P.write_new(output/'submission_intent.json',dict(status='unknown',request=args,
        evidence_sha256=identity['evidence_sha256'],authorizes_training=False,production_submission=False))
    answer=L.command(args,env=env);match=re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?',answer)
    P.require(match is not None,'Unknown sbatch acknowledgement; inspect intent/accounting before any retry')
    row=dict(status='queued_2_then_4_A100_benchmark_only',job_id=match.group(1),request=args,
        authorizes_training=False,production_submission=False)
    P.write_new(output/'submission.json',row);return row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--submit',action='store_true');args=parser.parse_args(argv)
    P.require(not any(p.is_symlink() for p in (args.campaign,*args.campaign.parents,args.output,*args.output.parents)),
        'Canonical paths required')
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve()
    P.require(campaign.parent==ROOT/'checkpoints/part_ev_relational_template_sporc','Owned SPORC relational archive required')
    P.require(output.is_relative_to(ROOT/'diagnostics') and output!=ROOT/'diagnostics' and not output.exists(),
        'Fresh owned diagnostic output required; no blind retry')
    identity=P.authenticate(campaign)
    print(json.dumps(dict(schema=P.SCHEMA,campaign=str(campaign),output=str(output),declaration=P.DECLARATION,
        evidence_sha256=identity['evidence_sha256'],request=request(output,identity['launch']),
        historical_cost_anchor=identity['cost_anchor'],authorizes_training=False,production_submission=False),indent=2),flush=True)
    if args.submit:print(json.dumps(queue(identity,output),indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
