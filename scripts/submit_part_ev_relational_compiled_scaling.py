#!/usr/bin/env python3
"""Preview/queue compiled one-/two-GH200 diagnostics only; never production."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def local(name):
    spec=importlib.util.spec_from_file_location('_compiled_submit_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


P=local('part_ev_relational_compiled_scaling_policy')
L=local('submit_part_ev_relational_gh_scaling_diagnostic')
S=local('submit_part_ev_relational_solver_efficiency')
K=local('part_ev_relational_compiler_toolchain')


def request(output,launch,world,dependency=None):
    args=L.request(output,launch,world,dependency)
    args[args.index(f'--job-name=evrel_gh{world}_scaling_diag')]=f'--job-name=evrel_gh{world}_compiled_diag'
    return args


def worker_text(campaign,output,launch,world):
    text=L.worker_text(campaign,output,launch,world)
    before=shlex.quote(str(output/'diagnose_part_ev_relational_gh_scaling.py'))
    after=shlex.quote(str(output/'diagnose_part_ev_relational_compiled_scaling.py'))
    P.require(text.count(before)==1 and text.count('exec srun ')==1,'Expected exact existing diagnostic worker')
    lines=['for compiled_name in ${!TORCHINDUCTOR_@} ${!TORCHDYNAMO_@} ${!TRITON_@}; do unset "$compiled_name"; done']
    lines.extend('export '+key+'='+shlex.quote(value) for key,value in K.paths().items())
    # Rank cache selection happens in Python before archived imports, so each
    # srun task uses its own actual SLURM_PROCID rather than the batch rank.
    return text.replace(before,after,1).replace('exec srun ','\n'.join(lines)+'\nexec srun ',1)


def freeze(identity,output):
    output.mkdir(parents=True,exist_ok=False)
    for name in P.FILES:shutil.copyfile(ROOT/'scripts'/name,output/name)
    record=dict(schema=P.SCHEMA,campaign=str(identity['campaign']),output=str(output),
        evidence_sha256=identity['evidence_sha256'],evidence_files_sha256=identity['evidence_files_sha256'],
        declaration=P.DECLARATION,authorizes_training=False,production_submission=False,
        diagnostic_sources_sha256={name:P.sha(output/name) for name in P.FILES},
        requests={str(w):request(output,identity['launch'],w) for w in (1,2)})
    P.write_new(output/'request.json',record)
    for world in (1,2):L.write_lf(output/f'worker_{world}.sh',worker_text(identity['campaign'],output,identity['launch'],world))
    names=[*P.FILES,'request.json','worker_1.sh','worker_2.sh']
    L.write_lf(output/'diagnostic.sha256',''.join(P.sha(output/n)+'  '+n+'\n' for n in names))
    P.verify_bundle(output,identity)
    return record


def runtime_probe(identity,output,env):
    script=S.environment_probe()
    needle='cuda=torch.version.cuda,compiler_modules=modules'
    P.require(script.count(needle)==1,'Expected exact existing metadata-only compiler probe')
    script=script.replace(needle,'cuda=torch.version.cuda,nccl=torch.distributed.is_nccl_available(),compiler_modules=modules')
    raw=None
    try:
        raw=L.command([identity['launch']['python'],'-B','-c',script],env=env)
        return json.loads(raw)
    except (subprocess.TimeoutExpired,RuntimeError,ValueError) as error:
        def decoded(value):return value.decode(errors='replace') if isinstance(value,bytes) else value or ''
        stdout=decoded(getattr(error,'output',None)) or raw or ''
        stderr=decoded(getattr(error,'stderr',None)) or str(error)
        stages=[line.split(':',1)[1] for line in stderr.splitlines() if line.startswith('rel_solver_preflight:')]
        P.write_new(output/'preflight_runtime_failure.json',dict(phase='runtime_preflight',before_submission=True,
            authorizes_training=False,evidence_sha256=identity['evidence_sha256'],
            last_stage=stages[-1] if stages else 'unknown',stdout_tail=stdout[-8192:],stderr_tail=stderr[-8192:],
            error=type(error).__name__+': '+str(error),timeout_seconds=getattr(error,'timeout',None)))
        raise RuntimeError('Runtime/compiler/NCCL metadata preflight failed before submission') from error


def preflight(identity,output):
    launch=identity['launch']
    P.require(platform.system()=='Linux' and platform.machine()=='aarch64','Submit on Linux aarch64 Tigris')
    P.require(Path(launch['python']).resolve()==Path(L.TIGRIS_PYTHON).resolve(),'Existing archived interpreter required')
    P.require(shutil.disk_usage(output).free>=P.DECLARATION['reserve_bytes']+P.DECLARATION['diagnostic_budget_bytes'],
        'Need unchanged four-GiB reserve and shared 512-MiB diagnostic allowance')
    env=S.compiler_probe(P,output,L.environment(launch,identity['source']))
    partition=L.command(['scontrol','show','partition','tigris','-o'],env=env)
    fields=dict(x.split('=',1) for x in partition.split() if '=' in x)
    P.require(fields.get('PartitionName')=='tigris' and fields.get('State')=='UP','Tigris partition unavailable')
    P.require(fields.get('MaxNodes')=='UNLIMITED' or int(fields['MaxNodes'])>=2,'Two-node allocation not allowed')
    L.command(['squeue','--me','-h','-o','%i|%j|%T'],env=env)
    observed=runtime_probe(identity,output,env)
    modules=observed.get('compiler_modules',{})
    valid=(observed.get('environment')==identity['spec']['environment'] and observed.get('cuda') is not None and observed.get('nccl') is True
        and set(modules)=={'compile_fx','backend_registry'} and all(value is True for value in modules.values()))
    P.write_new(output/'preflight_runtime.json',dict(passed=valid,before_submission=True,authorizes_training=False,
        evidence_sha256=identity['evidence_sha256'],observed_environment_sha256=P.digest(observed.get('environment')),
        cuda=observed.get('cuda'),nccl=observed.get('nccl'),compiler_modules=modules,actual_NCCL_and_codegen='required_in_allocated_workers'))
    P.require(valid,'Archived environment/compiler compatibility failed; never install dependencies')
    for world in (1,2):
        args=request(output,launch,world);L.command([args[0],'--test-only',*args[1:]],env=env)
    P.require(P.authenticate(identity['campaign'])['evidence_sha256']==identity['evidence_sha256'],'Archive changed during preflight')
    P.verify_bundle(output,identity)
    return env


def queue(identity,output):
    freeze(identity,output);env=preflight(identity,output);jobs={}
    for world in (1,2):
        P.verify_bundle(output,identity)
        args=request(output,identity['launch'],world,jobs.get('1') if world==2 else None)
        P.write_new(output/f'world_{world}_submission_intent.json',dict(status='unknown',request=args,
            evidence_sha256=identity['evidence_sha256'],authorizes_training=False,production_submission=False))
        answer=L.command(args,env=env);match=re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?',answer)
        P.require(match is not None,'Unknown acknowledgement; inspect saved intent/accounting before recovery')
        jobs[str(world)]=match.group(1)
        P.write_new(output/f'world_{world}_submission.json',dict(status='recorded',job_id=match.group(1),request=args,
            evidence_sha256=identity['evidence_sha256'],authorizes_training=False,production_submission=False))
        print(f'{world}-GH200 compiled diagnostic job: '+match.group(1),flush=True)
    return dict(status='queued_compiled_diagnostics_only',jobs=jobs,authorizes_training=False,production_submission=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--submit',action='store_true');args=parser.parse_args(argv)
    P.require(not any(p.is_symlink() for p in (args.campaign,*args.campaign.parents,args.output,*args.output.parents)),
        'Canonical paths required')
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve()
    P.require(campaign.parent==ROOT/'checkpoints/part_ev_relational_template','Original owned relational archive required')
    P.require(output.is_relative_to(ROOT/'diagnostics') and output!=ROOT/'diagnostics' and not output.exists(),
        'Fresh owned output required; no blind retry')
    identity=P.authenticate(campaign)
    print(json.dumps(dict(schema=P.SCHEMA,campaign=str(campaign),output=str(output),declaration=P.DECLARATION,
        evidence_sha256=identity['evidence_sha256'],requests={str(w):request(output,identity['launch'],w) for w in (1,2)},
        two_node_dependency='afterok:one_node_compiled_job',authorizes_training=False,production_submission=False),indent=2),flush=True)
    if args.submit:print(json.dumps(queue(identity,output),indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
