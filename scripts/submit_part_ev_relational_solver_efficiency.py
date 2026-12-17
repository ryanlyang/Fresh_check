#!/usr/bin/env python3
"""Preview/queue one paired solver-efficiency diagnostic; never production."""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
FILES=('submit_part_ev_relational_solver_efficiency.py','diagnose_part_ev_relational_solver_efficiency.py',
    'part_ev_relational_solver_execution.py','part_ev_relational_compiler_toolchain.py','submit_part_ev_relational_gh_scaling_diagnostic.py',
    'diagnose_part_ev_relational_gh_scaling.py','part_ev_relational_gh_scaling_policy.py')


def compiler_modules(torch_paths):
    """Find installed compiler modules without importing their parent packages."""
    from importlib.machinery import PathFinder
    def child(name,paths):
        return PathFinder.find_spec(name,paths) if paths is not None else None
    inductor=child('torch._inductor',torch_paths)
    dynamo=child('torch._dynamo',torch_paths)
    backends=child('torch._dynamo.backends',dynamo.submodule_search_locations if dynamo else None)
    return dict(compile_fx=child('torch._inductor.compile_fx',inductor.submodule_search_locations if inductor else None) is not None,
        backend_registry=child('torch._dynamo.backends.registry',backends.submodule_search_locations if backends else None) is not None)


def environment_probe():
    return inspect.getsource(compiler_modules)+'''
import json,sys
def mark(stage):print('rel_solver_preflight:'+stage,file=sys.stderr,flush=True)
mark('import_torch')
import torch
mark('import_runtime_metadata')
from part_ev_relational_template.protocol import runtime_environment
mark('runtime_environment')
environment=runtime_environment()
mark('compiler_module_metadata')
modules=compiler_modules(torch.__path__)
print(json.dumps(dict(environment=environment,cuda=torch.version.cuda,compiler_modules=modules)),flush=True)
mark('complete')
'''


def runtime_probe(L,P,identity,output,env):
    args=[identity['launch']['python'],'-B','-c',environment_probe()]
    raw=None
    try:
        raw=L.command(args,env=env);return json.loads(raw)
    except (subprocess.TimeoutExpired,RuntimeError,ValueError) as error:
        def decoded(value):return value.decode('utf-8',errors='replace') if isinstance(value,bytes) else value or ''
        stderr=decoded(getattr(error,'stderr',None)) or (str(error) if isinstance(error,RuntimeError) else '')
        stdout=decoded(getattr(error,'output',None)) or raw or ''
        stages=[line.split(':',1)[1] for line in stderr.splitlines() if line.startswith('rel_solver_preflight:')]
        row=dict(phase='runtime_preflight',before_submission=True,authorizes_training=False,
            evidence_sha256=identity['evidence_sha256'],last_stage=stages[-1] if stages else 'unknown',
            error=type(error).__name__+': '+str(error),stderr_tail=stderr[-8192:],stdout_tail=stdout[-8192:])
        if isinstance(error,subprocess.TimeoutExpired):row['timeout_seconds']=error.timeout
        P.write_new(output/'preflight_runtime_failure.json',row)
        raise RuntimeError('Runtime preflight failed before job submission; last stage: '+row['last_stage']+
            '; evidence: '+str(output/'preflight_runtime_failure.json')) from error


def local(name):
    spec=importlib.util.spec_from_file_location('_solver_eff_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def request(output,launch):
    return ['sbatch','--parsable','--job-name=evrel_solver_eff_diag','--partition=tigris',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--ntasks-per-node=1',
        '--gres=gpu:gh200:1','--cpus-per-task=12','--mem=128G','--time=30','--export=ALL',
        '--no-requeue','--kill-on-invalid-dep=yes','--output='+str(output/'solver_eff_%j.out'),
        '--error='+str(output/'solver_eff_%j.err'),str(output/'worker.sh')]


def compiler_probe(P,output,env):
    toolchain=local('part_ev_relational_compiler_toolchain')
    configured=toolchain.environment(env)
    try:row=toolchain.probe(configured)
    except toolchain.ToolchainError as error:
        P.write_new(output/'preflight_compiler_failure.json',dict(error.report,before_submission=True))
        raise ValueError('Host compiler preflight failed before any scheduler call; '+str(error)) from error
    P.write_new(output/'preflight_compiler.json',dict(row,before_submission=True))
    return configured


def worker_text(campaign,output,launch):
    legacy=local('submit_part_ev_relational_gh_scaling_diagnostic')
    text=legacy.worker_text(campaign,output,launch,1)
    old=shlex.quote(str(output/'diagnose_part_ev_relational_gh_scaling.py'))
    new=shlex.quote(str(output/'diagnose_part_ev_relational_solver_efficiency.py'))
    if text.count(old)!=1:raise ValueError('Expected one exact diagnostic worker command')
    text=text.replace(old,new,1)
    lines=[
        'for eff_name in ${!TORCHINDUCTOR_@} ${!TORCHDYNAMO_@} ${!TRITON_@}; do unset "$eff_name"; done',
        'export TORCHINDUCTOR_CACHE_DIR='+shlex.quote(str(output/'compiler_cache/inductor')),
        'export TRITON_CACHE_DIR='+shlex.quote(str(output/'compiler_cache/triton')),
    ]
    for key,value in local('part_ev_relational_compiler_toolchain').paths().items():
        lines.append('export '+key+'='+shlex.quote(value))
    return text.replace('exec srun ', '\n'.join(lines)+'\nexec srun ')


def freeze(identity,output):
    legacy=local('submit_part_ev_relational_gh_scaling_diagnostic');P=legacy.policy()
    declaration=local('diagnose_part_ev_relational_solver_efficiency').DECLARATION
    output.mkdir(parents=True,exist_ok=False)
    for name in FILES:shutil.copyfile(ROOT/'scripts'/name,output/name)
    record=dict(schema=declaration['schema'],campaign=str(identity['campaign']),output=str(output),
        evidence_sha256=identity['evidence_sha256'],evidence_files_sha256=identity['evidence_files_sha256'],
        declaration=declaration,authorizes_training=False,production_submission=False,
        diagnostic_sources_sha256={name:P.sha(output/name) for name in FILES},request=request(output,identity['launch']))
    P.write_new(output/'request.json',record)
    legacy.write_lf(output/'worker.sh',worker_text(identity['campaign'],output,identity['launch']))
    names=[*FILES,'request.json','worker.sh']
    legacy.write_lf(output/'diagnostic.sha256',''.join(P.sha(output/name)+'  '+name+'\n' for name in names))
    return record


def preflight(identity,output):
    L=local('submit_part_ev_relational_gh_scaling_diagnostic');P=L.policy();launch=identity['launch']
    P.require(platform.system()=='Linux' and platform.machine()=='aarch64','Submit on Tigris aarch64')
    P.require(Path(launch['python']).resolve()==Path(L.TIGRIS_PYTHON).resolve(),'Existing archived interpreter required')
    P.require(shutil.disk_usage(output).free>=4*2**30+512*2**20,'Need unchanged reserve and diagnostic allowance')
    env=L.environment(launch,identity['source'])
    env=compiler_probe(P,output,env)
    partition=L.command(['scontrol','show','partition','tigris','-o'],env=env)
    fields=dict(x.split('=',1) for x in partition.split() if '=' in x)
    P.require(fields.get('PartitionName')=='tigris' and fields.get('State')=='UP','Tigris partition unavailable')
    L.command(['squeue','--me','-h','-o','%i|%j|%T'],env=env)
    observed=runtime_probe(L,P,identity,output,env)
    modules=observed.get('compiler_modules',{})
    valid=(observed.get('environment')==identity['spec']['environment'] and observed.get('cuda') is not None
        and set(modules)=={'compile_fx','backend_registry'} and all(value is True for value in modules.values()))
    P.write_new(output/'preflight_runtime.json',dict(passed=valid,authorizes_training=False,before_submission=True,
        evidence_sha256=identity['evidence_sha256'],compiler_modules=modules,
        observed_environment_sha256=P.digest(observed.get('environment')),cuda=observed.get('cuda'),
        actual_compiler_imports='required_in_allocated_worker_before_numerical_qualification'))
    P.require(valid,'Existing compiler package/runtime compatibility failed; never install dependencies')
    args=request(output,launch);L.command([args[0],'--test-only',*args[1:]],env=env)
    P.require(P.authenticate(identity['campaign'])['evidence_sha256']==identity['evidence_sha256'],'Archive changed during preflight')
    return env


def queue(identity,output):
    L=local('submit_part_ev_relational_gh_scaling_diagnostic');P=L.policy()
    freeze(identity,output);env=preflight(identity,output);args=request(output,identity['launch'])
    P.write_new(output/'submission_intent.json',dict(status='unknown',request=args,
        evidence_sha256=identity['evidence_sha256'],authorizes_training=False))
    answer=L.command(args,env=env);match=re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?',answer)
    P.require(match is not None,'Unknown acknowledgement; inspect metadata/accounting, never blindly retry')
    row=dict(status='queued_diagnostic_only',job_id=match.group(1),request=args,authorizes_training=False,production_submission=False)
    P.write_new(output/'submission.json',row);return row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--submit',action='store_true');args=parser.parse_args(argv)
    L=local('submit_part_ev_relational_gh_scaling_diagnostic');P=L.policy()
    P.require(not any(p.is_symlink() for p in (args.campaign,*args.campaign.parents,args.output,*args.output.parents)),'Canonical paths required')
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve()
    P.require(campaign.parent==ROOT/'checkpoints/part_ev_relational_template','Original owned relational campaign required')
    P.require(output.is_relative_to(ROOT/'diagnostics') and output!=ROOT/'diagnostics' and not output.exists(),'Fresh owned output required; no blind retry')
    identity=P.authenticate(campaign);declaration=local('diagnose_part_ev_relational_solver_efficiency').DECLARATION
    print(json.dumps(dict(campaign=str(campaign),output=str(output),declaration=declaration,
        request=request(output,identity['launch']),evidence_sha256=identity['evidence_sha256'],authorizes_training=False),indent=2),flush=True)
    if args.submit:print(json.dumps(queue(identity,output),indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
