#!/usr/bin/env python3
"""Preview/queue one paired solver-efficiency diagnostic; never production."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import re
import shlex
import shutil

ROOT=Path(__file__).resolve().parents[1]
FILES=('submit_part_ev_relational_solver_efficiency.py','diagnose_part_ev_relational_solver_efficiency.py',
    'part_ev_relational_solver_execution.py','submit_part_ev_relational_gh_scaling_diagnostic.py',
    'diagnose_part_ev_relational_gh_scaling.py','part_ev_relational_gh_scaling_policy.py')


def local(name):
    spec=importlib.util.spec_from_file_location('_solver_eff_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def request(output,launch):
    return ['sbatch','--parsable','--job-name=evrel_solver_eff_diag','--partition=tigris',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--ntasks-per-node=1',
        '--gres=gpu:gh200:1','--cpus-per-task=12','--mem=128G','--time=30','--export=ALL',
        '--no-requeue','--kill-on-invalid-dep=yes','--output='+str(output/'solver_eff_%j.out'),
        '--error='+str(output/'solver_eff_%j.err'),str(output/'worker.sh')]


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
    partition=L.command(['scontrol','show','partition','tigris','-o'],env=env)
    fields=dict(x.split('=',1) for x in partition.split() if '=' in x)
    P.require(fields.get('PartitionName')=='tigris' and fields.get('State')=='UP','Tigris partition unavailable')
    L.command(['squeue','--me','-h','-o','%i|%j|%T'],env=env)
    script=('import json,torch; from part_ev_relational_template.protocol import runtime_environment; '
        'from torch._inductor.compile_fx import compile_fx; from torch._dynamo.backends.registry import lookup_backend; '
        'print(json.dumps(dict(environment=runtime_environment(),cuda=torch.version.cuda,inductor=callable(lookup_backend("inductor")))))')
    observed=json.loads(L.command([launch['python'],'-B','-c',script],env=env))
    P.require(observed['environment']==identity['spec']['environment'] and observed['cuda'] is not None
        and observed['inductor'] is True,'Existing compiler/runtime compatibility failed; never install dependencies')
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
