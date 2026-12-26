#!/usr/bin/env python3
"""Plan/submit one non-admitting 30-minute two-A100 diagnostic."""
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


def policy():
    spec=importlib.util.spec_from_file_location('_rel_prefix_submit_policy',Path(__file__).with_name('part_ev_relational_prefix_policy.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


P=policy()


def request(output,launch,stage='prefix'):
    P.declaration(stage)
    names=dict(prefix='evrel_prefix_diag',compiler='evrel_compile_diag',partitioner='evrel_partition_diag')
    return ['sbatch','--parsable','--job-name='+names[stage],'--partition=tier3',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--gres=gpu:a100:2',
        '--cpus-per-task=8','--mem=128G','--time=30','--signal=B:TERM@60','--no-requeue','--export=ALL',
        '--output='+str(output/'prefix_%j.out'),'--error='+str(output/'prefix_%j.err'),str(output/'worker.sh')]


def environment(identity):
    # The archived submission implementation owns environment sanitization.
    sys.path.insert(0,identity['source'])
    from part_ev_relational_compiled_sporc import submission as S
    P.require(Path(S.__file__).resolve().is_relative_to(Path(identity['source'])),'Live submission import forbidden')
    return S.environment(identity['launch']['python'],identity['source'])


def worker_text(output,identity):
    q=shlex.quote;python=Path(identity['launch']['python'])
    argv=[str(python),'-B','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2',
        '--max_restarts=0',str(output/'diagnose_part_ev_relational_prefix.py'),'--campaign',identity['campaign'],'--output',str(output)]
    return '\n'.join(['#!/usr/bin/env bash','set -euo pipefail','cd -- '+q(str(output)),
        'export PATH='+q(str(python.parent))+':"$PATH"',
        'export LD_LIBRARY_PATH='+q(str(python.parent.parent/'lib'))+'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}',
        'export PYTHONPATH='+q(identity['source']),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1',
        'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME',
        'for rel_prefix_name in ${!NCCL_@} ${!TORCH_NCCL_@} ${!TORCHINDUCTOR_@} ${!TORCHDYNAMO_@} ${!TRITON_@}; do unset "$rel_prefix_name"; done',
        'sha256sum --quiet -c diagnostic.sha256',
        # Stack files need no teardown to preserve a hard-kill location. The
        # allocated warning records a shell message instead of terminating all
        # workers before their final diagnostic minute.
        'trap \'echo "Diagnostic allocation TERM warning received" >&2\' TERM',
        shlex.join(argv)+' &','rel_prefix_child=$!','set +e','while true; do',
        '  wait "$rel_prefix_child"; rel_prefix_code=$?',
        '  kill -0 "$rel_prefix_child" 2>/dev/null || break','done','exit "$rel_prefix_code"',''])


def freeze(output,identity,stage='prefix'):
    decl=P.declaration(stage)
    output.mkdir(parents=True,exist_ok=False)
    names=P.files(stage)
    for name in names:shutil.copyfile(ROOT/'scripts'/name,output/name)
    (output/'worker.sh').write_text(worker_text(output,identity),encoding='utf-8',newline='\n')
    row=P.hashed(dict(schema=decl['schema'],diagnostic_stage=stage,declaration=decl,output=str(output),
        authority=identity['authority'],authorizes_training=False,production_submission=False,
        sources_sha256={n:P.sha(output/n) for n in (*names,'worker.sh')},request=request(output,identity['launch'],stage)))
    P.write(output/'request.json',row)
    (output/'diagnostic.sha256').write_text(''.join(P.sha(output/n)+'  '+n+'\n' for n in (*names,'worker.sh','request.json')),encoding='utf-8',newline='\n')
    P.validate_bundle(output,identity);return row


def submit(output,identity,env,stage='prefix'):
    path=output/'submission.json'
    P.require(not path.exists(),'Diagnostic intent already exists; do not retry an uncertain submission')
    bound=P.validate_bundle(output,identity)
    P.require(bound.get('diagnostic_stage','prefix')==stage,'Submitted diagnostic stage differs from frozen request')
    argv=request(output,identity['launch'],stage)
    P.require(bound['request']==argv,'Submitted request differs from frozen diagnostic request')
    P.write(path,dict(status='unknown',request=argv,authorizes_training=False))
    answer=subprocess.check_output(argv,env=env,text=True).strip()
    P.require(re.fullmatch(r'[1-9][0-9]*(?:;[A-Za-z0-9_.-]+)?',answer) is not None,'Unknown sbatch acknowledgement; intent retained')
    row=dict(status='recorded',job_id=answer.split(';')[0],request=argv,authorizes_training=False)
    P.write(path,row);return row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('plan','submit'),default='plan')
    parser.add_argument('--stage',choices=('prefix','compiler','partitioner'),default='prefix')
    parser.add_argument('--campaign',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(argv);decl=P.declaration(args.stage);identity=P.authenticate(args.campaign);output=P.canonical(args.output,exists=False)
    P.require(output.is_relative_to((ROOT/'diagnostics').resolve()) and output!=ROOT/'diagnostics','Owned fresh diagnostic output required')
    P.require(not output.is_relative_to(Path(identity['campaign'])),'Diagnostic cannot write inside the archived campaign')
    P.require(not output.exists(),'Fresh output required; preserve previous diagnostic evidence')
    print(json.dumps(dict(declaration=decl,authority=identity['authority'],request=request(output,identity['launch'],args.stage),
        output=str(output),authorizes_training=False),indent=2),flush=True)
    if args.mode=='plan':return 0
    P.require(platform.system()=='Linux' and platform.machine()=='x86_64','Submit on sporcsubmit')
    P.require(Path(identity['launch']['python']).is_file(),'Recorded existing interpreter missing')
    P.require(shutil.disk_usage(ROOT).free>=decl['reserve_bytes']+decl['diagnostic_bytes'],'Diagnostic storage/reserve insufficient')
    # Relevant new helpers must be committed before freezing; old archived code
    # remains byte-identical and is neither copied nor rewritten.
    for name in P.files(args.stage):
        subprocess.check_output(['git','-C',str(ROOT),'ls-files','--error-unmatch','--','scripts/'+name],text=True)
        status=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--untracked-files=all','--','scripts/'+name],text=True)
        P.require(not status.strip(),'Commit/push/pull diagnostic helper before submission: '+name)
    env=environment(identity)
    probe='''import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from part_ev_relational_compiled_sporc import protocol as P
P.load(Path(sys.argv[2]),worker=True)
print("Archived source/environment/preparation metadata verified; no event payloads read")
if sys.argv[3]=='partitioner':
    import importlib.util,json
    spec=importlib.util.spec_from_file_location('_rel_partition_preflight',sys.argv[4])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    print(json.dumps(module.attest(),sort_keys=True))
'''
    print(subprocess.check_output([identity['launch']['python'],'-B','-c',probe,identity['source'],identity['campaign'],
        args.stage,str(ROOT/'scripts/part_ev_relational_partitioner_fix.py')],env=env,text=True,timeout=300),flush=True)
    # The old submission preflight checks partition/account/QoS and test-only
    # feasibility of this exact fresh diagnostic request. Freeze precedes it so
    # the submitted script and manifest already exist for scheduler validation.
    freeze(output,identity,args.stage)
    sys.path.insert(0,identity['source'])
    from part_ev_relational_compiled_sporc import submission as S
    S.preflight(output,identity['launch'],[request(output,identity['launch'],args.stage)])
    print(json.dumps(submit(output,identity,env,args.stage),indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
