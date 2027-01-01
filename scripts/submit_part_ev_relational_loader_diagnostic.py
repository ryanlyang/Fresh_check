#!/usr/bin/env python3
"""Freeze one non-admitting loader diagnostic for the saved 300k relational run."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('_rel_loader_base',Path(__file__).with_name('part_ev_relational_prefix_policy.py'))
P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
FILES=('submit_part_ev_relational_loader_diagnostic.py','diagnose_part_ev_relational_loader.py',
       'part_ev_relational_prefix_policy.py')
DECL=dict(schema='relational_loader_exit_diagnostic_v1',authorizes_training=False,production_submission=False,
    model_updates=0,checkpoint_payloads_deserialized=False,independent_test_opened=False,
    world_size=2,gpu='a100',cpus=8,memory_gib=128,walltime_minutes=45,
    cycles=2,train_batches=276,validation_batches=2500,idle_seconds=30,observe_seconds=15,
    stack_interval_seconds=60,diagnostic_bytes=256*2**20,reserve_bytes=4*2**30,
    cleanup='exact_frozen_shutdown_loaders_with_scoped_exception_observer',
    late_observation='join_and_poll_only_after_exact_classification_never_turns_failure_into_pass',
    inputs='disposable_native_train_and_validation_streams_only',
    expected_step=300000,expected_checks=15,failed_job='22267877')


def authenticate(campaign):
    identity=P.authenticate(campaign);campaign=Path(identity['campaign'])
    plan=P.checked(campaign/'production.json');launch=identity['launch']
    P.require(plan.get('authorizes_training') is True and plan['schema']==launch['schema']
        and plan['launch_sha256']==launch['content_hash'] and plan['campaign_sha256']==identity['authority']['campaign_sha256']
        and plan['source_sha256']==launch['source_sha256'] and plan['science_sha256']==launch['science_sha256']
        and plan['benchmark_sha256']==P.sha(campaign/'benchmark.json'),'Production evidence identity changed')
    P.require(P.checked(campaign/'production/campaign.json')==plan,'Production campaign copy changed')
    tasks=plan['tasks'];P.require(len(tasks)==1 and tasks[0]['seed']==101 and tasks[0]['architecture']=='candidate','Original candidate required')
    name=tasks[0]['run_id'];P.require(re.fullmatch(r'[A-Z0-9_]+',name),'Canonical run name required')
    run=campaign/'production/runs'/name/'seed_101'
    failure=P.checked(run/'loader_failure.json');index=P.checked(run/'restart_index.json')
    P.require(failure.get('requires_review') is True and failure['production_sha256']==plan['content_hash']
        and 'Worker shutdown did not produce clean zero exits and a stopped pin thread' in failure['error'],
        'Recorded loader failure required; it must remain in place')
    P.require(not (run/'health_failure.json').exists() and not (run/'training_complete.json').exists(),
        'Do not diagnose this as an incomplete loader-only pause')
    P.require(index['campaign']==plan['content_hash'],'Checkpoint authority changed')
    paths=['production.json','production/campaign.json','benchmark.json',
        (run/'loader_failure.json').relative_to(campaign).as_posix(),
        (run/'restart_index.json').relative_to(campaign).as_posix()]
    for entry in (index['latest'],index['previous']):
        state=entry['state']
        P.require(state['step']==DECL['expected_step'] and state['validated_checks']==DECL['expected_checks']
            and state['phase']=='train' and len(state['checks'])==DECL['expected_checks'],'Original saved pause boundary required')
        P.require(re.fullmatch(r'restart/state_\d{8}\.pt',entry['file']),'Canonical checkpoint path required')
        payload=P.canonical(run/entry['file']);P.require(P.sha(payload)==entry['sha256'],'Checkpoint bytes changed')
        paths.append(payload.relative_to(campaign).as_posix())
        P.require(re.fullmatch(r'selected/check_\d{2}\.pt',state['best_file']),'Canonical selected path required')
        selected=P.canonical(run/state['best_file'])
        P.require(P.sha(selected)==state['best_checkpoint_sha256'],'Selected bytes changed')
        paths.append(selected.relative_to(campaign).as_posix())
        for i,ref in enumerate(state['checks'],1):
            P.require(ref['file']==f'validation/check_{i:02d}.json','Committed validation order changed')
            path=P.canonical(run/ref['file']);P.require(P.sha(path)==ref['sha256'],'Validation bytes changed')
            paths.append(path.relative_to(campaign).as_posix())
    jobs={}
    for path in sorted(campaign.glob('*_submissions.json')):
        rows=P.strict_json(path.read_text());P.require(isinstance(rows,list),'Submission journal changed')
        for row in rows:
            P.require(row.get('status')=='recorded' and re.fullmatch(r'[1-9][0-9]*',row.get('job','')),
                'Unknown job intent requires reconciliation before a diagnostic')
            jobs[row['job']]=row['phase']
        paths.append(path.name)
    P.require(jobs.get(DECL['failed_job'])=='train_000','Expected failed allocation not in the recorded chain')
    identity['artifacts_sha256']={n:P.sha(P.canonical(campaign/n)) for n in sorted(set(paths))}
    identity['authority']=dict(identity['authority'],production_sha256=plan['content_hash'],
        saved_artifacts_sha256=P.digest(identity['artifacts_sha256']),failed_job=DECL['failed_job'])
    identity.update(jobs=jobs,run=str(run),production=plan)
    return identity


def request(output,launch):
    return ['sbatch','--parsable','--job-name=evrel_loader_exit_diag','--partition=tier3',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--gres=gpu:a100:2',
        '--cpus-per-task=8','--mem=128G','--time=45','--signal=B:TERM@60','--no-requeue','--export=ALL',
        '--output='+str(output/'diagnostic_%j.out'),'--error='+str(output/'diagnostic_%j.err'),str(output/'worker.sh')]


def validate_bundle(output,identity):
    output=P.canonical(output);row=P.checked(output/'request.json')
    P.require(row['declaration']==DECL and row['authority']==identity['authority']
        and row['artifacts_sha256']==identity['artifacts_sha256'] and row['output']==str(output)
        and row['request']==request(output,identity['launch']),'Diagnostic request/authority changed')
    P.require(set(row['sources_sha256'])==set(FILES)|{'worker.sh'},'Diagnostic source closure changed')
    for name,digest in row['sources_sha256'].items():
        P.require(P.sha(P.canonical(output/name))==digest,'Diagnostic source changed: '+name)
    return row


def worker_text(output,identity):
    python=Path(identity['launch']['python']);q=shlex.quote
    argv=[str(python),'-B','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2',
        '--max_restarts=0',str(output/'diagnose_part_ev_relational_loader.py'),
        '--campaign',identity['campaign'],'--output',str(output)]
    return '\n'.join(['#!/usr/bin/env bash','set -euo pipefail','cd -- '+q(str(output)),
        'export PATH='+q(str(python.parent))+':"$PATH"',
        'export LD_LIBRARY_PATH='+q(str(python.parent.parent/'lib'))+'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}',
        'export PYTHONPATH='+q(identity['source']),
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1',
        'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME',
        'for rel_loader_var in ${!NCCL_@} ${!TORCH_NCCL_@} ${!TORCHINDUCTOR_@} ${!TORCHDYNAMO_@} ${!TRITON_@}; do unset "$rel_loader_var"; done',
        'sha256sum --quiet -c diagnostic.sha256',
        'trap \'echo "Diagnostic allocation TERM warning received" >&2\' TERM',
        shlex.join(argv)+' &','rel_loader_child=$!','set +e','while true; do',
        '  wait "$rel_loader_child"; rel_loader_code=$?',
        '  kill -0 "$rel_loader_child" 2>/dev/null || break','done','exit "$rel_loader_code"',''])


def freeze(output,identity):
    output.mkdir(parents=True,exist_ok=False)
    for name in FILES:shutil.copyfile(ROOT/'scripts'/name,output/name)
    (output/'worker.sh').write_text(worker_text(output,identity),encoding='utf-8',newline='\n')
    row=P.hashed(dict(declaration=DECL,authority=identity['authority'],output=str(output),
        artifacts_sha256=identity['artifacts_sha256'],request=request(output,identity['launch']),
        sources_sha256={n:P.sha(output/n) for n in (*FILES,'worker.sh')}))
    P.write(output/'request.json',row)
    (output/'diagnostic.sha256').write_text(''.join(P.sha(output/n)+'  '+n+'\n' for n in (*FILES,'worker.sh','request.json')),
        encoding='utf-8',newline='\n')
    return validate_bundle(output,identity)


def environment(identity):
    sys.path.insert(0,identity['source'])
    from part_ev_relational_compiled_sporc import submission as S
    P.require(Path(S.__file__).resolve().is_relative_to(Path(identity['source'])),'Live submission import forbidden')
    return S,S.environment(identity['launch']['python'],identity['source'])


def submit(output,identity,S,env):
    validate_bundle(output,identity);path=output/'submission.json'
    P.require(not path.exists(),'Existing or unknown diagnostic intent must not be retried')
    argv=request(output,identity['launch'])
    P.write(path,P.hashed(dict(status='unknown',request=argv,authorizes_training=False)))
    answer=S.command(argv,env=env)
    P.require(re.fullmatch(r'[1-9][0-9]*(?:;[A-Za-z0-9_.-]+)?',answer) is not None,
        'Unknown sbatch acknowledgement; intent retained, do not resubmit')
    row=P.hashed(dict(status='recorded',job_id=answer.split(';')[0],request=argv,authorizes_training=False))
    P.write(path,row);return row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('plan','submit'),default='plan')
    parser.add_argument('--campaign',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(argv);identity=authenticate(args.campaign);output=P.canonical(args.output,exists=False)
    P.require(output.is_relative_to((ROOT/'diagnostics').resolve()) and output!=ROOT/'diagnostics'
        and not output.is_relative_to(Path(identity['campaign'])),'Use a separate diagnostics output')
    P.require(not output.exists(),'Fresh diagnostic output required; existing evidence must be preserved')
    print(json.dumps(dict(declaration=DECL,authority=identity['authority'],request=request(output,identity['launch']),
        output=str(output)),indent=2),flush=True)
    if args.mode=='plan':return 0
    P.require(platform.system()=='Linux' and platform.machine()=='x86_64','Submit on sporcsubmit')
    P.require(shutil.disk_usage(ROOT).free>=DECL['reserve_bytes']+DECL['diagnostic_bytes'],'Diagnostic storage reserve insufficient')
    for name in FILES:
        subprocess.check_output(['git','-C',str(ROOT),'ls-files','--error-unmatch','--','scripts/'+name],text=True)
        status=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--untracked-files=all','--','scripts/'+name],text=True)
        P.require(not status.strip(),'Commit/push/pull the diagnostic helper: '+name)
    S,env=environment(identity)
    states=S.job_states(set(identity['jobs']))
    P.require(set(states)==set(identity['jobs']) and all(v in S.TERMINAL for v in states.values()),
        'All old campaign jobs must be accounted for and terminal')
    probe='''import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from part_ev_relational_compiled_sporc import protocol as P
P.load(Path(sys.argv[2]),worker=True)
print("Archived source/environment/preparation metadata verified; no event payloads read")
'''
    print(subprocess.check_output([identity['launch']['python'],'-B','-c',probe,identity['source'],identity['campaign']],
        env=env,text=True,timeout=300),flush=True)
    freeze(output,identity);S.preflight(output,identity['launch'],[request(output,identity['launch'])])
    P.require(authenticate(args.campaign)['authority']==identity['authority'],'Saved campaign changed during preflight')
    print(json.dumps(submit(output,identity,S,env),indent=2),flush=True)
    print('Diagnostic only. Production and its loader_failure.json remain unchanged.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
