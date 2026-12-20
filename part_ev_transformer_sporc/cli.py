"""Explicit independent-port submit/controller entry points; no bypass mode."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]

def submit(package,argv=None):
    C=import_module(package+'.config');P=import_module(package+'.protocol');S=import_module(package+'.submission')
    parser=argparse.ArgumentParser(description='Independent two-A100 SPORC '+C.TITLE,allow_abbrev=False)
    parser.add_argument('--mode',required=True,choices=('plan','benchmark','pipeline','review','dispatch','resume','status','reconcile','repair'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=Path('/home/ryreu/atlas/datasets/JetClass'))
    parser.add_argument('--python');parser.add_argument('--account',default='reu-aisocial');parser.add_argument('--qos')
    parser.add_argument('--max-train-hours',type=int);parser.add_argument('--max-evaluate-hours',type=int)
    parser.add_argument('--reviewed',action='store_true');parser.add_argument('--use-previous',action='store_true')
    parser.add_argument('--journal');parser.add_argument('--phase');parser.add_argument('--job')
    a=parser.parse_args(argv);a.output=a.output.resolve()
    if a.mode in ('benchmark','pipeline','dispatch','resume','reconcile','repair') and not a.reviewed:parser.error('Explicit --reviewed required for scheduling or recovery')
    if a.mode=='reconcile' and not all((a.journal,a.phase,a.job)):parser.error('Reconciliation requires journal, phase and job')
    if a.mode!='reconcile' and any((a.journal,a.phase,a.job)):parser.error('Intent arguments apply only to reconciliation')
    if a.use_previous and a.mode!='resume':parser.error('--use-previous requires reviewed resume')
    if any(v is not None and v<1 for v in (a.max_train_hours,a.max_evaluate_hours)):parser.error('Explicit resource ceilings must be positive')
    if not re.fullmatch('[A-Za-z0-9_.-]+',a.account) or a.qos is not None and not re.fullmatch('[A-Za-z0-9_.-]+',a.qos):parser.error('Invalid account/QoS')
    if a.mode in ('review','dispatch','resume','status','reconcile','repair'):
        if a.python or a.qos or a.max_train_hours or a.max_evaluate_hours:parser.error('Use the recorded frozen authority')
        saved=P.checked(a.output/'launch.json')
        if (saved['schema']!=C.SCHEMA or saved['platform']!='sporc' or saved['output']!=str(a.output)
                or a.output.parent!=Path(saved['repo'])/'checkpoints'/package
                or saved['source_sha256']!=P.verify_snapshot(a.output)
                or Path(saved['python']).resolve()!=Path(C.PLATFORM['python']).resolve()):raise ValueError('Frozen route identity changed')
        command=[saved['python'],'-B',a.output/'source/scripts'/('run_'+package+'.py'),'--phase',a.mode,'--output',a.output]
        if a.reviewed:command.append('--reviewed')
        if a.use_previous:command.append('--use-previous')
        if a.mode=='reconcile':command+=['--journal',a.journal,'--intent-phase',a.phase,'--job',a.job]
        print(S.command(command,env=S.environment(saved['python'],a.output/'source')));return
    if a.output.parent!=ROOT/'checkpoints'/package:raise ValueError('Use a fresh independent output under checkpoints/'+package)
    P.locked_data_config_sha256((ROOT/'particle_transformer/data/JetClass/JetClass_full.yaml').read_bytes())
    python=str(Path(a.python or C.PLATFORM['python']).resolve());env=None;qos=None
    if platform.system()=='Linux' and platform.machine()=='x86_64':
        if Path(python)!=Path(C.PLATFORM['python']).resolve():raise ValueError('Use the specified existing SPORC environment')
        env=json.loads(S.command([python,'-B',ROOT/'scripts'/('run_'+package+'.py'),'--phase','inspect'],env=S.environment(python,ROOT)))
        qos=S.resolve_qos(a.account,a.qos)
    launch=dict(schema=C.SCHEMA,science_sha256=C.science_hash(),repo=str(ROOT),output=str(a.output),
        platform='sporc',resources=C.PLATFORM,policy=C.POLICY,tasks=[C.TASK],python=python,environment=env,
        data=str(a.data.resolve()),account=a.account,qos=qos['qos'] if qos else a.qos,qos_preflight=qos,
        auto_production=a.mode=='pipeline',max_train_hours=a.max_train_hours,max_evaluate_hours=a.max_evaluate_hours,
        allocation_limit_hours=None,single_training_allocation=True,allow_segmented=False,max_continuations=0,
        storage_policy='owned_remaining_plus_reserve_v1',reservation_bytes=C.budget())
    preview=dict(port=package,architecture=C.SCIENCE,parameters=C.COUNTS,recipe=C.recipe(),
        phase_minutes=C.MINUTES,resources=C.PLATFORM,output=str(a.output),automatic_production=launch['auto_production'],
        full_candidate_trainings=1 if launch['auto_production'] else 0,extra_full_controls=0,
        dirty_relevant_source=S.dirty_relevant(ROOT),environment_checked=env is not None,
        prospective_required_gib=(C.budget()+C.POLICY['reserve_bytes'])/2**30,
        remote_admission='PENDING: two-A100 correctness, AMP, memory, complete restart and measured runtime',
        production_walltime='complete measured runtime times 1.30 plus measured shutdown reserve; live limits may reject; no arbitrary cap or automatic split')
    print(json.dumps(preview,indent=2))
    if a.mode=='plan':return
    if env is None:raise ValueError('Submit on Linux x86_64 SPORC using the recorded existing environment')
    phases=['prepare','benchmark','summary']+(['dispatch'] if launch['auto_production'] else [])
    launch['allocation_limit_hours']=S.allocation_limit(launch)
    with P.file_lock(ROOT/'checkpoints'/package/'.submission.lock',blocking=False):
        P.check_storage(launch)
        S.preflight(a.output,launch,[S.request(a.output,launch,phase,script=ROOT/'sbatch'/('run_'+package+'.sh')) for phase in phases])
        frozen=S.freeze(ROOT,a.output,launch)
        print(json.dumps(S.finish_pipeline(a.output,frozen),indent=2))

def worker(package,argv=None):
    P=import_module(package+'.protocol');S=import_module(package+'.submission');ctx=import_module(package+'.context').context()
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--phase',required=True,choices=('inspect','prepare','benchmark','summary','review','dispatch','resume','status','reconcile','repair','train','complete','evaluate','report'))
    parser.add_argument('--output',type=Path);parser.add_argument('--reviewed',action='store_true');parser.add_argument('--use-previous',action='store_true')
    parser.add_argument('--journal');parser.add_argument('--intent-phase');parser.add_argument('--job')
    a=parser.parse_args(argv)
    if a.phase=='inspect':
        if platform.system()!='Linux' or platform.machine()!='x86_64':raise ValueError('Inspect the actual SPORC environment')
        row=P.runtime_environment()
        import torch.distributed as dist
        if row['torch_cuda'] is None or not dist.is_nccl_available():raise ValueError('Existing environment needs CUDA PyTorch with NCCL; no environment is modified')
        print(json.dumps(row));return 0
    if a.output is None:parser.error('--output required')
    if a.phase not in ('benchmark','train','evaluate'):os.environ['CUDA_VISIBLE_DEVICES']=''
    launch=P.load_launch(a.output,worker=True)
    if a.phase=='prepare':P.prepare(a.output);return 0
    if a.phase in ('summary','review'):
        row=P.review(a.output)
        if a.phase=='summary':P.write(a.output/'summary.json',P.hashed(row))
        print(json.dumps(row,indent=2));return 0 if row['passed'] else 1
    if a.phase=='status':print(json.dumps(import_module(package+'.status').display(a.output),indent=2));return 0
    if a.phase in ('dispatch','resume','reconcile','repair'):
        if a.phase!='dispatch' and not a.reviewed:raise ValueError('Explicit reviewed recovery required')
        if a.phase=='dispatch':row=S.dispatch(a.output,reviewed=a.reviewed)
        elif a.phase=='resume':row=S.resume(a.output,use_previous=a.use_previous)
        elif a.phase=='repair':row=S.finish_pipeline(a.output,launch,reviewed=True)
        else:row=S.reconcile(a.output,a.journal,a.intent_phase,a.job)
        print(json.dumps(row,indent=2));return 0
    spec=P.load(a.output,worker=True) if a.phase=='benchmark' else P.load_production(a.output,worker=True)
    if a.phase=='complete':ctx.engine.audit_training(a.output,spec);return 0
    if a.phase=='report':ctx.engine.report(a.output,spec);return 0
    R=ctx.runtime;rank,world,device,gpu=R.setup(launch,training=a.phase!='evaluate')
    started=float(os.environ.get('EVTRANSFORMER_SPORC_STARTED_AT','nan'));R.ENTRY_SECONDS=time.time()-started
    if not 0<R.ENTRY_SECONDS<3600:raise ValueError('Actual launcher-to-worker cold startup required')
    R.ENTRY_SECONDS=max(R.gather(R.ENTRY_SECONDS,world))
    if 'SLURM_JOB_END_TIME' not in os.environ:raise ValueError('Actual allocation end time required')
    margin=max(900,spec.get('recommendation',{}).get('shutdown_margin_seconds',0))
    R.DEADLINE=time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-margin)
    try:
        if a.phase=='benchmark':import_module(package+'.benchmark').run(a.output,spec,launch,device,rank,world,gpu)
        elif a.phase=='evaluate':
            if gpu!=spec['runtime']['gpu']:raise ValueError('Evaluation GPU/driver identity changed')
            ctx.engine.evaluate(a.output,spec,device)
        else:
            observed=dict(platform='sporc',resources=ctx.config.RESOURCES,world_size=2,global_batch=512,local_batch=256,gpu=gpu,
                tf32=False,cudnn_benchmark=False,nccl_environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))})
            if observed!=spec['runtime']:raise ValueError('Production distributed environment differs from admission')
            R.ATTEMPT_LIMIT=S.enter_segment(a.output,spec,a.phase)
            try:ctx.engine.train(a.output,spec,device,rank,world)
            except SystemExit as error:
                if error.code==75:R.root_call(lambda:S.record_stop(a.output,spec,a.phase),rank,world)
                raise
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
    return 0
