#!/usr/bin/env python3
"""Independent relational-template GH200 controller and two-rank worker."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=('inspect','prepare','benchmark','summary','review','dispatch','resume',
        'status','reconcile','repair','train','complete','evaluate','report'))
    p.add_argument('--output',type=Path);p.add_argument('--reviewed',action='store_true');p.add_argument('--use-previous',action='store_true')
    p.add_argument('--journal');p.add_argument('--intent-phase');p.add_argument('--job')
    a=p.parse_args(argv)
    if a.phase!='inspect' and a.output is None:p.error('--output required')
    return a

def main(a):
    if a.phase in ('benchmark','train','evaluate'):
        rank=int(os.environ['SLURM_PROCID']);world=1 if a.phase=='evaluate' else 2
        if int(os.environ['SLURM_NTASKS'])!=world:raise ValueError('Actual Slurm task count differs')
        os.environ.update(RANK=str(rank),LOCAL_RANK='0',WORLD_SIZE=str(world),LOCAL_WORLD_SIZE='1')
        from part_ev_relational_template_gh200.execution import configure
        configure(a.output,rank,world)
    from part_ev_relational_template_gh200.context import context
    from part_ev_relational_template_gh200 import protocol as P,submission as S,direct as D
    if a.phase=='inspect':
        if platform.system()!='Linux' or platform.machine()!='aarch64':raise ValueError('Inspect on GH200 aarch64')
        print(json.dumps(P.runtime_environment()));return 0
    ctx=context();launch=P.load_launch(a.output,worker=True)
    if D.enabled(launch) and a.phase in ('benchmark','summary'):raise ValueError('Direct output has no benchmark/summary phase')
    if a.phase=='prepare':P.prepare(a.output);return 0
    if a.phase in ('summary','review'):
        row=P.review(a.output)
        if a.phase=='summary':P.write(a.output/'summary.json',P.hashed(row))
        print(json.dumps(row,indent=2))
        return (0 if row.get('preparation_verified') else 1) if D.enabled(launch) else (0 if row['passed'] else 1)
    if a.phase=='status':
        from part_ev_relational_template_gh200.status import display
        print(json.dumps(display(a.output),indent=2));return 0
    if a.phase in ('dispatch','resume','reconcile','repair'):
        if a.phase!='dispatch' and not a.reviewed:raise ValueError('Reviewed recovery required')
        if a.phase=='dispatch':row=S.dispatch(a.output,reviewed=a.reviewed)
        elif a.phase=='resume':row=S.resume(a.output,use_previous=a.use_previous)
        elif a.phase=='repair':row=S.finish_pipeline(a.output,launch,reviewed=True)
        else:row=S.reconcile(a.output,a.journal,a.intent_phase,a.job)
        print(json.dumps(row,indent=2));return 0
    direct_train=D.enabled(launch) and a.phase=='train'
    spec=D.worker_request(P,a.output) if direct_train else P.load(a.output,worker=True) if a.phase=='benchmark' else P.load_production(a.output,worker=True)
    if a.phase=='complete':ctx.engine.audit_training(a.output,spec);return 0
    if a.phase=='report':ctx.engine.report(a.output,spec);return 0
    R=ctx.runtime;rank,world,device,gpu=R.setup(launch,training=a.phase!='evaluate')
    started=float(os.environ.get('EVRELATIONAL_GH200_STARTED_AT','nan'))
    R.ENTRY_SECONDS=time.time()-started
    if not 0<R.ENTRY_SECONDS<3600:raise ValueError('Missing actual launcher-to-worker startup measurement')
    R.ENTRY_SECONDS=max(R.gather(R.ENTRY_SECONDS,world))
    if 'SLURM_JOB_END_TIME' not in os.environ:raise ValueError('Actual allocation end time required')
    margin=max(900,spec.get('recommendation',{}).get('shutdown_margin_seconds',0))
    R.DEADLINE=time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-margin)
    try:
        if direct_train:
            observed=dict(platform='tigris',resources=ctx.config.RESOURCES,world_size=2,global_batch=512,local_batch=256,gpu=gpu,
                tf32=False,cudnn_benchmark=False,nccl_environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))})
            def bind():
                D.authenticate_worker(S,a.output,launch,spec)
                plan=D.bind_runtime(S,a.output,spec,observed)
                return plan,D.verify_origin(P,S.journal,a.output,plan,a.phase)
            spec,direct_limit=R.root_call(bind,rank,world)
        from part_ev_relational_template_gh200.execution import Session
        with Session(a.output) as execution:
            ctx.execution=execution
            if a.phase=='benchmark':
                from part_ev_relational_template_gh200.benchmark import run
                run(a.output,spec,launch,device,rank,world,gpu)
            else:
                # Warm disposable compiler fixtures without changing production
                # parameters, counters, stream cursors or private generators.
                from part_ev_relational_template_gh200.verification import compiler_checks
                compiler_checks(ctx,spec,device,rank,world,execution,distributed=a.phase!='evaluate')
                execution.phase='production' if a.phase=='train' else 'evaluation'
                if a.phase=='evaluate':
                    if gpu!=spec['runtime']['gpu']:raise ValueError('Evaluation hardware/driver differs from admitted GH200 execution')
                    ctx.engine.evaluate(a.output,spec,device)
                else:
                    observed=dict(platform='tigris',resources=ctx.config.RESOURCES,world_size=2,global_batch=512,local_batch=256,gpu=gpu,
                        tf32=False,cudnn_benchmark=False,nccl_environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))})
                    if observed!=spec['runtime']:raise ValueError('GH200 hardware/driver/DDP execution differs from admission')
                    R.ATTEMPT_LIMIT=direct_limit if direct_train else S.enter_segment(a.output,spec,a.phase)
                    try:ctx.engine.train(a.output,spec,device,rank,world)
                    except SystemExit as error:
                        if error.code==75:
                            def stopped():
                                from part_ev_relational_template_gh200 import runtime as module
                                module.ATTEMPT_LIMIT=R.ATTEMPT_LIMIT;module.DEADLINE=R.DEADLINE
                                S.record_stop(a.output,spec,a.phase)
                            R.root_call(stopped,rank,world)
                        raise
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
    return 0

if __name__=='__main__':
    args=parse()
    if args.phase not in ('benchmark','train','evaluate') and not args.phase.startswith('train_'):os.environ['CUDA_VISIBLE_DEVICES']=''
    raise SystemExit(main(args))
