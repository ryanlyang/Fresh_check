#!/usr/bin/env python3
"""Observe exact frozen loader cleanup after a disposable validation-only pause."""
import argparse
from copy import deepcopy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time


def policy():
    spec=importlib.util.spec_from_file_location('_rel_loader_policy',
        Path(__file__).with_name('submit_part_ev_relational_loader_diagnostic.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class Fingerprinted:
    def __init__(self,iterator,fingerprint,milestones):
        self.iterator=iterator;self.fingerprint=fingerprint;self.milestones=set(milestones);self.consumed=0;self.hashes={}
    def __iter__(self):return self
    def __next__(self):
        value=next(self.iterator);self.consumed+=1
        if self.consumed in self.milestones:self.hashes[str(self.consumed)]=self.fingerprint(value)
        return value


def failure_locals(error,original):
    """Retain the original check's own rows; do not poll before it classifies."""
    tb=error.__traceback__;result={}
    while tb is not None:
        if tb.tb_frame.f_code is original.__code__:
            result={k:deepcopy(tb.tb_frame.f_locals[k]) for k in ('rows','pin_alive','retirement') if k in tb.tb_frame.f_locals}
        tb=tb.tb_next
    return result


def observe_after(groups,seconds):
    """Wait/reap only; never terminate, change a flag, or reclassify the check."""
    start=time.monotonic();rows=[]
    while True:
        rows=[dict(split=split,workers=[dict(pid=w.pid,alive=w.is_alive(),exitcode=w.exitcode) for w in workers],
            pin_thread_alive=False if pin is None else pin.is_alive()) for split,workers,pin in groups]
        pending=any(r['pin_thread_alive'] or any(w['alive'] or w['exitcode'] is None for w in r['workers']) for r in rows)
        remaining=seconds-(time.monotonic()-start)
        if not pending or remaining<=0:break
        # No signal or queue operation is issued. A late clean exit is evidence
        # about the failure, never permission to accept the failed exact check.
        time.sleep(min(.1,remaining))
    return dict(seconds=time.monotonic()-start,rows=rows,
        all_clean=all(not r['pin_thread_alive'] and all(not w['alive'] and w['exitcode']==0 for w in r['workers']) for r in rows))


def close_observed(L,loaders,R,world,*,observe_seconds):
    original=L.shutdown_loader;rows=[];groups=[];error=None;proof=None
    def observed(loader):
        if threading.current_thread() is not threading.main_thread():raise ValueError('Diagnostic shutdown must run on main')
        split=next(k for k,v in loaders.items() if v is loader)
        iterator=getattr(loader,'_iterator',None)
        groups.append((split,list(getattr(iterator,'_workers',())),getattr(iterator,'_pin_memory_thread',None)))
        try:
            result=original(loader)
        except Exception as failure:
            rows.append(dict(split=split,passed=False,error=type(failure).__name__+': '+str(failure),
                exact_failure_locals=failure_locals(failure,original)))
            raise
        else:
            rows.append(dict(split=split,passed=True,proof=result));return result
    # Only observe returned/raised evidence. The original retirement, native
    # release, bounds, exception propagation and coordinated close all run.
    L.shutdown_loader=observed
    try:
        try:proof=L.shutdown_loaders(loaders,R,world)
        except Exception as failure:error=type(failure).__name__+': '+str(failure)
    finally:L.shutdown_loader=original
    after=observe_after(groups,observe_seconds)
    return dict(exact_cleanup_passed=error is None,exact_error=error,exact_local_rows=rows,
        exact_group=proof,post_check_observation=after,original_function_restored=L.shutdown_loader is original)


def run_cycle(ctx,L,spec,device,rank,world,record,*,train_batches=276,validation_batches=2500,idle_seconds=30,observe_seconds=15):
    import torch
    from part_ev_screen.data import batch_fingerprint
    R=ctx.runtime;loaders={};streams={};result={};work_error=None
    def create(split):
        opts=dict(rank=rank,world_size=world,workers=1) if split=='train' else dict(workers=2)
        loader,_=L.build_loader(split,spec['inventory'],256 if split=='train' else 512,seed=101,**opts)
        loaders[split]=loader;count=train_batches if split=='train' else validation_batches
        streams[split]=Fingerprinted(iter(loader),batch_fingerprint,(1,20,84,212,count))
        if (loader.batch_size!=(256 if split=='train' else 512) or loader.num_workers!=(1 if split=='train' else 2)
                or not loader.pin_memory or not loader.persistent_workers or loader.prefetch_factor!=2
                or loader.multiprocessing_context.get_start_method()!='spawn'):
            raise ValueError('Native production loader settings changed')
        if device.type=='cuda' and not hasattr(loader._iterator,'_pin_memory_thread'):
            raise ValueError('Missing actual A100 pin-memory thread')
    try:
        R.all_call(lambda:create('train'),world);R.root_call(lambda:create('val'),rank,world)
        record('loaders_started')
        R.replay(streams['train'],train_batches,device,rank,world)
        record('train_prefix_complete',batches=train_batches)
        # Production keeps prefetched train streams idle while root validates.
        R.replay(streams.get('val'),validation_batches,device,rank,world,root_only=True)
        record('validation_read_complete',batches=validation_batches)
        # Identical iteration counts keep rank collectives in the same order.
        for _ in range(idle_seconds*10):
            if R.stopping(device,world):raise TimeoutError('Diagnostic interrupted during idle observation')
            time.sleep(.1)
        result['streams']={s:dict(consumed=v.consumed,hashes=dict(v.hashes)) for s,v in streams.items()}
        record('before_exact_cleanup',streams=result['streams'],intended_stop_code=75)
    except Exception as error:work_error=type(error).__name__+': '+str(error)
    finally:
        logical={s:(v.consumed,dict(v.hashes)) for s,v in streams.items()}
        private={s:l.generator.get_state().clone() for s,l in loaders.items()}
        cpu_rng=torch.get_rng_state().clone()
        result['cleanup']=close_observed(L,loaders,R,world,observe_seconds=observe_seconds)
        result['logical_cursors_exact']=logical=={s:(v.consumed,v.hashes) for s,v in streams.items()}
        result['private_generators_exact']=all(torch.equal(private[s],l.generator.get_state()) for s,l in loaders.items())
        result['parent_torch_rng_exact']=torch.equal(cpu_rng,torch.get_rng_state())
        record('exact_cleanup_observed',**result['cleanup'])
    result['work_error']=work_error
    result['passed']=work_error is None and result['cleanup']['exact_cleanup_passed'] and result['cleanup']['post_check_observation']['all_clean'] and all(result[k] for k in
        ('logical_cursors_exact','private_generators_exact','parent_torch_rng_exact'))
    if result['passed']:L.validate_group(result['cleanup']['exact_group'],rank,cuda=device.type=='cuda')
    return result


def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--campaign',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
    args=a.parse_args(argv);S=policy();P=S.P;identity=S.authenticate(args.campaign);output=P.canonical(args.output)
    S.validate_bundle(output,identity);rank=int(os.environ['RANK']);job=os.environ['SLURM_JOB_ID']
    P.require(os.environ.get('WORLD_SIZE')=='2' and os.environ.get('LOCAL_RANK')==str(rank),'Exactly two same-node ranks required')
    P.require(int(os.environ.get('SLURM_CPUS_PER_TASK','0'))==8,'Original eight-CPU allocation required')
    rows=[];R=None
    with P.Trace(output,rank,job,identity['authority'],decl=S.DECL) as trace:
        try:
            with trace.stage('archived_source_and_environment'):
                sys.path.insert(0,identity['source'])
                from part_ev_relational_compiled_sporc.context import Context
                from part_ev_relational_compiled_sporc import protocol as archive,loaders as L
                launch=archive.load_launch(args.campaign,worker=True);spec=archive.load(args.campaign,worker=True)
                ctx=Context();R=ctx.runtime
            with trace.stage('cuda_nccl_setup'):
                actual_rank,world,device,gpu=R.setup(launch,training=True)
                P.require(actual_rank==rank and world==2 and gpu==identity['production']['runtime']['gpu'],'Actual admitted A100 identity changed')
                end=float(os.environ['SLURM_JOB_END_TIME'])
                R.DEADLINE=time.monotonic()+min(44*60,end-time.time()-60)
            all_passed=True
            for cycle in range(S.DECL['cycles']):
                with trace.stage('loader_cycle_'+str(cycle)):
                    row=run_cycle(ctx,L,spec,device,rank,world,
                        lambda stage,**extra:trace.record('observed',stage,cycle=cycle,**extra),
                        **{k:S.DECL[k] for k in ('train_batches','validation_batches','idle_seconds','observe_seconds')})
                    row['fresh_repeat_exact']=not rows or row.get('streams')==rows[0].get('streams')
                    row['passed']=row['passed'] and row['fresh_repeat_exact']
                    rows.append(row)
                    all_passed=R.agree(row['passed'],device,world)
                if not all_passed:break
            with trace.stage('saved_campaign_reauthentication'):
                P.require(S.authenticate(args.campaign)['authority']==identity['authority'],'Saved campaign changed during diagnostic')
                S.validate_bundle(output,identity)
            exact_passed=bool(rows) and all(r['cleanup']['exact_cleanup_passed'] for r in rows)
            result=P.hashed(dict(schema=S.DECL['schema'],authority=identity['authority'],declaration=S.DECL,
                diagnostic_complete=True,diagnostic_passed=all_passed,exact_cleanup_passed=exact_passed,authorizes_training=False,
                production_submission=False,model_updates=0,independent_test_opened=False,
                rank=rank,job_id=job,gpu=gpu,cycles=rows,request_sha256=P.sha(output/'request.json')))
            P.write(output/f'rank_{rank}_result.json',result)
            gathered=R.gather(result,world)
            if rank==0:
                report=P.hashed(dict(schema=S.DECL['schema'],diagnostic_complete=True,diagnostic_passed=all_passed,
                    exact_cleanup_passed=all(r['exact_cleanup_passed'] for r in gathered),
                    authorizes_training=False,production_submission=False,model_updates=0,
                    job_id=job,authority=identity['authority'],ranks=gathered))
                P.write(output/'report.json',report)
            return 0 if all_passed else 1
        except BaseException as error:
            P.write(output/f'rank_{rank}_failure.json',P.hashed(dict(schema=S.DECL['schema'],diagnostic_complete=False,
                authorizes_training=False,production_submission=False,model_updates=0,rank=rank,job_id=job,
                authority=identity['authority'],cycles=rows,error=type(error).__name__+': '+str(error)[:8192])))
            raise
        finally:
            if 'torch.distributed' in sys.modules:
                dist=sys.modules['torch.distributed']
                if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':raise SystemExit(main())
