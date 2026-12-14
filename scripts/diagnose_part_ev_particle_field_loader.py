#!/usr/bin/env python3
"""Frozen real train/validation replay and worker teardown; no model training."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import threading
import time

MODES=('original','main_thread_close')
COUNTS=(20,64,128,64)


class FingerprintedIterator:
    def __init__(self,iterator,fingerprint):
        self.iterator=iterator;self.fingerprint=fingerprint;self.consumed=0;self.hashes={}
    def __iter__(self):return self
    def __next__(self):
        batch=next(self.iterator);self.consumed+=1
        if self.consumed in (1,20,84,212,276):self.hashes[str(self.consumed)]=self.fingerprint(batch)
        return batch


def worker_records(loader):
    iterator=getattr(loader,'_iterator',None)
    return list(getattr(iterator,'_workers',()))


def close_loader(R,loader,split,device,rank,world,mode,shutdown,record,*,role='replay'):
    """Change cleanup ownership only; do not suppress worker failures."""
    if mode not in MODES:raise ValueError('Unknown loader diagnostic mode')
    workers=worker_records(loader) if loader is not None else []
    pin_thread=getattr(getattr(loader,'_iterator',None),'_pin_memory_thread',None)
    before=[dict(pid=w.pid,alive=w.is_alive(),exitcode=w.exitcode) for w in workers]
    record(stage='shutdown_begin',split=split,role=role,workers=before,mode=mode)
    def close():
        if loader is not None:
            record(stage='shutdown_action',split=split,role=role,main_thread=threading.current_thread() is threading.main_thread())
            shutdown(loader)
    if split=='train' or mode=='main_thread_close':R.all_call(close,world)
    else:R.root_call(close,rank,world)
    after=[dict(pid=w.pid,alive=w.is_alive(),exitcode=w.exitcode) for w in workers]
    pin_alive=None if pin_thread is None else pin_thread.is_alive()
    record(stage='shutdown_returned',split=split,role=role,workers=after,mode=mode,pin_thread_alive=pin_alive)
    healthy=all(not w['alive'] and w['exitcode']==0 for w in after) and not pin_alive
    if not R.agree(healthy,device,world):raise ValueError('Worker shutdown did not produce clean zero exits')
    return dict(before=before,after=after,pin_thread_alive=pin_alive,clean=True)


def run_cycle(ctx,spec,device,rank,world,mode,record,*,counts=COUNTS,held=True):
    from part_ev_fullscale.data import build_loader,shutdown_loader
    from part_ev_screen.data import batch_fingerprint
    R=ctx.runtime;result={};retained={}
    def create(split,role='replay'):
        holders={}
        def make():
            opts=dict(rank=rank,world_size=world,workers=1) if split=='train' else dict(workers=2)
            loader,_=build_loader(split,spec['inventory'],256 if split=='train' else 512,seed=101,**opts)
            holders['loader']=loader
            holders['iterator']=FingerprintedIterator(iter(loader),batch_fingerprint)
            settings=dict(batch_size=loader.batch_size,workers=loader.num_workers,pin_memory=loader.pin_memory,
                persistent_workers=loader.persistent_workers,start_method=loader.multiprocessing_context.get_start_method())
            if (settings!=dict(batch_size=256 if split=='train' else 512,workers=1 if split=='train' else 2,
                    pin_memory=True,persistent_workers=True,start_method='spawn')
                    or len(worker_records(loader))!=settings['workers']
                    or device.type=='cuda' and not hasattr(loader._iterator,'_pin_memory_thread')):
                raise ValueError('Native loader settings or worker inventory differ')
            record(stage='loader_created',split=split,role=role,settings=settings,
                pin_thread_present=hasattr(loader._iterator,'_pin_memory_thread'))
        if split=='train':R.all_call(make,world)
        else:R.root_call(make,rank,world)
        return holders
    def private(loader):
        import hashlib
        return hashlib.sha256(loader.generator.get_state().numpy().tobytes()).hexdigest()
    try:
        # The original candidate's primary streams remain alive during replay
        # timing. Retain equivalent native streams, including main-thread train
        # iterator creation and its SIGCHLD-handler registration on Linux.
        if held:
            for split in ('train','val'):
                retained[split]=create(split,'retained')
                R.replay(retained[split].get('iterator'),2,device,rank,world,root_only=split=='val')
        for split in ('train','val'):
            holders=create(split);iterator=holders.get('iterator');loader=holders.get('loader')
            record(stage='replay_begin',split=split,counts=list(counts))
            windows=[]
            try:
                for index,count in enumerate(counts):
                    if index:R.synchronize(device,world)
                    start=time.monotonic();R.replay(iterator,count,device,rank,world,root_only=split=='val')
                    windows.append(dict(batches=count,seconds=max(R.gather(time.monotonic()-start,world))))
                    record(stage='replay_window_complete',split=split,window=windows[-1])
                result[split]=dict(consumed=0 if iterator is None else iterator.consumed,
                    hashes={} if iterator is None else iterator.hashes,
                    generator_sha256=None if loader is None else private(loader),windows=windows)
                record(stage='all_replay_windows_complete',split=split,stream=result[split])
            finally:
                cleanup=close_loader(R,loader,split,device,rank,world,mode,shutdown_loader,record)
            result[split]['cleanup']=cleanup
    finally:
        for split,holders in retained.items():
            # run_arm's outer cleanup already closes both primary loaders via
            # all_call. Only the replay validation close differs between modes.
            close_loader(R,holders.get('loader'),split,device,rank,world,'main_thread_close',shutdown_loader,record,role='retained')
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=MODES,required=True);args=p.parse_args(argv)
    campaign=args.campaign.resolve(strict=True);output=args.output.resolve(strict=True)
    sys.path.insert(0,str(campaign/'source'));package='part_ev_particle_field_sporc'
    P=importlib.import_module(package+'.protocol');launch=P.load_launch(campaign,worker=True)
    if P.runtime_environment()!=launch['environment']:raise ValueError('Frozen interpreter/environment differs')
    spec=P.load(campaign,worker=True);ctx=importlib.import_module(package+'.context').Context();R=ctx.runtime
    rank,world,device,gpu=R.setup(launch,training=True)
    path=output/f'rank_{rank}_events.jsonl'
    def record(**row):
        with path.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(rank=rank,**row),allow_nan=False)+'\n');stream.flush()
    try:
        if world!=2:raise ValueError('Two actual A100/NCCL ranks required')
        cycles=[]
        for index in range(2):
            record(stage='cycle_begin',cycle=index)
            row=run_cycle(ctx,spec,device,rank,world,args.mode,record);cycles.append(row)
            if index:
                for split in ('train','val'):
                    if any(row[split][k]!=cycles[0][split][k] for k in ('hashes','consumed','generator_sha256')):
                        raise ValueError('Fresh replay fingerprints or private generators differ')
            record(stage='cycle_complete',cycle=index)
        result=dict(schema='particle_field_loader_diagnostic_v1',rank=rank,world_size=world,mode=args.mode,
            clean=True,cycles=cycles,gpu=gpu,source_sha256=P.verify_snapshot(campaign),model_updates=0,
            train_val_payloads_opened=True,independent_test_opened=False,authorizes_training=False)
        with (output/f'rank_{rank}.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2,allow_nan=False)
        rows=R.gather(result,world)
        if rank==0:
            failed=P.checked(campaign/'benchmark.json')
            report=dict(schema=result['schema'],diagnostic_complete=True,mode=args.mode,all_cycles_clean=True,
                ranks=[r['rank'] for r in rows],source_sha256=result['source_sha256'],
                environment_sha256=P.digest(launch['environment']),cycles_per_rank=2,
                matches_failed_gpu=all(r['gpu']==failed['runtime']['gpu'] for r in rows),
                model_updates=0,train_val_payloads_opened=True,independent_test_opened=False,authorizes_training=False)
            with (output/'report.json').open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2,allow_nan=False)
            print(json.dumps(report,indent=2),flush=True)
        return 0
    except BaseException as exc:
        record(stage='diagnostic_failed',error=type(exc).__name__+': '+str(exc));raise
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':raise SystemExit(main())
