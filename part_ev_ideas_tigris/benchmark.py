"""Paired disposable GPU admission; never produces production checkpoints."""
import gc
import math
from pathlib import Path
import time
import numpy as np
import torch
from part_ev_fullscale.data import build_loader, shutdown_loader
from part_ev_fullscale.checkpoint import atomic_torch_save, capture_rank_state, restore_rank_state
from part_ev_screen.data import batch_fingerprint
from part_ev_screen.precision import model_precision


from types import SimpleNamespace


def create(ctx):
    P,R,V,S,D=ctx.protocol,ctx.runtime,ctx.verification,ctx.restart,ctx.diagnostics
    POLICY,COUNTS,PARITY=ctx.config.POLICY,ctx.config.COUNTS,ctx.config.PARITY
    validate=ctx.engine.validate
    audit_precision=ctx.precision.audit_precision
    from part_ev_depth_routing.metrics import classification_metrics

    def stream_replay(spec,launch,rank,world,device):
        resources=launch['resources'];loaders=[]
        # Iterator construction/replay must not advance the model's global RNG.
        # Real loaders have their own deterministic generators; still restore the
        # complete rank RNG explicitly, as the production recovery path does.
        from torch import nn
        rng_owner=nn.Identity()
        rng=capture_rank_state(rng_owner)
        def create(split):
            root=split=='val'
            loader,_=build_loader(split,spec['inventory'],512 if root else resources['local_batch'],
                rank=0 if root else rank,world_size=1 if root else world,
                workers=2 if root else resources['workers'],seed=101)
            loaders.append(loader);return iter(loader)
        records={}
        try:
            for split in ('train','val'):
                def check():
                    a=create(split)
                    fingerprints=[batch_fingerprint(next(a)) for _ in range(3)]
                    shutdown_loader(loaders.pop())
                    b=create(split)
                    for _ in range(2):next(b)
                    actual=batch_fingerprint(next(b));shutdown_loader(loaders.pop())
                    if actual!=fingerprints[2]:raise ValueError('Real ROOT cursor replay differs')
                    return dict(consumed_batches=2,next_sha256=actual,passed=True)
                records[split]=R.root_call(check,rank,world) if split=='val' else R.all_call(check,world)
            restore_rank_state(rng_owner,rng)
            S.compare(capture_rank_state(rng_owner),rng,exact=True)
            return dict(passed=True,rank=rank,streams=records,real_stream=True,model_updates=0,rng_restored=True)
        finally:
            for loader in loaders:shutdown_loader(loader)
            restore_rank_state(rng_owner,rng)


    def measure(base,model,opt,scaler,supplier,device,rank,world,*,warmup,steps,window=1000):
        rows=[];skips=0;precision=None;attempts=[];warmup_history=[]
        warmup_initial_lookahead=opt.step_counter;warmup_initial_scale=scaler.get_scale()
        warmup_initial_parameters=R.parameter_digest(base)
        for i in range(warmup+steps):
            if R.stopping(device,world):raise TimeoutError('Benchmark deadline/stop before complete evidence')
            values,y=supplier(i)
            if not R.agree(len(y)==512//world,device,world):
                raise ValueError('Timed training requires global 512 / local 256 on each rank')
            result=R.step(base,model,opt,scaler,values,y,i,world,audit=i==0)
            if i<warmup:warmup_history.append(dict(attempt=i+1,**{k:v for k,v in result.items() if k!='precision'}))
            if i==0:precision=result['precision']
            if i+1==warmup:
                R.synchronize(device,world)
                initial_lookahead=opt.step_counter;initial_scale=scaler.get_scale();initial_parameters=R.parameter_digest(base)
                start=window_start=time.monotonic()
            if i>=warmup:
                attempts.append(dict(attempt=i+1-warmup,**{k:v for k,v in result.items() if k!='precision'}))
                skips+=result['skipped']
                completed=i+1-warmup
                if completed%window==0 or completed==steps:
                    R.synchronize(device,world);now=time.monotonic()
                    rows.append(dict(steps=min(window,steps-(len(rows)*window)),seconds=now-window_start,
                        host=D.memory()));window_start=time.monotonic()
        R.synchronize(device,world);seconds=time.monotonic()-start
        record=dict(rank=rank,windows=rows,seconds=seconds,skips=skips,precision=precision,
            parameters_sha256=R.parameter_digest(base),scale=scaler.get_scale(),lookahead=opt.step_counter,
            attempts=attempts,initial_lookahead=initial_lookahead,initial_scale=initial_scale,
            initial_parameters_sha256=initial_parameters,warmup_history=warmup_history,
            warmup_initial_lookahead=warmup_initial_lookahead,warmup_initial_scale=warmup_initial_scale,
            warmup_initial_parameters_sha256=warmup_initial_parameters)
        ranks=R.gather(record,world)
        return dict(measured_steps=steps,ranks=ranks,seconds=max(r['seconds'] for r in ranks),
                    skips=skips,global_batch=512,jets_per_second=512*steps/max(r['seconds'] for r in ranks))


    def inference(base,device):
        results={};base.eval()
        with torch.no_grad(),model_precision(base,device,training=False):
            for name,batch,warm,steps in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]:
                values,_=R.tensors(R.fixed_batch(batch,128),device)
                for _ in range(warm):base(*values)
                R.synchronize(device);start=time.monotonic()
                with audit_precision(base,expected_dtype=torch.float32) as precision:
                    for _ in range(steps):
                        output=base(*values)
                        if not torch.isfinite(output).all():raise ValueError('Nonfinite inference')
                R.synchronize(device)
                results[name]=dict(batch=batch,particles=128,steps=steps,seconds=time.monotonic()-start,precision=precision)
        return results


    def checkpoints(base,opt,scaler,output,arm,device,rank,world):
        directory=Path(output)/'probes'/arm
        R.synchronize(device,world);start=time.monotonic()
        packed=S.pack_snapshot(base,opt,scaler,world)
        state=S.rank_snapshot(packed,rank)
        def measure_io():
            # Timer began before actual transfer/replica verification/rank-state gather.
            atomic_torch_save(packed,directory/'io_restart.pt');restart=time.monotonic()-start
            loading=time.monotonic();saved=S.trusted_load(directory/'io_restart.pt')
            other,_,other_opt,other_scaler=R.fresh(arm,device,1,trim=False,training_world=1)
            saved=S.rank_snapshot(saved,0)
            S.load(saved,other,other_opt,other_scaler);R.synchronize(device);load=time.monotonic()-loading
            S.compare(saved,state,exact=True)
            writing=time.monotonic();atomic_torch_save(dict(model=S.cpu_copy(base.state_dict())),directory/'io_weights.pt')
            weights=time.monotonic()-writing
            other.load_state_dict(S.trusted_load(directory/'io_weights.pt')['model'],strict=True)
            values,_=R.tensors(R.fixed_batch(2,17),device)
            with torch.no_grad(),model_precision(base,device,training=False),model_precision(other,device,training=False):
                base.eval();other.eval()
                torch.testing.assert_close(base(*values),other(*values),rtol=1e-5,atol=1e-6)
            restore_rank_state(base,state['rng'])
            return dict(restart_seconds=restart,load_seconds=load,weights_seconds=weights,
                exact_complete_roundtrip=True,strict_whole_candidate_reload=True,
                restart_sha256=P.sha(directory/'io_restart.pt'),weights_sha256=P.sha(directory/'io_weights.pt'))
        result=R.root_call(measure_io,rank,world)
        # Root-only construction/load may reseed visible generators; restore every rank.
        restore_rank_state(base,state['rng'])
        return result


    def prediction_probe(base,spec,output,arm,device):
        """Time the actual finite-file evaluator, then its atomic prediction I/O."""
        from scripts.run_part_ev_screen import atomic_npz
        from part_ev_screen.data import finite_validation_loader
        from itertools import chain
        directory=Path(output)/'probes'/arm
        directory.mkdir(parents=True,exist_ok=True)
        record=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])[0]
        start=time.monotonic();iterator=iter(finite_validation_loader(spec['inventory'],record))
        first=next(iterator);startup=time.monotonic()-start
        scores=[];truths=[];base.eval()
        with torch.no_grad(),model_precision(base,device,training=False):
            for batch in chain((first,),iterator):
                if R.stopped():raise TimeoutError('Finite validation probe stopped')
                xs,y=R.tensors(batch,device);pred=base(*xs).float()
                if not pred.isfinite().all() or pred.shape!=(len(y),10) or not 0<len(y)<=512:
                    raise ValueError('Malformed/nonfinite finite-reader prediction')
                scores.append(pred.cpu().numpy());truths.append(y.cpu().numpy())
        logits=np.concatenate(scores);labels=np.concatenate(truths)
        processing=time.monotonic()-start
        if len(labels)!=100000 or record['num_entries']!=100000:
            raise ValueError('Finite file probe must cover all 100k events')
        path=directory/'io_predictions.npz'
        start=time.monotonic();atomic_npz(path,logits=logits,labels=labels);write=time.monotonic()-start
        start=time.monotonic()
        with np.load(path,allow_pickle=False) as saved:
            if not np.array_equal(saved['logits'],logits) or not np.array_equal(saved['labels'],labels):
                raise ValueError('Prediction I/O roundtrip failed')
        read=time.monotonic()-start
        return dict(events=100000,write_seconds=write,read_seconds=read,sha256=P.sha(path),verified=True,
            reader='native_finite_file_workers0',file=record,first_fetch_seconds=startup,
            processing_seconds=processing,model_precision='torch.float32')


    def run_arm(output,spec,launch,arm,device,rank,world):
        checks={}
        checks['initial_identity']=R.all_call(lambda:V.initial_identity(device,rank,world),world)
        checks['initial_amp_identity']=R.all_call(lambda:V.initial_identity(device,rank,world,amp=True),world)
        diagnostic=Path(output)/'active_probes'/arm
        checks['active_fp32']=R.all_call(lambda:V.active_parity(arm,device,rank,world,
            diagnostic_directory=diagnostic/'fp32'),world)
        checks['active_amp']=R.all_call(lambda:V.active_parity(arm,device,rank,world,amp=True,
            diagnostic_directory=diagnostic/'amp'),world)
        checks['rejection']=R.all_call(lambda:V.rejection(arm,device,rank,world),world)
        checks['single_device']=V.single_device(arm,device)
        if arm=='candidate':checks['components']=V.components(device)
        base,model,opt,scaler,learning=V.learning(arm,device,rank,world)
        checks['learning']=learning
        restart=S.probe(base,model,opt,scaler,device,rank,world,Path(output)/'probes'/arm)
        # Disposable probes do not contaminate measured initialization/data/RNG.
        del base,model,opt,scaler;gc.collect();torch.cuda.empty_cache()
        base,model,opt,scaler=R.fresh(arm,device,world)
        resources=launch['resources'];loader=None;val_loader=None
        try:
            start=time.monotonic()
            loader,_=R.all_call(lambda:build_loader('train',spec['inventory'],resources['local_batch'],
                rank=rank,world_size=world,workers=resources['workers'],seed=101),world)
            iterator=iter(loader)
            first=R.all_call(lambda:next(iterator),world);cold=time.monotonic()-start
            first_hash=batch_fingerprint(first)
            R.seed_everything(101+rank);torch.cuda.reset_peak_memory_stats(device)
            def supplier(i):return R.tensors(first if i==0 else R.all_call(lambda:next(iterator),world),device)
            stream=measure(base,model,opt,scaler,supplier,device,rank,world,
                warmup=POLICY['warmup'],steps=POLICY['measured'])
            shutdown_loader(loader);loader=None
            for module in base.modules():
                if type(module).__name__=='SequenceTrimmer':module.enabled=False
            values,y=R.tensors(R.split_batch(R.fixed_batch(),rank,world),device)
            fixed=measure(base,model,opt,scaler,lambda _:(values,y),device,rank,world,warmup=10,steps=40)
            base.mod.trimmer.enabled=True  # Stress must not change the native validation policy.
            def setup_validation():
                nonlocal val_loader
                val_loader,_=build_loader('val',spec['inventory'],512,workers=2,seed=101)
            R.root_call(setup_validation,rank,world)
            validation=validate(base,iter(val_loader) if rank==0 else None,device,rank,world,128000,audit=True)
            if validation is None:raise TimeoutError('Incomplete validation evidence')
            R.root_call(lambda:shutdown_loader(val_loader),rank,world);val_loader=None
            inf=R.root_call(lambda:inference(base,device),rank,world)
            io=checkpoints(base,opt,scaler,output,arm,device,rank,world)
            prediction=R.root_call(lambda:prediction_probe(base,spec,output,arm,device),rank,world)
            def metric_cost():
                # Synthetic cost only, no accuracy result or persistent event cache.
                rng=np.random.default_rng(711)
                chunks=[rng.standard_normal((100000,10),dtype=np.float32) for _ in range(50)]
                ys=[np.arange(100000,dtype=np.int64)%10 for _ in range(50)]
                start=time.monotonic();logits=np.concatenate(chunks);labels=np.concatenate(ys)
                merge=time.monotonic()-start
                del chunks,ys
                start=time.monotonic();metrics=classification_metrics(logits,labels,rejection=True)
                return dict(events=5000000,merge_seconds=merge,metric_seconds=time.monotonic()-start,
                    class_counts=np.bincount(labels,minlength=10).tolist(),
                    rejection_signals=sorted(metrics['qcd_rejection']))
            metric=R.root_call(metric_cost,rank,world)
            finite=R.agree(R.finite_state((base.state_dict(),opt.state_dict(),scaler.state_dict())),device,world)
            diagnostic=R.root_call(lambda:D.sample(base,device),rank,world)
            gpu=dict(rank=rank,peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device),host=D.memory())
            gpus=R.gather(gpu,world)
            check_rows=R.gather(dict(rank=rank,checks=checks,restart=restart),world)
            # Full-sized timing is complete before bounded profiler work.
            del base,model,opt,scaler;gc.collect();torch.cuda.empty_cache()
            profiles=R.all_call(lambda:D.profile(arm,device,rank,world),world)
            if R.stopping(device,world):raise TimeoutError('Benchmark deadline expired before complete arm admission')
            return dict(arm=arm,parameters=COUNTS[arm],stream=stream,fixed=fixed,
                first_batch_sha256=R.gather(first_hash,world),cold_fetch_seconds=max(R.gather(cold,world)),
                validation=validation,inference=inf,checkpoint=io,prediction_io=prediction,metric_5m=metric,finite_state=finite,gpus=gpus,
                correctness=check_rows,diagnostics=diagnostic,profiles=R.gather(dict(rank=rank,profiles=profiles),world))
        finally:
            if loader is not None:shutdown_loader(loader)
            if val_loader is not None:shutdown_loader(val_loader)


    def run(output,spec,launch,device,rank,world,gpu):
        output=Path(output)
        if (output/'benchmark.json').exists():raise FileExistsError('Evidence already exists; use a fresh campaign')
        R.DEADLINE=min(R.DEADLINE,time.monotonic()+POLICY['max_seconds'])
        error=None
        try:
            replay=R.gather(stream_replay(spec,launch,rank,world,device),world)
            models=[];raw={}
            for arm in COUNTS:
                measured=run_arm(output,spec,launch,arm,device,rank,world)
                R.root_call(lambda:P.write(output/'raw'/f'{arm}.json',P.hashed(measured)),rank,world)
                raw[arm]=R.root_call(lambda:P.sha(output/'raw'/f'{arm}.json'),rank,world)
                models.append(measured)
            if models[0]['first_batch_sha256']!=models[1]['first_batch_sha256']:
                raise ValueError('Paired streams do not start from identical rank batches')
            if R.stopping(device,world):raise TimeoutError('Benchmark deadline expired before paired admission')
            runtime=dict(platform=launch['platform'],resources=launch['resources'],gpu=gpu,
                global_batch=512,tf32=False,cudnn_benchmark=False,
                nccl_environment={k:v for k,v in __import__('os').environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))})
            row=P.hashed(dict(schema=P.SCHEMA,method=ctx.config.method,complete=True,campaign_sha256=spec['content_hash'],
                policy=POLICY,parity=PARITY,runtime=runtime,models=models,stream_replay=replay,
                authorizes_training=False,raw_sha256=raw,arm_order=list(COUNTS),
                filesystem_cache='Not flushed; second arm may benefit from earlier filesystem reads'))
            # Validate raw evidence before atomically publishing success.
            admission=ctx.evidence.validate
            admission(spec,row,launch)
            R.root_call(lambda:P.write(output/'benchmark.json',row),rank,world)
            return row
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'
            R.root_call(lambda:P.write(output/'benchmark_failure.json',P.hashed(dict(complete=False,error=error))),rank,world)
            raise

    exported=locals()
    return SimpleNamespace(**{n:exported[n] for n in ["stream_replay","measure","inference","checkpoints","prediction_probe","run_arm","run"]})
