"""Two-A100 evidence; total estimates are never truncated to allocation limits."""
from copy import deepcopy
from contextlib import nullcontext
import gc
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
from part_ev_fullscale.data import build_loader,shutdown_loader
from part_ev_screen.data import batch_fingerprint,finite_validation_loader
from part_ev_screen.precision import model_precision
from .population import count_scope,counts_from,empty_counts,add_counts,supported
from .retention import CheckpointStore
from .diagnostics import memory
from part_ev_frontier_sporc.memory_lifecycle import Trace,Phase
from part_ev_frontier_sporc.memory_policy import POLICY as MEMORY_POLICY


def create(ctx):
    cfg=ctx.config;P=ctx.protocol;R=ctx.runtime;S=ctx.restart;V=ctx.verification;E=ctx.engine

    def measure(base,model,opt,scaler,supplier,device,rank,world,*,warmup,steps,windows,audit=True):
        if sum(windows)!=steps:raise ValueError('Complete measured windows required')
        records=[];warm=[];rows=[];health=[];precision=None;window_index=0;count=0
        initial_scale=scaler.get_scale();initial_lookahead=opt.step_counter;first_hash=None;first_fetch=0.
        for i in range(warmup+steps):
            if R.stopping(device,world):raise TimeoutError('Incomplete benchmark after deadline/stop')
            if i==warmup:
                R.synchronize(device,world);start=window_start=time.monotonic();window_host=memory()
                start_scale=scaler.get_scale();start_counter=opt.step_counter
            fetched=time.monotonic();raw=supplier(i)
            if i==0:first_fetch=time.monotonic()-fetched;first_hash=batch_fingerprint(raw)
            xs,y=R.tensors(raw,device)
            if not R.agree(len(y)==256,device,world):raise ValueError('Exactly local 256/global 512 required')
            result=R.step(base,model,opt,scaler,xs,y,i,world,audit=audit and i==0)
            if i==0:precision=result['precision']
            if result['diagnostics']:health.append(dict(attempt=i+1,diagnostics=result['diagnostics']))
            record=dict(attempt=i+1,**{k:v for k,v in result.items() if k not in ('precision','diagnostics')})
            if i<warmup:warm.append(record)
            else:
                records.append(record);count+=1
                if count==windows[window_index]:
                    R.synchronize(device,world);seconds=time.monotonic()-window_start;host=memory()
                    cpu=max(0.,host['process_tree_cpu_seconds']-window_host['process_tree_cpu_seconds'])
                    rows.append(dict(steps=count,seconds=seconds,host=host,cpu_seconds_used=cpu,
                        allocated_after=torch.cuda.memory_allocated(device) if device.type=='cuda' else 0,
                        reserved_after=torch.cuda.memory_reserved(device) if device.type=='cuda' else 0))
                    if rank==0:R.log('benchmark_window',method=cfg.method,completed=len(records),seconds=seconds)
                    window_index+=1;count=0;window_start=time.monotonic();window_host=host
        R.synchronize(device,world)
        return dict(rank=rank,global_batch=512,local_batch=256,warmup=warmup,warmup_history=warm,
            initial_scale=initial_scale,initial_lookahead=initial_lookahead,measured_steps=steps,attempts=records,
            measured_initial_scale=start_scale,measured_initial_lookahead=start_counter,
            final_scale=scaler.get_scale(),final_lookahead=opt.step_counter,skips=sum(r['skipped'] for r in records),
            windows=rows,seconds=sum(r['seconds'] for r in rows),elapsed_seconds=time.monotonic()-start,
            precision=precision,first_batch_sha256=first_hash,first_fetch_seconds=first_fetch,health_samples=health)

    def stream_replay(spec,device,rank,world):
        loaders=[];result={}
        try:
            for split in ('train','val'):
                def check():
                    settings=dict(rank=rank,world_size=world,workers=1) if split=='train' else dict(workers=2)
                    batch=256 if split=='train' else 512
                    a,_=build_loader(split,spec['inventory'],batch,seed=101,**settings);loaders.append(a);first=iter(a)
                    hashes=[batch_fingerprint(next(first)) for _ in range(3)];gen=a.generator.get_state().clone()
                    shutdown_loader(loaders.pop())
                    b,_=build_loader(split,spec['inventory'],batch,seed=101,**settings);loaders.append(b);second=iter(b)
                    for _ in range(2):next(second)
                    observed=batch_fingerprint(next(second));S.compare(b.generator.get_state(),gen,exact=True)
                    shutdown_loader(loaders.pop())
                    if observed!=hashes[2]:raise ValueError('Distributed raw ROOT cursor replay differs')
                    return dict(passed=True,replayed=2,next_input_sha256=observed,reference_input_sha256=hashes[2],
                        private_generator_exact=True,batch=batch,workers=settings['workers'])
                result[split]=R.all_call(check,world) if split=='train' else R.root_call(check,rank,world)
            return dict(passed=True,rank=rank,world_size=world,real_root_stream=True,splits=result)
        finally:
            for loader in loaders:shutdown_loader(loader)

    def real_model_continuation(spec,output,device,rank,world):
        loaders=[];base=None;auth=dict(probe='actual_sporc_root_model_v1')
        state=E.initial_state()
        def fresh_loader():
            loader,_=build_loader('train',spec['inventory'],256,rank=rank,world_size=world,workers=1,seed=101)
            loaders.append(loader);return loader,iter(loader)
        def advance(base,model,opt,scaler,iterator,state,n):
            records=[]
            for _ in range(n):
                if R.stopping(device,world):raise TimeoutError('Incomplete actual ROOT continuation')
                raw=R.all_call(lambda:next(iterator),world);xs,y=R.tensors(raw,device)
                row=R.step(base,model,opt,scaler,xs,y,state['step'],world)
                state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=row['skipped']
                state['successful_updates']=state['step']-state['amp_skipped_steps']
                state['physical_train']=add_counts(state['physical_train'],row['physical_counts'])
                records.append(dict(input_sha256=batch_fingerprint(raw),**{k:row[k] for k in ('loss','skipped','scale','lookahead','learning_rate')}))
            return records
        try:
            base,model,opt,scaler=R.fresh('candidate',device,world)
            loader,iterator=R.all_call(fresh_loader,world);R.seed_everything(101+rank)
            advance(base,model,opt,scaler,iterator,state,3)
            private=dict(train=loader.generator.get_state(),val=torch.Generator().manual_seed(101).get_state())
            saved=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=world)
            path=Path(output)/'probes/actual_root_resume.pt';R.root_call(lambda:atomic_torch_save(saved,path),rank,world)
            disk=R.all_call(lambda:trusted_load(path),world)
            S.compare(disk,saved,exact=True)
            expected_updates=advance(base,model,opt,scaler,iterator,state,3)
            expected_private=dict(private,train=loader.generator.get_state().clone())
            expected=S.snapshot(base,opt,scaler,state,auth,loader_generators=expected_private,world=world)
            R.all_call(lambda:shutdown_loader(loaders.pop()),world);ctx.model.close(base)
            del base,model,opt,scaler;base=None;gc.collect()
            base,model,opt,scaler=R.fresh('candidate',device,world)
            saved=R.all_call(lambda:trusted_load(path),world)
            state=S.restore(saved,base,opt,scaler,auth,rank=rank,world=world)
            loader,iterator=R.all_call(fresh_loader,world);R.replay(iterator,3,device,rank,world)
            S.compare(loader.generator.get_state(),saved['rank_states'][rank]['loader_generators']['train'],exact=True)
            S.restore_rank(saved,base,rank)
            restored_private=dict(private,train=loader.generator.get_state().clone())
            S.exact_loaded(saved,base,opt,scaler,state,auth,restored_private,world)
            current_updates=advance(base,model,opt,scaler,iterator,state,3)
            current_private=dict(private,train=loader.generator.get_state().clone())
            current=S.snapshot(base,opt,scaler,state,auth,loader_generators=current_private,world=world)
            errors={};health_evidence=None
            if cfg.method=='covariance':
                health_evidence=S.compare_trajectory(current,expected,errors=errors)
                if world==2:
                    from .covariance_continuation import validate_proof
                    validate_proof(health_evidence)
            else:S.compare(current,expected,errors=errors)
            for actual,reference in zip(current_updates,expected_updates):
                if any(actual[k]!=reference[k] for k in ('input_sha256','skipped','scale','lookahead','learning_rate')):
                    raise ValueError('Actual rank ROOT/discrete continuation changed')
                if abs(actual['loss']-reference['loss'])>min(cfg.PARITY['loss_absolute'],cfg.PARITY['loss_atol']+cfg.PARITY['loss_rtol']*abs(reference['loss'])):
                    raise ValueError('Actual ROOT continuation loss bound')
            result=dict(passed=True,rank=rank,world_size=world,updates=3,replayed=3,full_state=True,exact_restore=True,
                private_generator_exact=True,first_input_sha256=current_updates[0]['input_sha256'],
                reference_input_sha256=expected_updates[0]['input_sha256'],**errors)
            if health_evidence is not None:result['trajectory_health']=health_evidence
            return result
        finally:
            for loader in loaders:shutdown_loader(loader)
            if base is not None:ctx.model.close(base)

    def fixed(kind,rank,world):
        if cfg.method in ('grammar','frames'):raw=ctx.source('stress').fixed(kind)
        else:raw=R.fixed_batch(512,128)
        return R.split_batch(raw,rank,world)

    def inference(base,device):
        # Same native fixtures, precision, batches, warmups and timed steps as
        # the original source. Distinct batch cases no longer share idle cache.
        native=ctx.source('runtime');base.eval();result={}
        with torch.no_grad(),model_precision(base,device,training=False):
            for name,batch,warm,steps in (('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)):
                with Phase('inference.'+name,base,device,scope='root_only') as mem:
                    values,truth=native.tensors(native.fixed_batch(batch,128),device)
                    for _ in range(warm):base(*values)
                    R.synchronize(device);start=time.monotonic()
                    with ctx.precision.audit_precision(base,expected_dtype=torch.float32) as trace:
                        for _ in range(steps):
                            if R.stopped():raise TimeoutError('Incomplete inference evidence')
                            if not bool(base(*values).isfinite().all()):raise ValueError('Nonfinite inference')
                    R.synchronize(device);seconds=time.monotonic()-start
                    del values,truth
                result[name]=dict(batch=batch,particles=128,warmup=warm,steps=steps,seconds=seconds,
                                  precision=trace,memory_phase=mem)
        return result

    def io_probe(base,opt,scaler,state,loaders,output,device,rank,world):
        directory=Path(output)/'probes/io';store=CheckpointStore(directory,'actual_ddp_io');auth=dict(probe='actual_ddp_io')
        val=R.root_call(lambda:loaders['val'].generator.get_state(),rank,world)
        private=dict(train=loaders['train'].generator.get_state(),val=val);writes=[]
        for _ in range(3):
            R.synchronize(device,world);start=time.monotonic()
            payload=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=world)
            def publish():P.check_storage(P.load_launch(output),production=True);return store.publish(payload)
            entry=R.root_call(publish,rank,world);R.synchronize(device,world);writes.append(max(R.gather(time.monotonic()-start,world)))
        start=time.monotonic();loaded=R.all_call(store.load,world)
        with torch.no_grad():next(base.parameters()).add_(1)
        S.restore(loaded,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
        S.exact_loaded(loaded,base,opt,scaler,state,auth,private,world);R.synchronize(device,world)
        load=max(R.gather(time.monotonic()-start,world))
        path=directory/'weights.pt';weight_samples=[]
        for _ in range(3):
            start=time.monotonic()
            R.root_call(lambda:atomic_torch_save(dict(model=S.cpu_copy(base.state_dict())),path),rank,world)
            R.synchronize(device,world);weight_samples.append(max(R.gather(time.monotonic()-start,world)))
        start=time.monotonic()
        weights=R.all_call(lambda:trusted_load(path),world);base.load_state_dict(weights['model'],strict=True)
        R.synchronize(device,world);weight_load=max(R.gather(time.monotonic()-start,world))
        return R.root_call(lambda:dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,
            restart_seconds=max(writes),restart_write_samples=writes,load_seconds=load,weights_seconds=max(weight_samples),
            weight_write_samples=weight_samples,weights_load_seconds=weight_load,
            restart_bytes=(directory/entry['file']).stat().st_size,weights_bytes=path.stat().st_size,
            restart_sha256=entry['sha256'],weights_sha256=P.sha(path)),rank,world)

    def finite_file(base,spec,output,device):
        record=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])[0]
        start=time.monotonic();scores=[];labels=[];physical=empty_counts();base.eval()
        with torch.no_grad(),model_precision(base,device,training=False):
            for batch in finite_validation_loader(spec['inventory'],record):
                if R.stopped():raise TimeoutError('Incomplete finite-file evidence')
                xs,y=R.tensors(batch,device);R.input_health(xs,device,1)
                with count_scope(ctx) as counts:pred=base(*xs).float()
                physical=add_counts(physical,counts_from(counts,len(y),candidate=base.study_architecture!='control'))
                if not bool(pred.isfinite().all()):raise ValueError('Nonfinite finite-file predictions')
                scores.append(pred.cpu().numpy());labels.append(y.cpu().numpy())
        processing=time.monotonic()-start;a,y=np.concatenate(scores),np.concatenate(labels)
        if len(y)!=100000 or record['num_entries']!=100000:raise ValueError('Full finite 100k file required')
        path=Path(output)/'probes/io/predictions.npz';side=path.with_suffix('.json');start=time.monotonic()
        E.atomic_predictions(path,a,y);P.write(side,P.hashed(dict(file=record,sha256=P.sha(path),physical_counts=physical)))
        write=time.monotonic()-start;start=time.monotonic();saved=P.checked(side)
        if saved['file']!=record or saved['sha256']!=P.sha(path):raise ValueError('Finite-file sidecar differs')
        with np.load(path,allow_pickle=False) as restored:
            if not np.array_equal(a,restored['logits']) or not np.array_equal(y,restored['labels']):raise ValueError('Prediction reload differs')
        return dict(passed=True,events=len(y),file=record,reader='native_finite_file_workers0',processing_seconds=processing,
            write_seconds=write,read_seconds=time.monotonic()-start,bytes=path.stat().st_size,sidecar_sha256=P.sha(side),
            sha256=P.sha(path),sidecar_authenticated=True,physical_counts=physical)

    def profile(device,rank,world):
        base,model,opt,scaler=R.fresh('candidate',device,world,trim=False);ctx.source('verification').activate(base)
        try:
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,17),rank,world),device)
            activities=[torch.profiler.ProfilerActivity.CPU]+([torch.profiler.ProfilerActivity.CUDA] if device.type=='cuda' else [])
            with torch.profiler.profile(activities=activities,record_shapes=True,with_flops=True) as prof:
                R.step(base,model,opt,scaler,xs,y,0,world,audit=True);R.synchronize(device,world)
            scopes={'sporc.forward','sporc.backward','sporc.optimizer'}
            rows={r.key:dict(calls=r.count,cpu_us=r.cpu_time_total,device_us=getattr(r,'device_time_total',0.)) for r in prof.key_averages() if r.key in scopes}
            if set(rows)!=scopes:raise ValueError('Missing actual-DDP profile scopes')
            return dict(passed=True,rank=rank,world_size=world,stages=rows,backward=True,
                visible_forward_backward_flops=sum(r.flops or 0 for r in prof.key_averages()),
                excluded_operations=sorted(r.key for r in prof.key_averages() if r.key.startswith('aten::') and not r.flops),
                note='Partial operator counts, not total model FLOPs; native source profiles separately cover mechanism-specific scopes.')
        finally:ctx.model.close(base)

    def run_arm(output,spec,arm,device,rank,world):
        gc.collect();torch.cuda.empty_cache();cold=time.monotonic();loaders={};base=None
        try:
            base,model,opt,scaler=R.fresh(arm,device,world)
            initial=R.parameter_digest(base)
            if initial!=spec['initial_parameter_sha256'][arm]:raise ValueError('Fresh DDP initialization differs')
            loaders['train'],_=R.all_call(lambda:build_loader('train',spec['inventory'],256,rank=rank,world_size=world,workers=1,seed=101),world)
            iterator=R.all_call(lambda:iter(loaders['train']),world)
            def val_setup():loaders['val'],_=build_loader('val',spec['inventory'],512,workers=2,seed=101)
            R.root_call(val_setup,rank,world);holders={}
            def val_iterator():holders['val']=iter(loaders['val'])
            R.root_call(val_iterator,rank,world)
            R.seed_everything(101+rank);cold_seconds=max(R.gather(time.monotonic()-cold,world));torch.cuda.reset_peak_memory_stats(device)
            trace=Trace(base,device,coordinate=lambda action:R.all_call(action,world))
            with trace.phase('training'):
                timing=measure(base,model,opt,scaler,lambda i:R.all_call(lambda:next(iterator),world),device,rank,world,
                    warmup=20,steps=4200,windows=cfg.POLICY['windows'])
            state=E.initial_state();history=timing['warmup_history']+timing['attempts']
            state.update(step=len(history),train_batches_consumed=len(history),amp_skipped_steps=sum(r['skipped'] for r in history))
            state['successful_updates']=state['step']-state['amp_skipped_steps']
            for update in history:state['physical_train']=add_counts(state['physical_train'],update['physical_counts'])
            io=None
            if arm=='candidate':
                with trace.phase('checkpoint_io'):
                    io=io_probe(base,opt,scaler,state,loaders,output,device,rank,world)
            # validate owns the same entry/exit cleanup used in production.
            with trace.phase('validation',cleanup=False):
                validation=E.validate(base,holders.get('val'),device,rank,world,128000,audit=True)
                if validation is None:raise TimeoutError('Incomplete streaming validation timing')
            if arm=='candidate':ctx.source('verification').activate(base)
            trim=base.mod.trimmer.enabled;base.mod.trimmer.enabled=False
            with trace.phase('stress'):
                stress=measure(base,model,opt,scaler,lambda i:fixed('real',rank,world),device,rank,world,warmup=10,steps=40,windows=[40])
            pathological={}
            if arm=='candidate' and cfg.method in ('grammar','frames'):
                kinds=('tie','comb','mixed') if cfg.method=='grammar' else ('highboost','transition','collinear_low','mixed')
                backend=base.mod.geometry_executor.backend if cfg.method=='grammar' else None
                try:
                    for kind in kinds:
                        if cfg.method=='grammar':
                            from part_ev_shower_grammar.stress import CombProbeBackend
                            base.mod.geometry_executor.backend=CombProbeBackend(backend,mixed=kind=='mixed') if kind in ('comb','mixed') else backend
                        pathological[kind]=measure(base,model,opt,scaler,lambda i:fixed(kind,rank,world),device,rank,world,warmup=10,steps=40,windows=[40])
                        def validation_stress():
                            base.eval();raw=ctx.source('stress').fixed(kind);xs,_=R.tensors(raw,device)
                            with torch.no_grad(),model_precision(base,device,training=False):
                                base(*xs);R.synchronize(device);start=time.monotonic()
                                with ctx.precision.audit_precision(base,expected_dtype=torch.float32) as trace:
                                    for _ in range(3):
                                        if R.stopped():raise TimeoutError('Incomplete pathological FP32 stress')
                                        if not bool(base(*xs).isfinite().all()):raise ValueError('Invalid pathological validation')
                                R.synchronize(device)
                            return dict(batch=512,particles=128,warmup=1,steps=3,seconds=time.monotonic()-start,precision=trace)
                        pathological[kind]['fp32_validation']=R.root_call(validation_stress,rank,world)
                finally:
                    if cfg.method=='grammar':base.mod.geometry_executor.backend=backend
            with trace.phase('inference'):
                inf=R.root_call(lambda:inference(base,device),rank,world)
            base.mod.trimmer.enabled=trim;finite=None
            if arm=='candidate':
                with trace.phase('finite_file'):
                    finite=R.root_call(lambda:finite_file(base,spec,output,device),rank,world)
            observed=dict(rank=rank,**trace.finish())
            peak=dict(rank=rank,allocated=observed['final']['peak_allocated'],reserved=observed['final']['peak_reserved'],host=memory())
            return dict(arm=arm,parameters=cfg.COUNTS[arm],initial_parameter_sha256=initial,cold_start_seconds=cold_seconds+max(R.gather(timing['first_fetch_seconds'],world)),
                training=R.gather(timing,world),stress=R.gather(stress,world),validation=validation,inference=inf,
                io=io,finite_file=finite,pathological=R.gather(pathological,world),memory=R.gather(peak,world),
                memory_trace=R.gather(observed,world))
        finally:
            for loader in loaders.values():shutdown_loader(loader)
            if base is not None:ctx.model.close(base)
            del base;gc.collect();torch.cuda.empty_cache()

    def run(output,spec,launch,device,rank,world,gpu):
        output=Path(output);start=time.monotonic();R.DEADLINE=min(R.DEADLINE,start+cfg.POLICY['max_seconds'])
        if (output/'benchmark.json').exists():raise FileExistsError('Existing benchmark; use a new output')
        raw=dict(schema=cfg.SCHEMA,method=cfg.method,complete=False,campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],
            science_sha256=cfg.science_hash(),source_sha256=spec['source_sha256'],data_contents_sha256=spec['data_contents_sha256'],
            environment_sha256=P.digest(spec['environment']),parameters=cfg.COUNTS,models={},checks={},
            scheduler=dict(benchmark_job=__import__('os').environ.get('SLURM_JOB_ID')),prepared_evidence_sha256=spec['prepared_evidence_sha256'],
            runtime=dict(platform='sporc',resources=cfg.RESOURCES,world_size=world,gpu=gpu,global_batch=512,tf32=False,cudnn_benchmark=False,
                memory_lifecycle=MEMORY_POLICY,
                nccl_environment={k:v for k,v in __import__('os').environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))}))
        try:
            if cfg.method=='radiation':
                from part_ev_radiation.proxy_checks import check as proxy_check
                raw['checks']['proxy_preflight']=R.gather(dict(rank=rank,**R.all_call(lambda:proxy_check(device),world)),world)
            metrics=R.root_call(lambda:ctx.source('benchmark').metric_probe(),rank,world)
            raw_replay=R.root_call(lambda:__import__('part_ev_manybody.benchmark',fromlist=['stream_replay']).stream_replay(spec),rank,world)
            real_cont=real_model_continuation(spec,output,device,rank,world)
            raw['checks']['stream_replay']=R.gather(stream_replay(spec,device,rank,world),world)
            raw['checks']['actual_model_continuation']=R.gather(real_cont,world)
            proofs=V.native_proofs(spec,output,device,rank,world,raw_replay,real_cont,metrics)
            raw['checks']['native']=R.gather(proofs,world)
            raw['checks']['identity_fp32']=R.gather(V.identity(device,rank,world),world)
            raw['checks']['identity_amp']=R.gather(V.identity(device,rank,world,amp=True),world)
            raw['checks']['distributed']=R.gather(V.distributed(device,rank,world),world)
            raw['checks']['failures']=R.gather(V.failure_coordination(device,rank,world),world)
            base,model,opt,scaler,learning=V.learning(device,rank,world)
            raw['checks']['learning']=R.gather(learning,world)
            raw['checks']['restart']=R.gather(V.continuation(base,model,opt,scaler,device,rank,world,output/'probes/ddp_restart',learning),world)
            ctx.model.close(base);del base,model,opt,scaler;gc.collect();torch.cuda.empty_cache()
            raw['checks']['profile']=R.gather(profile(device,rank,world),world)
            raw['verification_memory']=R.gather(dict(rank=rank,allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device),host=memory()),world)
            for arm in ('control','candidate'):raw['models'][arm]=run_arm(output,spec,arm,device,rank,world)
            raw['storage']=R.root_call(lambda:dict(probe_bytes=P.used_bytes(output/'probes'),source_bytes=P.used_bytes(output/'source'),output_bytes=P.used_bytes(output)),rank,world)
            if R.stopping(device,world):raise TimeoutError('Benchmark incomplete before evidence deadline')
            raw.update(complete=True,seconds=time.monotonic()-start)
        except BaseException as exc:
            raw.update(error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-start,complete=False)
            R.root_call(lambda:P.write(output/'benchmark.json',P.hashed(raw)),rank,world);raise
        R.root_call(lambda:P.write(output/'benchmark.json',P.hashed(raw)),rank,world)
        return raw

    return SimpleNamespace(measure=measure,stream_replay=stream_replay,real_model_continuation=real_model_continuation,
        inference=inference,io_probe=io_probe,finite_file=finite_file,profile=profile,run_arm=run_arm,run=run)
