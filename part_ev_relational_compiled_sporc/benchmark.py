"""Two-A100 evidence; measured work is never truncated to fit an allocation."""
from copy import deepcopy
from contextlib import nullcontext
import gc
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
from .loaders import build_loader,shutdown_loaders
from part_ev_screen.data import batch_fingerprint,finite_validation_loader
from part_ev_screen.precision import model_precision
from .population import empty_counts,add_counts,count_scope,counts_from
from .retention import CheckpointStore
from part_ev_frontier_sporc.diagnostics import memory
from part_ev_frontier_sporc.memory_lifecycle import Trace,Phase
from part_ev_frontier_sporc.memory_policy import POLICY as MEMORY_POLICY
from part_ev_relational_template.observations import raw_capture
from .restart import health_raw


def activate_stress(ctx,base,opt,scaler,state,world):
    """Disposable stress weights agree across ranks without consuming rank RNG.

    DDP construction already happened; a later rank-local random parameter
    rewrite is not synchronized by ordinary gradient reduction. Keep both
    exact shared-state checks, including the check BEFORE any fixture mutation.
    Production never calls this helper.
    """
    R,S=ctx.runtime,ctx.restart;device=next(base.parameters()).device
    authority=dict(probe='relational_compiled_sporc_stress_activation_v1',seed=101)
    before=S.snapshot(base,opt,scaler,state,authority,loader_generators={},world=world)
    devices=[device.index] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(101)
        if device.type=='cuda':
            with torch.cuda.device(device):torch.cuda.manual_seed(101)
        ctx.verification.activate(base)
    after=S.snapshot(base,opt,scaler,state,authority,loader_generators={},world=world)
    for key in before['shared']:
        if key!='model':S.compare(after['shared'][key],before['shared'][key],exact=True)
    S.compare(after['rank_states'],before['rank_states'],exact=True)
    changed=sorted(n for n,v in before['shared']['model'].items() if not torch.equal(v,after['shared']['model'][n]))
    return dict(disposable_only=True,seed=101,replicas_exact_before=True,replicas_exact_after=True,
        rng_modes_scaler_exact=True,optimizer_exact=True,canonical_state_exact=True,changed=changed,
        model_before_sha256=R.state_digest(before['shared']['model']),
        model_after_sha256=R.state_digest(after['shared']['model']))


def create(ctx):
    cfg=ctx.config;P=ctx.protocol;R=ctx.runtime;S=ctx.restart;V=ctx.verification;E=ctx.engine

    def measure(base,model,opt,scaler,supplier,device,rank,world,*,warmup,steps,windows,audit=True):
        if sum(windows)!=steps:raise ValueError('Complete measured windows required')
        records=[];warm=[];rows=[];health=[];precision=None;window_index=0;count=0
        initial_scale=scaler.get_scale();initial_growth=scaler.state_dict().get('_growth_tracker',0);initial_lookahead=opt.step_counter;first_hash=None;first_fetch=0.
        execution=ctx.execution;execution.phase='warmup';warm_start=time.monotonic();warm_seconds=0.
        before=execution.evidence()
        for i in range(warmup+steps):
            if R.stopping(device,world):raise TimeoutError('Incomplete benchmark after deadline/stop')
            if i==warmup:
                warm_seconds=time.monotonic()-warm_start
                graphs_before=len(execution.execution.graphs);calls_before=execution.backend_calls
                execution.phase='measured'
                R.synchronize(device,world);start=window_start=time.monotonic();window_host=memory()
                start_scale=scaler.get_scale();start_counter=opt.step_counter;start_growth=scaler.state_dict().get('_growth_tracker',0)
            fetched=time.monotonic();raw=supplier(i)
            if i==0:first_fetch=time.monotonic()-fetched;first_hash=batch_fingerprint(raw)
            xs,y=R.tensors(raw,device)
            if not R.agree(len(y)==256,device,world):raise ValueError('Exactly local 256/global 512 required')
            result=R.step(base,model,opt,scaler,xs,y,i,world,audit=audit and i==0)
            if type(result.get('attempt')) is not int or result['attempt']!=i+1:
                raise ValueError('Benchmark attempted-update clock disagrees with runtime')
            if i==0:precision=result['precision']
            if result['diagnostics']:health.append(dict(attempt=i+1,diagnostics=result['diagnostics']))
            record={k:v for k,v in result.items() if k not in ('precision','diagnostics')}
            if i<warmup:warm.append(record)
            else:
                records.append(record);count+=1
                if count==windows[window_index]:
                    R.synchronize(device,world);seconds=time.monotonic()-window_start;host=memory()
                    cpu=max(0.,host['process_tree_cpu_seconds']-window_host['process_tree_cpu_seconds'])
                    rows.append(dict(steps=count,seconds=seconds,host=host,cpu_seconds_used=cpu,
                        allocated_after=torch.cuda.memory_allocated(device) if device.type=='cuda' else 0,
                        reserved_after=torch.cuda.memory_reserved(device) if device.type=='cuda' else 0))
                    if len(execution.execution.graphs)!=graphs_before:raise ValueError('Compilation in a measured training window')
                    if rank==0:R.log('benchmark_window',method=cfg.method,completed=len(records),seconds=seconds)
                    window_index+=1;count=0;window_start=time.monotonic();window_host=host
        R.synchronize(device,world)
        execution.phase='idle'
        candidate=hasattr(base.mod,'relational_template')
        if candidate and execution.backend_calls<=calls_before:raise ValueError('Measured candidate did not execute the compiled backend')
        return dict(rank=rank,global_batch=512,local_batch=256,warmup=warmup,warmup_history=warm,
            initial_scale=initial_scale,initial_lookahead=initial_lookahead,initial_growth_tracker=initial_growth,measured_initial_growth_tracker=start_growth,measured_steps=steps,attempts=records,
            measured_initial_scale=start_scale,measured_initial_lookahead=start_counter,
            final_scale=scaler.get_scale(),final_lookahead=opt.step_counter,skips=sum(r['skipped'] for r in records),
            windows=rows,seconds=sum(r['seconds'] for r in rows),elapsed_seconds=time.monotonic()-start,
            precision=precision,first_batch_sha256=first_hash,first_fetch_seconds=first_fetch,health_samples=health,
            compiled_execution=dict(policy=execution.evidence()['policy'],candidate=candidate,warmup_seconds=warm_seconds,
                measured_backend_calls=execution.backend_calls-calls_before,graphs_before=graphs_before,
                graphs_after=len(execution.execution.graphs),audited_eager_outer_calls=execution.audited_eager_outer_calls-before['audited_eager_outer_calls']))

    def stream_replay(spec,device,rank,world):
        loaders={};result={}
        try:
            for split in ('train','val'):
                def first():
                    settings=dict(rank=rank,world_size=world,workers=1) if split=='train' else dict(workers=2)
                    batch=256 if split=='train' else 512
                    a,_=build_loader(split,spec['inventory'],batch,seed=101,**settings);loaders[split]=a;iterator=iter(a)
                    hashes=[batch_fingerprint(next(iterator)) for _ in range(3)]
                    return hashes,a.generator.get_state().clone()
                hashes,gen=R.all_call(first,world) if split=='train' else R.root_call(first,rank,world)
                closed_first=shutdown_loaders(loaders,R,world);loaders.clear()
                def second():
                    settings=dict(rank=rank,world_size=world,workers=1) if split=='train' else dict(workers=2)
                    batch=256 if split=='train' else 512
                    b,_=build_loader(split,spec['inventory'],batch,seed=101,**settings);loaders[split]=b;iterator=iter(b)
                    for _ in range(2):next(iterator)
                    observed=batch_fingerprint(next(iterator));S.compare(b.generator.get_state(),gen,exact=True)
                    if observed!=hashes[2]:raise ValueError('Distributed raw ROOT cursor replay differs')
                    return dict(passed=True,replayed=2,next_input_sha256=observed,reference_input_sha256=hashes[2],
                        private_generator_exact=True,batch=batch,workers=settings['workers'])
                row=R.all_call(second,world) if split=='train' else R.root_call(second,rank,world)
                closed_second=shutdown_loaders(loaders,R,world);loaders.clear()
                result[split]=dict(row,loader_shutdown=[closed_first.get(split),closed_second.get(split)])
            return dict(passed=True,rank=rank,world_size=world,real_root_stream=True,splits=result)
        finally:
            shutdown_loaders(loaders,R,world)

    def fixed(kind,rank,world):
        raw=R.fixed_batch(512,128)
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
                    graphs=len(ctx.execution.execution.graphs);calls=ctx.execution.backend_calls
                    # The existing measured inference precision audit is the
                    # explicitly declared exact-eager audit route; retain it.
                    with ctx.precision.audit_precision(base,expected_dtype=torch.float32) as trace:
                        for _ in range(steps):
                            if R.stopped():raise TimeoutError('Incomplete inference evidence')
                            if not bool(base(*values).isfinite().all()):raise ValueError('Nonfinite inference')
                    R.synchronize(device);seconds=time.monotonic()-start
                    if len(ctx.execution.execution.graphs)!=graphs:raise ValueError('Compilation inside measured inference audit')
                    del values,truth
                result[name]=dict(batch=batch,particles=128,warmup=warm,steps=steps,seconds=seconds,
                                  precision=trace,memory_phase=mem)
        return result

    def io_probe(base,opt,scaler,state,loaders,output,device,rank,world):
        directory=Path(output)/'probes/io';store=CheckpointStore(directory,'actual_ddp_io');auth=dict(probe='actual_ddp_io')
        val=R.root_call(lambda:loaders['val'].generator.get_state(),rank,world)
        private=dict(train=loaders['train'].generator.get_state(),val=val);writes=[];loads=[];sizes=[]
        for _ in range(3):
            R.synchronize(device,world);start=time.perf_counter()
            payload=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=world)
            def publish():P.check_storage(P.load_launch(output),production=True);return store.publish(payload)
            entry=R.root_call(publish,rank,world);R.synchronize(device,world);writes.append(max(R.gather(time.perf_counter()-start,world)))
            start=time.perf_counter();loaded=R.all_call(store.load,world)
            with torch.no_grad():next(base.parameters()).add_(1)
            R.all_call(lambda:S.restore(loaded,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True),world)
            S.exact_loaded(loaded,base,opt,scaler,state,auth,private,world);R.synchronize(device,world)
            loads.append(max(R.gather(time.perf_counter()-start,world)))
            sizes.append(R.root_call(lambda:(directory/entry['file']).stat().st_size,rank,world))
        path=directory/'weights.pt';weight_samples=[];weight_loads=[];weight_sizes=[]
        for _ in range(3):
            start=time.perf_counter()
            R.root_call(lambda:atomic_torch_save(dict(model=S.cpu_copy(base.state_dict())),path),rank,world)
            R.synchronize(device,world);weight_samples.append(max(R.gather(time.perf_counter()-start,world)))
            start=time.perf_counter()
            weights=R.all_call(lambda:trusted_load(path),world);base.load_state_dict(weights['model'],strict=True)
            S.compare(S.cpu_copy(base.state_dict()),weights['model'],exact=True)
            R.synchronize(device,world);weight_loads.append(max(R.gather(time.perf_counter()-start,world)))
            weight_sizes.append(R.root_call(lambda:path.stat().st_size,rank,world))
        return R.root_call(lambda:dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,
            restart_seconds=max(writes),restart_write_samples=writes,load_seconds=max(loads),restart_load_samples=loads,
            weights_seconds=max(weight_samples),weight_write_samples=weight_samples,weights_load_seconds=max(weight_loads),weight_load_samples=weight_loads,
            restart_bytes=max(sizes),restart_byte_samples=sizes,weights_bytes=max(weight_sizes),weight_byte_samples=weight_sizes,
            restart_sha256=entry['sha256'],weights_sha256=P.sha(path)),rank,world)

    def finite_file(base,spec,output,device):
        record=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])[0]
        start=time.monotonic();scores=[];labels=[];physical=empty_counts();base.eval()
        with torch.no_grad(),model_precision(base,device,training=False):
            for batch in finite_validation_loader(spec['inventory'],record):
                if R.stopped():raise TimeoutError('Incomplete finite-file evidence')
                xs,y=R.tensors(batch,device);R.input_health(xs,device,1)
                with count_scope() as counts:pred=base(*xs).float()
                physical=add_counts(physical,counts_from(counts,len(y),
                    candidate=False))
                if not bool(pred.isfinite().all()):raise ValueError('Nonfinite finite-file predictions')
                scores.append(pred.cpu().numpy());labels.append(y.cpu().numpy())
        processing=time.monotonic()-start;a,y=np.concatenate(scores),np.concatenate(labels)
        if len(y)!=100000 or record['num_entries']!=100000:raise ValueError('Full finite 100k file required')
        directory=Path(output)/'probes/io/prediction';path=directory/'file_00.npz';side=directory/'file_00.json'
        contract=dict(probe='finite_authenticated_prediction_v1',model_sha256=R.parameter_digest(base))
        start=time.monotonic();E.publish_chunk(directory,0,record,contract,a,y)
        write=time.monotonic()-start;start=time.monotonic();saved=P.checked(side)
        aa,yy=E.read_chunk(directory,0,record,contract)
        if not np.array_equal(a,aa) or not np.array_equal(y,yy):raise ValueError('Prediction reload differs')
        return dict(passed=True,events=len(y),file=record,reader='native_finite_file_workers0',processing_seconds=processing,
            write_seconds=write,read_seconds=time.monotonic()-start,bytes=path.stat().st_size,sidecar_sha256=P.sha(side),
            sha256=P.sha(path),sidecar_authenticated=True,exposure_counts=physical)

    def profile(device,rank,world):
        base,model,opt,scaler=R.fresh('candidate',device,world,trim=False);V.activate(base)
        try:
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,17),rank,world),device)
            activities=[torch.profiler.ProfilerActivity.CPU]+([torch.profiler.ProfilerActivity.CUDA] if device.type=='cuda' else [])
            with torch.profiler.profile(activities=activities,record_shapes=True,with_flops=True) as prof:
                R.step(base,model,opt,scaler,xs,y,0,world,audit=True);R.synchronize(device,world)
            from part_ev_relational_template.config import PROFILE_SCOPES
            scopes=PROFILE_SCOPES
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
            for update in history:state['exposure_train']=add_counts(state['exposure_train'],update['exposure_counts'])
            io=None
            if arm=='candidate':
                with trace.phase('checkpoint_io'):
                    io=io_probe(base,opt,scaler,state,loaders,output,device,rank,world)
            # validate owns the same entry/exit cleanup used in production.
            with trace.phase('validation',cleanup=False):
                validation=E.validate(base,holders.get('val'),device,rank,world,128000,audit=True)
                if validation is None:raise TimeoutError('Incomplete streaming validation timing')
            stress_activation=activate_stress(ctx,base,opt,scaler,state,world)
            trimmer=base.trimmer if hasattr(base,'trimmer') else base.mod.trimmer;trim=trimmer.enabled;trimmer.enabled=False
            with trace.phase('stress'):
                stress=measure(base,model,opt,scaler,lambda i:fixed('real',rank,world),device,rank,world,warmup=10,steps=40,windows=[40])
            for update in stress['warmup_history']+stress['attempts']:
                state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=update['skipped']
                state['exposure_train']=add_counts(state['exposure_train'],update['exposure_counts'])
            state['successful_updates']=state['step']-state['amp_skipped_steps']
            pathological={}
            if arm=='candidate':
                from part_ev_relational_template.benchmark import stress_batch
                for kind in ('seam_tails','mixed_multiplicity','slack_extreme','near_symmetric'):
                    if rank==0:R.log('pathological_stress_begin',kind=kind,global_batch=512,particles=128)
                    private=dict(train=loaders['train'].generator.get_state(),val=R.root_call(lambda:loaders['val'].generator.get_state(),rank,world))
                    auth={'probe':'stress_restore_only'}
                    saved=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=world)
                    if kind=='slack_extreme':
                        with torch.no_grad():
                            head=base.mod.relational_template
                            head.delta_score.bias.fill_(100);head.target_logits[:,0]=100;head.target_logits[:,1:]=-100
                    raw=R.split_batch(stress_batch(kind),rank,world)
                    with trace.phase('pathological.'+kind+'.train'):
                        pathological[kind]=measure(base,model,opt,scaler,lambda i:raw,device,rank,world,warmup=10,steps=40,windows=[40])
                    state=S.restore(saved,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
                    S.exact_loaded(saved,base,opt,scaler,state,auth,private,world)
                    pathological[kind]['full_state_restored']=True
                    pathological[kind]['target_extreme_override']=kind=='slack_extreme'
            with trace.phase('inference'):
                inf=R.root_call(lambda:inference(base,device),rank,world)
            freed=[]
            raw=fixed('real',rank,world);xs,y=R.tensors(raw,device)
            for i in range(4):
                R.step(base,model,opt,scaler,xs,y,i,world)
                opt.zero_grad(set_to_none=True);gc.collect();R.synchronize(device,world)
                freed.append(torch.cuda.memory_allocated(device))
            del xs,y,raw
            trimmer.enabled=trim;finite=None
            if arm=='candidate':
                with trace.phase('finite_file'):
                    finite=R.root_call(lambda:finite_file(base,spec,output,device),rank,world)
            observed=dict(rank=rank,**trace.finish())
            peak=dict(rank=rank,allocated=observed['final']['peak_allocated'],reserved=observed['final']['peak_reserved'],host=memory())
            result=dict(arm=arm,parameters=cfg.COUNTS[arm],initial_parameter_sha256=initial,cold_start_seconds=getattr(R,'ENTRY_SECONDS',0)+cold_seconds+max(R.gather(timing['first_fetch_seconds'],world)),
                training=R.gather(timing,world),stress=R.gather(stress,world),validation=validation,inference=inf,
                io=io,finite_file=finite,pathological=R.gather(pathological,world),memory=R.gather(peak,world),
                stress_activation=R.gather(stress_activation,world),
                memory_trace=R.gather(observed,world),freed_live_bytes=R.gather(freed,world),replay_timing=replay_timing(ctx,spec,device,rank,world) if arm=='candidate' else None)
        finally:
            try:closed=shutdown_loaders(loaders,R,world)
            finally:
                if base is not None:ctx.model.close(base)
                del base;gc.collect();torch.cuda.empty_cache()
        result['loader_shutdown']=R.gather(closed,world)
        return result

    return SimpleNamespace(measure=measure,stream_replay=stream_replay,
        inference=inference,io_probe=io_probe,finite_file=finite_file,profile=profile,run_arm=run_arm)


def replay_timing(ctx,spec,device,rank,world):
    R=ctx.runtime;result={};closed={}
    for split in ('train','val'):
        holders={}
        def make():
            opts=dict(rank=rank,world_size=world,workers=1) if split=='train' else dict(workers=2)
            holders['loader'],_=build_loader(split,spec['inventory'],256 if split=='train' else 512,seed=101,**opts)
            holders['iterator']=iter(holders['loader'])
        try:
            if split=='train':R.all_call(make,world)
            else:R.root_call(make,rank,world)
            R.replay(holders.get('iterator'),20,device,rank,world,root_only=split=='val')
            windows=[]
            for count in (64,128,64):
                R.synchronize(device,world);start=time.monotonic()
                R.replay(holders.get('iterator'),count,device,rank,world,root_only=split=='val')
                windows.append(dict(batches=count,seconds=max(R.gather(time.monotonic()-start,world))))
            result[split+'_windows']=windows;result[split+'_seconds_per_batch']=max(r['seconds']/r['batches'] for r in windows)
        finally:
            local={split:holders['loader']} if 'loader' in holders else {}
            closed.update(shutdown_loaders(local,R,world))
    result['loader_shutdown']=R.gather(closed,world)
    return result


def real_boundary(ctx,spec,output,device,rank,world,*,audit_health=True):
    """Actual train/validation private-loader replay across a populated DDP save."""
    R=ctx.runtime;S=ctx.restart;E=ctx.engine;loaders={};holders={};base=None;cleanups=[]
    auth={'probe':'actual_compiled_sporc_root_train_val_v1'}
    state=E.initial_state();state['probe_validation_batches']=0
    def make():
        loaders['train'],_=R.all_call(lambda:build_loader('train',spec['inventory'],256,rank=rank,world_size=world,workers=1,seed=101),world)
        holders['train']=iter(loaders['train'])
        def val():
            loaders['val'],_=build_loader('val',spec['inventory'],512,workers=2,seed=101);holders['val']=iter(loaders['val'])
        R.root_call(val,rank,world)
    def private():
        return dict(train=loaders['train'].generator.get_state(),val=R.root_call(lambda:loaders['val'].generator.get_state(),rank,world))
    def snapshot():return S.snapshot(base,opt,scaler,state,auth,loader_generators=private(),world=world)
    def advance(count):
        val_hash=None
        if state['phase']=='validation_pending':
            def validation():
                raw=next(holders['val']);xs,y=R.tensors(raw,device);base.eval()
                with torch.no_grad(),model_precision(base,device,training=False):pred=base(*xs)
                if len(y)!=512 or not bool(pred.isfinite().all()):raise ValueError('Invalid actual ROOT validation boundary')
                return batch_fingerprint(raw)
            val_hash=R.root_call(validation,rank,world);state['probe_validation_batches']+=1;state['phase']='train'
            state['exposure_validation']['jets']+=512
        rows=[]
        for i in range(count):
            raw=R.all_call(lambda:next(holders['train']),world);xs,y=R.tensors(raw,device)
            row=R.step(base,model,opt,scaler,xs,y,state['step'],world,audit=audit_health and i==0)
            state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=row['skipped']
            state['successful_updates']=state['step']-state['amp_skipped_steps'];state['exposure_train']['jets']+=row['exposure_counts']['jets']
            rows.append(dict(input_sha256=batch_fingerprint(raw),**{k:row[k] for k in ('loss','skipped','lookahead','scale','growth_tracker','learning_rate')}))
        return rows,val_hash
    def close():
        rows=shutdown_loaders(loaders,R,world)
        if loaders:cleanups.append(rows)
        loaders.clear();holders.clear()
    try:
        base,model,opt,scaler=R.fresh('candidate',device,world);make();R.seed_everything(101+rank)
        advance(3);state['phase']='validation_pending';saved=snapshot()
        path=Path(output)/'probes/root_resume.pt';R.root_call(lambda:atomic_torch_save(saved,path),rank,world)
        disk=R.all_call(lambda:trusted_load(path),world);S.compare(disk,saved,exact=True)
        with raw_capture() as reference_raw:reference,reference_val=advance(3)
        expected=snapshot();paired_reference=R.gather(reference_raw,world);close()
        del base,model,opt,scaler;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
        base,model,opt,scaler=R.fresh('candidate',device,world)
        state=S.restore(disk,base,opt,scaler,auth,rank=rank,world=world)
        make();R.replay(holders['train'],state['train_batches_consumed'],device,rank,world)
        R.replay(holders.get('val'),state['probe_validation_batches'],device,rank,world,root_only=True)
        S.compare(private(),disk['rank_states'][rank]['loader_generators'],exact=True)
        S.restore_rank(disk,base,rank)
        with raw_capture() as actual_raw:actual,actual_val=advance(3)
        observed=snapshot();errors={}
        with health_raw(R.gather(actual_raw,world),paired_reference):S.compare(observed,expected,errors=errors)
        for a,b in zip(actual,reference):
            if any(a[k]!=b[k] for k in ('input_sha256','skipped','lookahead','scale','growth_tracker','learning_rate')):raise ValueError('ROOT discrete continuation changed')
            if abs(a['loss']-b['loss'])>min(2e-4,1e-4+1e-5*abs(b['loss'])):raise ValueError('ROOT continuation CE bound')
        if actual_val!=reference_val:raise ValueError('Actual ROOT validation cursor changed')
        return dict(passed=True,rank=rank,world_size=world,updates=3,full_state=True,exact_restore=True,validation_boundary=True,
            validation_batches=1,validation_input_sha256=actual_val,reference_validation_input_sha256=reference_val,
            first_input_sha256=actual[0]['input_sha256'],reference_input_sha256=reference[0]['input_sha256'],
            health_compared=audit_health,actual_health=observed['rank_states'][rank]['last_health'],
            reference_health=expected['rank_states'][rank]['last_health'],loader_shutdown=cleanups,**errors)
    finally:close()


def software_probe(ctx,output):
    """Real owned transaction/controller/gate rejection calls on labelled fixtures."""
    from unittest.mock import patch
    from . import submission as submit
    from .config import TASK
    P=ctx.protocol;E=ctx.engine;root=Path(output)/'probes/gates';store=CheckpointStore(root,'gate_fixture')
    for i in (1,2,3):store.publish(dict(state=dict(E.initial_state(),step=i),model={'fixture':torch.tensor(i)}))
    if len(list((root/'restart').glob('*.pt')))!=2:raise ValueError('Unbounded checkpoint retention')
    points=('before_payload','after_payload','before_pointer','after_pointer','after_reclaim')
    for point in points:
        directory=root/point;txn=CheckpointStore(directory,'transaction');initial=E.initial_state()
        initial.update(step=20000,phase='validation_pending')
        txn.publish(dict(state=initial,model={'fixture':torch.tensor(0)}))
        selected=directory/'selected/check_01.pt';atomic_torch_save({'fixture':True},selected)
        check=directory/'validation/check_01.json';P.write(check,P.hashed(dict(check=1,fixture=True)))
        committed=deepcopy(initial);committed.update(validated_checks=1,phase='train',best_file='selected/check_01.pt',
            best_checkpoint_sha256=P.sha(selected),checks=[dict(file='validation/check_01.json',sha256=P.sha(check))])
        def crash(label):
            if label==point:raise RuntimeError('injected transaction crash')
        txn.event=crash
        try:txn.publish(dict(state=committed,model={'fixture':torch.tensor(1)}))
        except RuntimeError:pass
        else:raise ValueError('Crash fixture did not execute')
        txn.event=lambda _:None
        expected=int(point in ('after_pointer','after_reclaim'))
        if txn.load()['state']['validated_checks']!=expected:raise ValueError('Wrong atomic validation commit boundary')
        txn.reclaim()
        if selected.exists()!=bool(expected) or check.exists()!=bool(expected):raise ValueError('Validation/selection orphan reconciliation failed')
    # Test full-completion gate arithmetic using explicitly synthetic metadata.
    run=root/'completion';spec=dict(content_hash='a'*64,source_sha256='b'*64,science_sha256='c'*64)
    state=E.initial_state()
    for i in range(1,51):
        path=run/f'validation/check_{i:02d}.json'
        P.write(path,P.hashed(dict(check=i,step=20000*i,events=1280000,task=TASK,production_sha256=spec['content_hash'],
            source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256'],accuracy=.1+i*.001,
            model_state_sha256='d'*64,exposure_counts={'jets':1280000})))
        state['checks'].append(dict(file=path.relative_to(run).as_posix(),sha256=P.sha(path)))
    selected=run/'selected/check_50.pt';atomic_torch_save({'fixture':True},selected)
    state.update(step=1000000,successful_updates=1000000,validated_checks=50,train_batches_consumed=1000000,
        validation_batches_consumed=125000,phase='complete',exposure_train={'jets':512000000},exposure_validation={'jets':64000000},
        best_check=50,best_accuracy=.15,best_file='selected/check_50.pt',best_checkpoint_sha256=P.sha(selected))
    # Use the exact recorded float from the selected validation, not a rounded surrogate.
    state['best_accuracy']=P.checked(run/'validation/check_50.json')['accuracy'];E.verify_history(run,state,spec,complete=True)
    final_store=CheckpointStore(run,spec['content_hash']);final_store.publish(dict(state=state,model={'fixture':torch.tensor(1)}))
    E.finalize(run,final_store,state,spec);before=P.sha(run/'training_complete.json')
    E.finalize(run,final_store,state,spec)
    if P.sha(run/'training_complete.json')!=before:raise ValueError('Post-budget finalization not idempotent')
    rejected=[]
    for key,value in [('step',999999),('validated_checks',49),('successful_updates',999999),('validation_batches_consumed',122500),('phase','train'),('best_check',1)]:
        bad=deepcopy(state);bad[key]=value
        try:E.verify_history(run,bad,spec,complete=True)
        except ValueError:rejected.append(key)
        else:raise ValueError('Completion gate admitted forged '+key)
    directory=root/'predictions';record=dict(name='synthetic_gate_only',num_entries=10);identity=dict(checkpoint_sha256='e'*64)
    a=np.zeros((10,10),np.float32);y=np.arange(10,dtype=np.int64);E.atomic_predictions(directory/'file_00.npz',a,y)
    P.write(directory/'file_00.json',P.hashed(dict(contract=dict(identity,file=record),sha256=P.sha(directory/'file_00.npz'),exposure_counts={'jets':10},
        events=10,logits_shape=[10,10],logits_dtype='float32',labels_dtype='int64')))
    evaluations=[]
    for label,key in [('incomplete_population',identity),('wrong_checkpoint',dict(checkpoint_sha256='f'*64))]:
        try:E.evaluation_metrics(directory,[record],key)
        except ValueError:evaluations.append(label)
        else:raise ValueError('Evaluation gate admitted '+label)
    E.atomic_predictions(directory/'file_00.npz',a+1,y)
    try:E.evaluation_metrics(directory,[record],identity)
    except ValueError:evaluations.append('changed_chunk')
    else:raise ValueError('Evaluation gate accepted changed predictions')
    prediction_points=('before_prediction_intent','after_prediction_intent','after_prediction_replace','after_prediction_commit')
    for point in prediction_points:
        folder=root/'prediction_transactions'/point
        def crash(label):
            if label==point:raise RuntimeError('prediction crash')
        try:E.publish_chunk(folder,0,record,identity,a,y,event=crash)
        except RuntimeError:pass
        else:raise ValueError('Prediction transaction crash did not execute')
        recovered=E.recover_chunk(folder,0,record,identity)
        if recovered is None:
            E.reclaim_prediction_temporaries(folder);E.publish_chunk(folder,0,record,identity,a,y)
        if not np.array_equal(E.read_chunk(folder,0,record,identity)[0],a):raise ValueError('Prediction recovery changed payload')
        if len(list(folder.glob('*.npz')))!=1 or list(folder.glob('*.tmp')) or list(folder.glob('*.pending.json')):
            raise ValueError('Prediction recovery retained duplicate/uncommitted payloads')
    launch=dict(content_hash='1'*64,account='fixture',python='/fixture/not_executed',output=str(root/'controller'),auto_production=True,allocation_limit_hours=120)
    count=[]
    def fake(argv,**kw):count.append(argv);return str(900+len(count))
    with patch.object(submit,'command',side_effect=fake):
        previous=None
        for phase in ('prepare','benchmark','summary','dispatch'):
            previous=submit.submit_one(Path(launch['output']),launch,phase,prefix='pipeline',
                dependency=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous)
        try:submit.submit_one(Path(launch['output']),launch,'prepare',prefix='pipeline')
        except ValueError:pass
        else:raise ValueError('Duplicate initial pipeline submission accepted')
    unknown=root/'unknown'
    with patch.object(submit,'command',return_value='unknown') as fake_call:
        for _ in range(2):
            try:submit.submit_one(unknown,launch,'prepare',prefix='pipeline')
            except ValueError:pass
            else:raise ValueError('Unknown acknowledgement accepted')
        if fake_call.call_count!=1:raise ValueError('Unknown intent blindly retried')
    return dict(passed=True,fixture='synthetic_gate_metadata_and_fake_Slurm_not_training_or_hardware_proof',
        transaction_points=list(points),completion_rejections=rejected,evaluation_rejections=evaluations,
        prediction_crash_points=list(prediction_points),prediction_intent_recovery=True,
        validation_selection_transaction=True,completion_idempotent=True,duplicate_rejected=True,
        initial_phases=[row[-1] for row in count],unknown_no_retry=True)


def metric_probe(ctx,*,events=5000000):
    """Same isolated CPU reducer, using only this campaign's stop/deadline state."""
    import multiprocessing
    import queue
    from part_ev_relational_template.benchmark import _metric_child
    R=ctx.runtime
    if R.stopped():raise TimeoutError('A100 metric probe stopped before process startup')
    mp=multiprocessing.get_context('spawn');channel=mp.Queue(maxsize=1)
    child=mp.Process(target=_metric_child,args=(events,channel));start=time.monotonic();child.start()
    try:
        while True:
            if R.stopped():raise TimeoutError('A100 metric probe stopped before completion')
            try:row=channel.get(timeout=1);break
            except queue.Empty:
                if not child.is_alive():raise ValueError('CPU metric child died without complete evidence')
        child.join(timeout=10)
        if child.exitcode!=0 or row.get('passed') is not True:raise ValueError('CPU metric probe failed: '+str(row))
        row['seconds']=time.monotonic()-start;return row
    finally:
        if child.is_alive():child.terminate();child.join(timeout=10)
        channel.close();channel.join_thread()


def compiled_profile(ctx,device,rank,world):
    from scripts.diagnose_part_ev_relational_gh_scaling import profile_summary
    R=ctx.runtime;session=ctx.execution;session.phase='warmup'
    base,model,opt,scaler=R.fresh('candidate',device,world,trim=False)
    activate_stress(ctx,base,opt,scaler,ctx.engine.initial_state(),world)
    xs,y=R.tensors(R.split_batch(R.fixed_batch(512,128),rank,world),device)
    try:
        for i in range(10):R.step(base,model,opt,scaler,xs,y,i,world)
        graphs=len(session.execution.graphs);calls=session.backend_calls;session.phase='profile'
        activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities,record_shapes=False,with_stack=False) as prof:
            result=R.step(base,model,opt,scaler,xs,y,10,world);R.synchronize(device,world)
        if result['skipped'] or len(session.execution.graphs)!=graphs or session.backend_calls<=calls:
            raise ValueError('Compiled profiling skipped, recompiled or bypassed backend')
        return dict(passed=True,rank=rank,world_size=world,local_batch=256,particles=128,
            backend_calls=session.backend_calls-calls,graphs_before=graphs,graphs_after=len(session.execution.graphs),
            **profile_summary(prof))
    finally:
        session.phase='idle';ctx.model.close(base)
        del base,model,opt,scaler,xs,y;gc.collect();torch.cuda.empty_cache()


def run(output,spec,launch,device,rank,world,gpu):
    import os
    from part_ev_relational_template.diagnostics import HostSampler
    from .context import context
    from .config import SCHEMA,PLATFORM,COUNTS,POLICY
    from . import verification as V
    ctx=context();R=ctx.runtime;P=ctx.protocol;B=ctx.benchmark
    if world!=2:raise ValueError('Actual two-rank benchmark required')
    start=time.monotonic();R.DEADLINE=min(R.DEADLINE,start+POLICY['max_seconds']);sampler=HostSampler().start()
    torch.cuda.reset_peak_memory_stats(device)
    raw=dict(schema=SCHEMA,complete=False,job_id=os.environ['SLURM_JOB_ID'],campaign_sha256=spec['content_hash'],
        launch_sha256=launch['content_hash'],source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256'],
        data_contents_sha256=spec['data_contents_sha256'],environment_sha256=P.digest(spec['environment']),parameters=COUNTS,
        runtime=dict(platform='sporc',resources=PLATFORM,world_size=2,global_batch=512,local_batch=256,gpu=gpu,
            tf32=False,cudnn_benchmark=False,nccl_environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))}),models={},checks={})
    try:
        checks=raw['checks']
        # Preserve the original independent mathematical/identity interpreter.
        # Production-shaped compiled values/derivatives are proved separately.
        with ctx.execution.eager_reference():
            checks['independent']=R.gather(V.independent(device,rank,world,R,
                output=output,spec=spec,gpu=gpu,job_id=raw['job_id']),world)
        checks['compiler']=R.gather(V.compiler_checks(ctx,spec,device,rank,world,ctx.execution),world)
        checks['compiled_profile']=R.gather(compiled_profile(ctx,device,rank,world),world)
        checks['normalization']=R.gather(V.normalization(ctx,device,rank,world),world)
        checks['gradients']=R.gather(V.gradients(ctx,device,rank,world),world)
        checks['failures']=R.gather(V.failures(ctx,device,rank,world),world)
        base,model,opt,scaler,learned=V.learning(ctx,device,rank,world)
        checks['learning']=R.gather(learned,world)
        from .restart_packets import binding as restart_binding
        checks['restart']=R.gather(V.continuation(ctx,base,model,opt,scaler,learned,device,rank,world,Path(output)/'probes/restart',
            proof_binding=restart_binding(spec,raw['job_id'],gpu)),world)
        del base,model,opt,scaler;gc.collect();torch.cuda.empty_cache()
        checks['stream_replay']=R.gather(B.stream_replay(spec,device,rank,world),world)
        checks['actual_model_continuation']=R.gather(real_boundary(ctx,spec,output,device,rank,world),world)
        checks['profile']=R.gather(B.profile(device,rank,world),world)
        checks['software']=R.root_call(lambda:software_probe(ctx,output),rank,world)
        proof=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))
        for arm in COUNTS:raw['models'][arm]=B.run_arm(output,spec,arm,device,rank,world)
        checks['metrics']=R.root_call(lambda:metric_probe(ctx),rank,world)
        raw['verification_memory']=R.gather(proof,world)
        raw['memory']=R.gather(dict(rank=rank,host=dict(memory(),sampled_process_tree_peak=sampler.peak,samples=sampler.samples)),world)
        raw['storage']=R.root_call(lambda:dict(probe_bytes=P.used_bytes(Path(output)/'probes'),source_bytes=P.used_bytes(Path(output)/'source')),rank,world)
        raw['compiled_execution']=R.gather(ctx.execution.evidence(),world)
        raw['peers']=R.PEERS
        audit=time.monotonic()
        for _ in range(2):R.all_call(lambda:P.load(output,worker=True),world)
        P.load_launch(output,worker=True)
        # Actual accounting reads, while this allocation is still RUNNING, are
        # timed separately; production admission later requires COMPLETED/0.
        from . import submission as submit
        rows={row['phase']:row['job'] for row in submit.journal(output,'pipeline')}
        states=R.root_call(lambda:submit.job_states({rows['prepare'],rows['benchmark']}),rank,world)
        if states!={rows['prepare']:'COMPLETED',rows['benchmark']:'RUNNING'}:raise ValueError('Unexpected actual benchmark/preparation accounting state')
        R.root_call(lambda:submit.allocation_identity({rows['prepare']:'prepare'},launch),rank,world)
        R.root_call(lambda:submit.allocation_identity({rows['benchmark']:'benchmark'},launch,required_state='RUNNING'),rank,world)
        raw['admission_audit_seconds']=max(R.gather(time.monotonic()-audit,world))
        raw['admission_audit_operations']=['prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads']
        raw['process_entry_seconds']=R.ENTRY_SECONDS
        if R.stopping(device,world):raise TimeoutError('Incomplete actual benchmark')
        raw.update(complete=True,seconds=max(R.gather(time.monotonic()-start,world)))
        from .evidence import validate
        R.all_call(lambda:validate(P.hashed(raw),spec,launch,packet_root=output),world)
        raw['admission_audit_seconds']=max(R.gather(time.monotonic()-audit,world))
        raw['memory']=R.gather(dict(rank=rank,host=sampler.stop()),world)
        raw['seconds']=max(R.gather(time.monotonic()-start,world))
        R.all_call(lambda:validate(P.hashed(raw),spec,launch,packet_root=output),world)
    except BaseException as error:
        raw.update(complete=False,error=type(error).__name__+': '+str(error),seconds=time.monotonic()-start)
        R.root_call(lambda:P.write(Path(output)/'benchmark.json',P.hashed(raw)),rank,world);raise
    finally:sampler.stop()
    R.root_call(lambda:P.write(Path(output)/'benchmark.json',P.hashed(raw)),rank,world)
    return raw
