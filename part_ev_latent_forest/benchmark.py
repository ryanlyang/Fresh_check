"""Disposable real-stream evidence; never a production initialization."""
import gc
from copy import deepcopy
import multiprocessing
import os
import queue
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from part_ev_fullscale.data import build_loader,shutdown_loader
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state,atomic_torch_save,trusted_load
from part_ev_screen.data import batch_fingerprint,finite_validation_loader
from part_ev_screen.precision import model_precision
from . import protocol as P,runtime as R,verification as V,restart as S,diagnostics as D
from .config import POLICY,COUNTS,SCHEMA,TASK
from .engine import validate,initial_state,atomic_predictions,publish_chunk,read_chunk
from .retention import CheckpointStore
from .precision import audit_precision
from .metrics import classification_metrics

def stress_batch(kind):
    raw=R.fixed_batch(512,128)
    if kind=='duplicate_geometry':
        raw[0]['pf_features'][:,15:17]=raw[0]['pf_features'][:,15:17,:1]
        raw[0]['pf_features'][:,11]=torch.linspace(-1.,1.,128)
        raw[0]['pf_features'][:,13]=torch.linspace(1.,-1.,128)
    elif kind=='mixed_multiplicity':
        counts=torch.tensor([1,2,17,65,97,128])[torch.arange(512)%6]
        raw[0]['pf_mask']=torch.arange(128)[None,None,:]<counts[:,None,None]
    elif kind not in ('root_alpha_low','root_alpha_high'):raise ValueError('Unknown forest stress case')
    return raw


def checkpoint_trials(*args):
    rows=[checkpoint_probe(*args) for _ in range(3)]
    result=dict(rows[-1],samples=rows)
    for key in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds','restart_bytes','weights_bytes'):
        result[key]=max(r[key] for r in rows)
    return result

def replay_timing(spec):
    result={}
    for split in ('train','val'):
        loader,_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
        try:
            iterator=iter(loader)
            for _ in range(20):next(iterator)
            windows=[]
            for count in (64,128,64):
                start=time.monotonic()
                for _ in range(count):
                    if R.stopped():raise TimeoutError('Incomplete replay-only cost evidence')
                    next(iterator)
                windows.append(dict(batches=count,seconds=time.monotonic()-start))
            result[split+'_windows']=windows
            result[split+'_seconds_per_batch']=max(r['seconds']/r['batches'] for r in windows)
        finally:shutdown_loader(loader)
    return result

def _cold_child(output,arm,result_queue):
    try:
        launch=P.load_launch(output,worker=True);spec=P.load(output,worker=True)
        device,_=R.setup(launch);model,opt,scaler=R.fresh(arm,device)
        loader,_=build_loader('train',spec['inventory'],512,workers=2,seed=101)
        try:
            raw=next(iter(loader));values,_=R.tensors(raw,device);R.synchronize(device)
            result_queue.put(dict(passed=True,first_batch_sha256=batch_fingerprint(raw),
                initial_parameter_sha256=R.parameter_digest(model),events=len(values[0])))
        finally:shutdown_loader(loader)
    except BaseException as error:result_queue.put(dict(passed=False,error=repr(error)))

def cold_probe(output,arm):
    context=multiprocessing.get_context('spawn');channel=context.Queue(maxsize=1)
    child=context.Process(target=_cold_child,args=(str(output),arm,channel));start=time.monotonic();child.start()
    try:
        while True:
            if R.stopped():raise TimeoutError('Cold-start probe stopped')
            try:row=channel.get(timeout=1);break
            except queue.Empty:
                if not child.is_alive():raise ValueError('Cold child exited without evidence')
        child.join(timeout=30)
        if child.exitcode!=0 or row.get('passed') is not True:raise ValueError('Cold child failed: '+str(row))
        return dict(row,seconds=time.monotonic()-start,from_process_entry=True)
    finally:
        if child.is_alive():child.terminate();child.join(timeout=10)
        channel.close();channel.join_thread()

def stream_replay(spec,device,output):
    owner=nn.Identity();rng=capture_rank_state(owner);records={};loaders=[]
    def create(split):
        loader,_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
        loaders.append(loader);return loader,iter(loader)
    try:
        for split in ('train','val'):
            loader,iterator=create(split)
            hashes=[batch_fingerprint(next(iterator)) for _ in range(3)]
            generator=loader.generator.get_state().clone();shutdown_loader(loaders.pop())
            loader,iterator=create(split)
            for _ in range(2):next(iterator)
            observed=batch_fingerprint(next(iterator))
            if observed!=hashes[2] or not torch.equal(loader.generator.get_state(),generator):
                raise ValueError('Actual ROOT stream continuation changed: '+split)
            records[split]=dict(passed=True,replayed=2,next_input_sha256=observed,
                reference_input_sha256=hashes[2],private_generator_exact=True,workers=2,batch=512)
            shutdown_loader(loaders.pop())
    finally:
        for loader in loaders:shutdown_loader(loader)
        restore_rank_state(owner,rng)
    return dict(passed=True,splits=records,real_root_stream=True,
                model_continuation=stream_model_probe(spec,device,output))


def stream_model_probe(spec,device,output,*,audit_health=True):
    """Actual two-loader replay across a diagnostic FP32 validation boundary."""
    from .config import PARITY
    model,opt,scaler=R.fresh('forest',device);loaders={}
    state=initial_state();state['probe_validation_batches']=0
    authority=dict(probe='actual_root_train_val_model_v1',diagnostic_validation_batches=1)
    def make():
        for split in ('train','val'):loaders[split],_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
        return {name:iter(loader) for name,loader in loaders.items()}
    def snapshot():
        return S.snapshot(model,opt,scaler,state,authority,loader_generators={k:v.generator.get_state() for k,v in loaders.items()})
    def update(iterators,count):
        rows=[];validation_hash=None
        if state['phase']=='validation_pending':
            raw=next(iterators['val']);validation_hash=batch_fingerprint(raw);values,y=R.tensors(raw,device)
            model.eval()
            with torch.no_grad(),model_precision(model,device,training=False):pred=model(*values)
            if not bool(pred.isfinite().all()):raise ValueError('Nonfinite actual ROOT validation boundary')
            state['probe_validation_batches']+=1;state['phase']='train'
        for index in range(count):
            if R.stopped():raise TimeoutError('Incomplete actual-stream model continuation')
            raw=next(iterators['train']);values,y=R.tensors(raw,device)
            if len(y)!=512:raise ValueError('Actual-stream continuation needs global 512')
            row=R.step(model,opt,scaler,values,y,state['step'],amp=device.type=='cuda',audit=audit_health and index==0)
            if row['diagnostics']:state['last_health']=deepcopy(row['diagnostics'])
            state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=row['skipped']
            state['successful_updates']=state['step']-state['amp_skipped_steps']
            rows.append(dict(input_sha256=batch_fingerprint(raw),**{k:row[k] for k in ('loss','skipped','lookahead','scale','learning_rate')}))
        return rows,validation_hash
    try:
        iterators=make();update(iterators,3);state['phase']='validation_pending'
        saved=snapshot();path=Path(output)/'probes/root_resume.pt';atomic_torch_save(saved,path)
        disk=trusted_load(path);S.compare(disk,saved,exact=True)
        from .observations import raw_capture
        with raw_capture() as reference_raw:reference,reference_validation=update(iterators,3)
        expected=snapshot()
    finally:
        for loader in loaders.values():shutdown_loader(loader)
        loaders.clear()
    del model,opt,scaler
    model,opt,scaler=R.fresh('forest',device)
    state=S.restore(disk,model,opt,scaler,authority,apply_rng=False)
    try:
        iterators=make();R.replay(iterators['train'],state['train_batches_consumed']);R.replay(iterators['val'],state['probe_validation_batches'])
        for split,loader in loaders.items():S.compare(loader.generator.get_state(),disk['loader_generators'][split],exact=True)
        S.restore_rng_modes(model,disk)
        from .observations import raw_capture
        with raw_capture() as actual_raw:actual,actual_validation=update(iterators,3)
        observed=snapshot();errors={}
        from .health import comparison_raw
        with comparison_raw(actual_raw,reference_raw):S.compare(observed,expected,errors=errors)
        if actual_validation!=reference_validation:raise ValueError('Actual validation cursor/RNG replay changed')
        for a,b in zip(actual,reference):
            if any(a[k]!=b[k] for k in ('input_sha256','skipped','lookahead','scale','learning_rate')):raise ValueError('ROOT input/discrete continuation changed')
            if abs(a['loss']-b['loss'])>min(PARITY['loss_absolute'],PARITY['loss_atol']+PARITY['loss_rtol']*abs(b['loss'])):raise ValueError('ROOT model continuation loss bound')
        return dict(passed=True,updates=3,replayed=3,full_state=True,exact_restore=True,private_generator_exact=True,
            health_compared=bool(audit_health and observed['state']['last_health'] is not None and expected['state']['last_health'] is not None),
            actual_health=observed['state']['last_health'],reference_health=expected['state']['last_health'],
            validation_boundary=True,validation_batches=1,validation_input_sha256=actual_validation,
            reference_validation_input_sha256=reference_validation,first_input_sha256=actual[0]['input_sha256'],
            reference_input_sha256=reference[0]['input_sha256'],**errors)
    finally:
        for loader in loaders.values():shutdown_loader(loader)

def timed_training(model,opt,scaler,iterator,device,*,warmup,steps,windows,audit=True,full128=False,stress_raw=None):
    if sum(windows)!=steps:raise ValueError('Complete timing windows required')
    fixed=(stress_raw if stress_raw is not None else R.fixed_batch(512,128)) if full128 else None
    rows=[];history=[];warm=[];window_start=None;window_index=0;count=0;initial_health=None
    initial_scale=scaler.get_scale();initial_growth=scaler.state_dict().get('_growth_tracker',0)
    initial_lookahead=opt.step_counter;precision=None;first_fetch=0.;first_hash=None
    for i in range(warmup+steps):
        if R.stopped():raise TimeoutError('Benchmark internal deadline/stop before complete evidence')
        if i==warmup:
            R.synchronize(device);window_start=time.monotonic();measured_start=window_start
            start_lookahead=opt.step_counter;start_scale=scaler.get_scale();start_growth=scaler.state_dict().get('_growth_tracker',0)
        fetch_start=time.monotonic()
        raw=fixed if full128 else next(iterator)
        if i==0:first_fetch=time.monotonic()-fetch_start
        if i==0:first_hash=batch_fingerprint(raw)
        values,y=R.tensors(raw,device)
        if len(y)!=512:raise ValueError('Timing requires global batch 512')
        result=R.step(model,opt,scaler,values,y,i,audit=audit and i==0)
        record={k:v for k,v in result.items() if k not in ('precision','diagnostics')}
        record['attempt']=i+1
        if i==0:precision=result['precision'];initial_health=result['diagnostics']
        if i<warmup:warm.append(record)
        else:
            history.append(record);count+=1
            if count==windows[window_index]:
                R.synchronize(device);seconds=time.monotonic()-window_start
                rows.append(dict(steps=count,seconds=seconds,host=D.memory()))
                R.log('benchmark_window',completed=len(history),steps=steps,seconds=seconds)
                window_index+=1;count=0;window_start=time.monotonic()
        if (i+1)%100==0:R.log('benchmark_training',attempt=i+1,loss=result['loss'])
    R.synchronize(device)
    return dict(warmup=warmup,warmup_history=warm,measured_steps=steps,attempts=history,windows=rows,
        initial_scale=initial_scale,initial_lookahead=initial_lookahead,
        initial_growth_tracker=initial_growth,measured_initial_growth_tracker=start_growth,
        measured_initial_scale=start_scale,measured_initial_lookahead=start_lookahead,
        final_scale=scaler.get_scale(),final_lookahead=opt.step_counter,
        seconds=sum(r['seconds'] for r in rows),elapsed_seconds=time.monotonic()-measured_start,
        skips=sum(r['skipped'] for r in history),global_batch=512,precision=precision,initial_health=initial_health,
        first_fetch_seconds=first_fetch,first_batch_sha256=first_hash)

def inference(model,device):
    model.eval();result={}
    with torch.no_grad(),model_precision(model,device,training=False):
        for name,batch,warm,steps in (('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)):
            values,_=R.tensors(R.fixed_batch(batch,128),device)
            for _ in range(warm):model(*values)
            R.synchronize(device);start=time.monotonic()
            event_start=torch.cuda.Event(enable_timing=True);event_end=torch.cuda.Event(enable_timing=True)
            event_start.record()
            with audit_precision(model,expected_dtype=torch.float32) as trace:
                for _ in range(steps):
                    if R.stopped():raise TimeoutError('Incomplete inference evidence')
                    if not bool(model(*values).isfinite().all()):raise ValueError('Nonfinite inference')
            event_end.record();R.synchronize(device)
            seconds=time.monotonic()-start;event_seconds=event_start.elapsed_time(event_end)/1000
            result[name]=dict(batch=batch,particles=128,warmup=warm,steps=steps,
                seconds=seconds,cpu_wall_seconds=seconds,events_per_second=batch*steps/seconds,
                resident_cuda_event_seconds=event_seconds,resident_cuda_event_mean_ms=1000*event_seconds/steps,
                precision=trace)
    return result

def checkpoint_probe(model,opt,scaler,training,loaders,output,device):
    directory=Path(output)/'probes/io';store=CheckpointStore(directory,'disposable_io')
    state=initial_state();all_history=training['warmup_history']+training['attempts']
    state.update(step=len(all_history),successful_updates=sum(1-r['skipped'] for r in all_history),
        amp_skipped_steps=sum(r['skipped'] for r in all_history),train_batches_consumed=len(all_history))
    auth=dict(probe='disposable_io');R.synchronize(device);start=time.perf_counter()
    # The production save path also rechecks frozen source and remaining space.
    # Include that cost rather than extrapolating only torch.save.
    P.check_storage(P.load_launch(output),production=True)
    payload=S.snapshot(model,opt,scaler,state,auth,
                       loader_generators={k:v.generator.get_state() for k,v in loaders.items()})
    entry=store.publish(payload);write=time.perf_counter()-start
    start=time.perf_counter();saved=store.load()
    with torch.no_grad():next(model.parameters()).add_(1)
    S.restore(saved,model,opt,scaler,auth);R.synchronize(device);read=time.perf_counter()-start
    S.compare(saved,payload,exact=True)
    start=time.perf_counter();path=directory/'weights.pt'
    atomic_torch_save(dict(model=S.cpu_copy(model.state_dict())),path);P.sync_directory(path.parent)
    weight_write=time.perf_counter()-start;start=time.perf_counter()
    model.load_state_dict(trusted_load(path)['model'],strict=True);R.synchronize(device)
    weight_load=time.perf_counter()-start
    return dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,
        restart_seconds=write,load_seconds=read,weights_seconds=weight_write,weights_load_seconds=weight_load,
        restart_bytes=(directory/entry['file']).stat().st_size,weights_bytes=path.stat().st_size,
        restart_sha256=entry['sha256'],weights_sha256=P.sha(path))

def finite_file_probe(model,spec,output,device):
    directory=Path(output)/'probes/io';record=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])[0]
    start=time.monotonic();scores=[];labels=[];model.eval();first=None
    with torch.no_grad(),model_precision(model,device,training=False):
        for batch in finite_validation_loader(spec['inventory'],record):
            if R.stopped():raise TimeoutError('Incomplete finite-file probe')
            if first is None:first=time.monotonic()-start
            xs,y=R.tensors(batch,device);R.input_health(xs,y);pred=model(*xs).float()
            if not bool(pred.isfinite().all()):raise ValueError('Nonfinite finite-file predictions')
            scores.append(pred.cpu().numpy());labels.append(y.cpu().numpy())
    processing=time.monotonic()-start;a,y=np.concatenate(scores),np.concatenate(labels)
    if len(y)!=100000 or record['num_entries']!=100000:raise ValueError('Finite probe must cover one complete 100k file')
    directory=directory/'prediction';path=directory/'file_00.npz'
    contract=dict(probe='finite_authenticated_prediction_v1',model_sha256=R.parameter_digest(model))
    start=time.monotonic();publish_chunk(directory,0,record,contract,a,y);write=time.monotonic()-start
    start=time.monotonic()
    saved_a,saved_y=read_chunk(directory,0,record,contract)
    if not np.array_equal(a,saved_a) or not np.array_equal(y,saved_y):raise ValueError('Prediction roundtrip differs')
    return dict(passed=True,events=len(y),file=record,reader='native_finite_file_workers0',
        first_fetch_seconds=first,processing_seconds=processing,write_seconds=write,
        read_seconds=time.monotonic()-start,bytes=path.stat().st_size,sha256=P.sha(path))

def _metric_child(events,result_queue):
    """Fresh CPU address space: HWM must not include previous ROOT/GPU probes."""
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        start=time.monotonic();rng=np.random.default_rng(771)
        scores=rng.standard_normal((events,10),dtype=np.float32);labels=np.arange(events,dtype=np.int64)%10
        result=classification_metrics(scores,labels,rejection=True)
        if result['events']!=events:raise ValueError('Metric reducer fixture incomplete')
        result_queue.put(dict(passed=True,events=events,seconds=time.monotonic()-start,host=D.memory(),
            isolated_cpu_process=True,fixture='synthetic_logits_only_no_independent_test_access'))
    except BaseException as exc:result_queue.put(dict(passed=False,error=f'{type(exc).__name__}: {exc}'))


def metric_probe(*,events=5000000):
    context=multiprocessing.get_context('spawn');result_queue=context.Queue(maxsize=1)
    process=context.Process(target=_metric_child,args=(events,result_queue));start=time.monotonic()
    process.start()
    try:
        while True:
            if R.stopped():raise TimeoutError('Metric probe stopped before completion')
            try:row=result_queue.get(timeout=1);break
            except queue.Empty:
                if not process.is_alive():raise ValueError('CPU metric process died without complete evidence')
        process.join(timeout=10)
        if process.exitcode!=0 or not row['passed']:raise ValueError('CPU metric probe failed: '+str(row))
        row['seconds']=time.monotonic()-start  # Includes process startup/teardown.
        return row
    finally:
        if process.is_alive():process.terminate();process.join(timeout=10)
        result_queue.close();result_queue.join_thread()

def run_arm(output,spec,launch,arm,device):
    gc.collect();torch.cuda.empty_cache();cold_evidence=cold_probe(output,arm);cold=time.monotonic()
    model,opt,scaler=R.fresh(arm,device);initial=R.parameter_digest(model);loaders={}
    if initial!=spec['initial_parameter_sha256'][arm]:raise ValueError('Fresh benchmark initialization changed')
    try:
        for split in ('train','val'):loaders[split],_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
        iterator,val=iter(loaders['train']),iter(loaders['val']);R.seed_everything(101)
        cold_seconds=time.monotonic()-cold
        torch.cuda.reset_peak_memory_stats(device)
        sampler=D.HostSampler();sampler.start()
        training=timed_training(model,opt,scaler,iterator,device,warmup=20,steps=4200,windows=POLICY['windows'])
        io=checkpoint_trials(model,opt,scaler,training,loaders,output,device) if arm=='forest' else None
        # Real stream/loading and each arm's full computation are timed.
        validation=validate(model,val,device,128000,audit=True)
        if validation is None:raise TimeoutError('Incomplete validation measurement')
        active_output_max=float(model.mod.latent_forest.output.weight.detach().abs().max()) if arm=='forest' else None
        if arm=='forest' and not active_output_max>0:raise ValueError('Full-shape benchmark requires an active nonzero head')
        trimmer=model.mod.trimmer
        native_trim=trimmer.enabled;trimmer.enabled=False
        stress=timed_training(model,opt,scaler,None,device,warmup=10,steps=40,windows=[40],audit=True,full128=True)
        inference_evidence=inference(model,device)
        adversarial={}
        if arm=='forest':
            state=initial_state();history=training['warmup_history']+training['attempts']+stress['warmup_history']+stress['attempts']
            state.update(step=len(history),train_batches_consumed=len(history),amp_skipped_steps=sum(r['skipped'] for r in history))
            state['successful_updates']=state['step']-state['amp_skipped_steps']
            for kind in ('duplicate_geometry','mixed_multiplicity','root_alpha_low','root_alpha_high'):
                R.log('pathological_stress_begin',kind=kind,global_batch=512,particles=128)
                authority={'probe':'stress_restore_only'}
                saved=S.snapshot(model,opt,scaler,state,authority)
                if kind.startswith('root_alpha_'):
                    with torch.no_grad():
                        head=model.mod.latent_forest
                        head.alpha_score.weight.zero_();head.alpha_score.bias.fill_(-100 if kind.endswith('low') else 100)
                        head.root_score.weight.fill_(10.)
                adversarial[kind]=timed_training(model,opt,scaler,None,device,warmup=10,steps=40,windows=[40],full128=True,stress_raw=stress_batch(kind))
                # Stress alterations are disposable; restore all optimizer/RNG/modes
                # directly and exactly, without interpreting a scientific cursor.
                state=S.restore(saved,model,opt,scaler,authority)
                S.compare(S.snapshot(model,opt,scaler,state,authority),saved,exact=True)
                adversarial[kind]['full_state_restored']=True
                del saved
        freed=[];xs,yy=R.tensors(R.fixed_batch(512,128),device)
        for i in range(4):
            R.step(model,opt,scaler,xs,yy,i);opt.zero_grad(set_to_none=True);gc.collect();R.synchronize(device)
            freed.append(torch.cuda.memory_allocated(device))
        del xs,yy
        trimmer.enabled=native_trim
        finite=finite_file_probe(model,spec,output,device) if arm=='forest' else None
        for loader in loaders.values():shutdown_loader(loader)
        replay_cost=replay_timing(spec) if arm=='forest' else None
        host=sampler.stop()
        peaks=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device),host=host)
        return dict(arm=arm,parameters=COUNTS[arm],initial_parameter_sha256=initial,
            cold_start_seconds=max(cold_evidence['seconds'],cold_seconds+training['first_fetch_seconds']),cold_probe=cold_evidence,freed_live_bytes=freed,
            training=training,stress=stress,validation=validation,inference=inference_evidence,
            memory=peaks,io=io,finite_file=finite,replay_timing=replay_cost,adversarial=adversarial,active_output_max=active_output_max)
    finally:
        if 'sampler' in locals():sampler.stop()
        for loader in loaders.values():shutdown_loader(loader)
        del model,opt,scaler;gc.collect();torch.cuda.empty_cache()

def transaction_probe(output):
    directory=Path(output)/'probes/transactions';store=CheckpointStore(directory,'probe')
    for step in (1,2,3):
        payload=dict(state=dict(initial_state(),step=step),model={'x':torch.tensor(float(step))})
        store.publish(payload)
    if len(list((directory/'restart').glob('*.pt')))!=2:raise ValueError('Unbounded restart retention')
    def fault(label):
        if label=='before_pointer':raise RuntimeError('injected crash')
    store.event=fault
    try:store.publish(dict(state=dict(initial_state(),step=4),model={'x':torch.tensor(4.)}))
    except RuntimeError:pass
    else:raise ValueError('Crash fixture did not execute')
    store.event=lambda _:None
    if store.load()['state']['step']!=3:raise ValueError('Uncommitted state was promoted')
    store.reclaim()
    points=('before_payload','after_payload','before_pointer','after_pointer','after_reclaim')
    for point in points:
        root=directory/point;transaction=CheckpointStore(root,'transaction')
        pending=initial_state();pending.update(step=20000,phase='validation_pending')
        transaction.publish(dict(state=pending,model={'probe':torch.tensor(1.)}))
        selected=root/'selected/check_01.pt';atomic_torch_save({'probe':torch.tensor(2.)},selected)
        check=root/'validation/check_01.json';P.write(check,P.hashed(dict(check=1,probe=True)))
        committed=deepcopy(pending);committed.update(validated_checks=1,phase='train',best_file='selected/check_01.pt',
            best_checkpoint_sha256=P.sha(selected),checks=[dict(file='validation/check_01.json',sha256=P.sha(check))])
        def inject(label):
            if label==point:raise RuntimeError('transaction crash')
        transaction.event=inject
        try:transaction.publish(dict(state=committed,model={'probe':torch.tensor(2.)}))
        except RuntimeError:pass
        else:raise ValueError('Transaction fault did not execute')
        transaction.event=lambda _:None
        expected=1 if point in ('after_pointer','after_reclaim') else 0
        if transaction.load()['state']['validated_checks']!=expected:raise ValueError('Validation commit point changed')
        transaction.reclaim()
        if selected.exists()!=bool(expected) or check.exists()!=bool(expected):
            raise ValueError('Validation/selected orphan reconciliation failed')
    # Synthetic metadata only: verify the post-budget finalizer never needs a loader.
    from .engine import finalize
    root=directory/'completion';state=initial_state();refs=[];production='a'*64
    for i in range(1,51):
        path=root/f'validation/check_{i:02d}.json'
        P.write(path,P.hashed(dict(check=i,step=20000*i,events=1280000,task=TASK,
            production_sha256=production,source_sha256='b'*64,science_sha256='c'*64,model_state_sha256='d'*64,accuracy=.1+i*.001)))
        refs.append(dict(file=path.relative_to(root).as_posix(),sha256=P.sha(path)))
    selected=root/'selected/check_50.pt';atomic_torch_save({'synthetic_transaction':True},selected)
    state.update(step=1000000,successful_updates=1000000,validated_checks=50,train_batches_consumed=1000000,
        validation_batches_consumed=125000,phase='complete',checks=refs,best_accuracy=.1+50*.001,
        best_check=50,best_file='selected/check_50.pt',best_checkpoint_sha256=P.sha(selected))
    final_store=CheckpointStore(root,production);final_store.publish(dict(state=state,model={'probe':torch.tensor(1.)}))
    fixture_spec=dict(content_hash=production,source_sha256='b'*64,science_sha256='c'*64)
    finalize(root,final_store,state,fixture_spec);before=P.sha(root/'training_complete.json')
    finalize(root,final_store,state,fixture_spec)
    if P.sha(root/'training_complete.json')!=before:raise ValueError('Post-budget finalization not idempotent')
    from .engine import verify_history,evaluation_metrics
    completion_rejections=[]
    for key,value in (('step',999999),('validated_checks',49),('validation_batches_consumed',122500),
                      ('successful_updates',999999),('best_check',1),('phase','train')):
        short=deepcopy(state);short[key]=value
        try:verify_history(root,short,fixture_spec,complete=True)
        except ValueError:completion_rejections.append(key)
        else:raise ValueError('Completion gate admitted forged '+key)
    directory=root/'prediction_gate';records=[dict(name='synthetic_gate_fixture',num_entries=10)]
    contract=dict(checkpoint_sha256='b'*64);a=np.zeros((10,10),np.float32);y=np.arange(10,dtype=np.int64)
    atomic_predictions(directory/'file_00.npz',a,y)
    P.write(directory/'file_00.json',P.hashed(dict(contract=dict(contract,file=records[0]),sha256=P.sha(directory/'file_00.npz'),
        events=10,logits_shape=[10,10],logits_dtype='float32',labels_dtype='int64')))
    evaluation_rejections=[]
    for label,identity in [('incomplete_population',contract),('wrong_checkpoint',dict(checkpoint_sha256='c'*64))]:
        try:evaluation_metrics(directory,records,identity)
        except ValueError:evaluation_rejections.append(label)
        else:raise ValueError('Evaluation gate admitted '+label)
    atomic_predictions(directory/'file_00.npz',a+1,y)
    try:evaluation_metrics(directory,records,contract)
    except ValueError:evaluation_rejections.append('changed_prediction_chunk')
    else:raise ValueError('Evaluation gate admitted altered predictions')
    from .engine import recover_chunk,reclaim_prediction_temporaries
    prediction_points=('before_prediction_intent','after_prediction_intent','after_prediction_replace','after_prediction_commit')
    for point in prediction_points:
        folder=root/'prediction_transactions'/point
        def crash(label):
            if label==point:raise RuntimeError('prediction crash')
        try:publish_chunk(folder,0,records[0],contract,a,y,event=crash)
        except RuntimeError:pass
        else:raise ValueError('Prediction transaction crash did not execute')
        recovered=recover_chunk(folder,0,records[0],contract)
        if recovered is None:
            reclaim_prediction_temporaries(folder);publish_chunk(folder,0,records[0],contract,a,y)
        if not np.array_equal(read_chunk(folder,0,records[0],contract)[0],a):raise ValueError('Prediction recovery changed payload')
        if len(list(folder.glob('*.npz')))!=1 or list(folder.glob('*.tmp')) or list(folder.glob('*.pending.json')):
            raise ValueError('Prediction recovery retained duplicate/uncommitted payloads')
    return dict(passed=True,two_generations=True,atomic_pointer=True,orphan_reconciled=True,
        validation_crash_points=list(points),validation_selection_transaction=True,
        completion_idempotent=True,completion_rejections=completion_rejections,evaluation_rejections=evaluation_rejections,
        prediction_crash_points=list(prediction_points),prediction_intent_recovery=True,
        fixture='synthetic_transaction_metadata_not_training_results')


def submission_probe(output):
    """Exercise controller safety with an explicitly fake scheduler, no jobs."""
    from unittest.mock import patch
    from . import submission as submit
    root=Path(output)/'probes/controller';launch=dict(content_hash='d'*64,account='fixture_only',
        python='/fixture/not_executed',output=str(root),auto_production=True)
    cases=[];calls=[]
    def acknowledged(argv,**kw):calls.append(argv);return str(900+len(calls))
    previous=None
    with patch.object(submit,'command',side_effect=acknowledged):
        for phase in ('prepare','benchmark','summary','dispatch'):
            dependency=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous
            previous=submit.submit_one(root,launch,phase,prefix='pipeline',dependency=dependency)
        if [r['phase'] for r in submit.journal(root,'pipeline')]!=['prepare','benchmark','summary','dispatch']:
            raise ValueError('Initial dispatcher missing')
        cases.append('initial_dispatch_dependency')
        try:submit.submit_one(root,launch,'prepare',prefix='pipeline')
        except ValueError:cases.append('duplicate_rejected')
        else:raise ValueError('Duplicate controller submit accepted')
    unknown=root/'unknown'
    with patch.object(submit,'command',return_value='ambiguous_ack') as fake:
        for _ in range(2):
            try:submit.submit_one(unknown,launch,'prepare',prefix='pipeline')
            except ValueError:pass
            else:raise ValueError('Unknown acknowledgement accepted')
        if fake.call_count!=1:raise ValueError('Unknown intent blindly retried')
        cases.append('unknown_intent_no_retry')
    return dict(passed=True,cases=cases,source_sha256=P.verify_snapshot(output),
        fixture='fake_slurm_controller_only_not_hardware_or_scheduler_proof')

def run(output,spec,launch,device,runtime):
    output=Path(output);start=time.monotonic();R.DEADLINE=min(R.DEADLINE,start+POLICY['max_seconds'])
    sampler=D.HostSampler().start();torch.cuda.reset_peak_memory_stats(device)
    evidence=dict(schema=SCHEMA,job_id=os.environ.get('SLURM_JOB_ID'),complete=False,campaign_sha256=spec['content_hash'],
        launch_sha256=launch['content_hash'],science_sha256=spec['science_sha256'],
        source_sha256=spec['source_sha256'],data_contents_sha256=spec['data_contents_sha256'],
        environment_sha256=P.digest(spec['environment']),parameters=COUNTS,runtime=runtime,models={},checks={})
    try:
        checks=evidence['checks'];checks['math']=V.math_checks(device)
        checks['identity_fp32']=V.identity(device);checks['identity_amp']=V.identity(device,amp=True)
        checks['active_fp32']=V.active(device);checks['active_amp']=V.active(device,amp=True)
        checks['execution']=V.execution(device);checks['failure_detection']=V.failures(device)
        checks['overflow']=V.overflow(device)
        model,opt,scaler,checks['learning']=V.learning(device)
        checks['restart']=S.probe(model,opt,scaler,device,output/'probes/restart',learning=checks['learning'])
        del model,opt,scaler;gc.collect();torch.cuda.empty_cache()
        checks['stream_replay']=stream_replay(spec,device,output)
        checks['retention']=transaction_probe(output);checks['submission']=submission_probe(output);checks['profile']=D.profile(device)
        proof_memory=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))
        gc.collect();torch.cuda.empty_cache()
        for arm in COUNTS:evidence['models'][arm]=run_arm(output,spec,launch,arm,device)
        checks['metrics']=metric_probe()
        if P.used_bytes(output/'probes')>POLICY['benchmark_bytes']:
            raise ValueError('Disposable probes exceed reviewed storage ceiling')
        evidence['storage']=dict(probe_bytes=P.used_bytes(output/'probes'),
            source_bytes=P.used_bytes(output/'source'),output_bytes=P.used_bytes(output))
        evidence['storage']['remaining']=P.check_storage(launch,production=True)
        evidence['memory']=dict(allocated=max([proof_memory['allocated']]+[r['memory']['allocated'] for r in evidence['models'].values()]),
            reserved=max([proof_memory['reserved']]+[r['memory']['reserved'] for r in evidence['models'].values()]),
            host=dict(D.memory(),sampled_process_tree_peak=sampler.peak,samples=sampler.samples))
        # Measure the production startup's source/environment/raw-review work.
        # This provisional in-memory record is never published as S3 authority.
        from .evidence import validate as reconstruct
        from .submission import journal,allocation_identity
        audit_start=time.monotonic()
        # load_production rechecks preparation both directly and while deriving
        # production authority. Measure both passes plus its launch check.
        for _ in range(2):
            if P.load(output,worker=True)!=spec:raise ValueError('Preparation changed during audit timing')
        P.load_launch(output,worker=True)
        draft=dict(evidence,complete=True,seconds=time.monotonic()-start)
        reconstruct(P.hashed(draft),spec,launch)
        rows={r['phase']:r['job'] for r in journal(output,'pipeline')}
        allocation_identity({rows['prepare']:'prepare'},launch)
        allocation_identity({rows['benchmark']:'benchmark'},launch,required_state='RUNNING')
        evidence['admission_audit']=dict(seconds=time.monotonic()-audit_start,operations=[
            'prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads'],
            note='Timing only while benchmark RUNNING; S3 still requires authenticated COMPLETED exit 0.')
        evidence['memory']['host']=sampler.stop()
        if R.stopped():raise TimeoutError('Benchmark deadline reached before complete publication')
        evidence.update(complete=True,seconds=time.monotonic()-start)
    except BaseException as exc:
        evidence.update(error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-start)
        P.write(output/'benchmark.json',P.hashed(evidence));raise
    finally:sampler.stop()
    P.write(output/'benchmark.json',P.hashed(evidence));return evidence
