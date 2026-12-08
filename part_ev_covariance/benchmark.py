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
from .engine import validate,initial_state,atomic_predictions
from .retention import CheckpointStore
from .precision import audit_precision
from .metrics import classification_metrics
from .observations import core_health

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


def stream_model_probe(spec,device,output):
    """Actual ROOT replay followed by model/optimizer continuation, not fixtures."""
    from .restart import compare
    from .config import PARITY
    from part_ev_fullscale.data import shutdown_loader
    model,opt,scaler=R.fresh('covariance',device)
    loader,_=build_loader('train',spec['inventory'],512,workers=2,seed=101)
    state=initial_state();iterator=iter(loader);authority=dict(probe='actual_stream_model_v1')
    def update(model,opt,scaler,iterator,state,count):
        rows=[]
        for _ in range(count):
            if R.stopped():raise TimeoutError('Incomplete actual-stream model continuation')
            raw=next(iterator);values,y=R.tensors(raw,device)
            if len(y)!=512:raise ValueError('Actual-stream continuation requires batch 512')
            row=R.step(model,opt,scaler,values,y,state['step'],amp=device.type=='cuda')
            state['step']+=1;state['train_batches_consumed']+=1
            state['amp_skipped_steps']+=row['skipped']
            state['successful_updates']=state['step']-state['amp_skipped_steps']
            rows.append(dict(input_sha256=batch_fingerprint(raw),
                **{k:row[k] for k in ('loss','skipped','lookahead','scale','learning_rate')}))
        return rows
    try:
        update(model,opt,scaler,iterator,state,3)
        saved=S.snapshot(model,opt,scaler,state,authority,loader_generators={'train':loader.generator.get_state()})
        path=Path(output)/'probes/root_resume.pt';atomic_torch_save(saved,path)
        disk=trusted_load(path);compare(disk,saved,exact=True)
        reference=update(model,opt,scaler,iterator,state,3)
        expected=S.snapshot(model,opt,scaler,state,authority,loader_generators={'train':loader.generator.get_state()})
    finally:shutdown_loader(loader)
    del model,opt,scaler
    model,opt,scaler=R.fresh('covariance',device)
    restored=S.restore(disk,model,opt,scaler,authority,apply_rng=False)
    loader,_=build_loader('train',spec['inventory'],512,workers=2,seed=101)
    try:
        iterator=iter(loader);R.replay(iterator,3)
        compare(loader.generator.get_state(),disk['loader_generators']['train'],exact=True)
        S.restore_rng_modes(model,disk)
        actual=update(model,opt,scaler,iterator,restored,3)
        observed=S.snapshot(model,opt,scaler,restored,authority,loader_generators={'train':loader.generator.get_state()})
        errors={};compare(observed,expected,errors=errors)
        for a,b in zip(actual,reference):
            if any(a[k]!=b[k] for k in ('input_sha256','skipped','lookahead','scale','learning_rate')):
                raise ValueError('Actual-stream input/discrete continuation changed')
            if abs(a['loss']-b['loss'])>min(PARITY['loss_absolute'],PARITY['loss_atol']+PARITY['loss_rtol']*abs(b['loss'])):
                raise ValueError('Actual-stream continuation loss bound')
        return dict(passed=True,updates=3,replayed=3,full_state=True,exact_restore=True,
            private_generator_exact=True,first_input_sha256=actual[0]['input_sha256'],
            reference_input_sha256=reference[0]['input_sha256'],**errors)
    finally:shutdown_loader(loader)

def timed_training(model,opt,scaler,iterator,device,*,warmup,steps,windows,audit=True,full128=False):
    if sum(windows)!=steps:raise ValueError('Complete timing windows required')
    rows=[];history=[];warm=[];window_start=None;window_index=0;count=0
    initial_scale=scaler.get_scale();initial_lookahead=opt.step_counter;precision=None;first_fetch=0.;first_hash=None
    for i in range(warmup+steps):
        if R.stopped():raise TimeoutError('Benchmark internal deadline/stop before complete evidence')
        if i==warmup:
            R.synchronize(device);window_start=time.monotonic();measured_start=window_start
            start_lookahead=opt.step_counter;start_scale=scaler.get_scale()
        fetch_start=time.monotonic()
        raw=R.fixed_batch(512,128) if full128 else next(iterator)
        if i==0:first_fetch=time.monotonic()-fetch_start
        if i==0:first_hash=batch_fingerprint(raw)
        values,y=R.tensors(raw,device)
        if len(y)!=512:raise ValueError('Timing requires global batch 512')
        result=R.step(model,opt,scaler,values,y,i,audit=audit and i==0)
        record={k:v for k,v in result.items() if k not in ('precision','diagnostics')}
        record['attempt']=i+1
        if i==0:precision=result['precision']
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
        measured_initial_scale=start_scale,measured_initial_lookahead=start_lookahead,
        final_scale=scaler.get_scale(),final_lookahead=opt.step_counter,
        seconds=sum(r['seconds'] for r in rows),elapsed_seconds=time.monotonic()-measured_start,
        skips=sum(r['skipped'] for r in history),global_batch=512,precision=precision,
        first_fetch_seconds=first_fetch,first_batch_sha256=first_hash)

def inference(model,device):
    model.eval();result={}
    with core_health(),torch.no_grad(),model_precision(model,device,training=False):
        for name,batch,warm,steps in (('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)):
            values,_=R.tensors(R.fixed_batch(batch,128),device)
            for _ in range(warm):model(*values)
            R.synchronize(device);start=time.monotonic()
            with audit_precision(model,expected_dtype=torch.float32) as trace:
                for _ in range(steps):
                    if R.stopped():raise TimeoutError('Incomplete inference evidence')
                    if not bool(model(*values).isfinite().all()):raise ValueError('Nonfinite inference')
            R.synchronize(device)
            result[name]=dict(batch=batch,particles=128,warmup=warm,steps=steps,
                              seconds=time.monotonic()-start,precision=trace)
    return result

def checkpoint_probe(model,opt,scaler,training,loaders,output,device):
    directory=Path(output)/'probes/io';store=CheckpointStore(directory,'disposable_io')
    state=initial_state();all_history=training['warmup_history']+training['attempts']
    state.update(step=len(all_history),successful_updates=sum(1-r['skipped'] for r in all_history),
        amp_skipped_steps=sum(r['skipped'] for r in all_history),train_batches_consumed=len(all_history))
    auth=dict(probe='disposable_io');write_samples=[]
    # The production save path also rechecks frozen source and remaining space.
    # Include that cost rather than extrapolating only torch.save.
    for _ in range(3):
        R.synchronize(device);start=time.monotonic()
        P.check_storage(P.load_launch(output),production=True)
        payload=S.snapshot(model,opt,scaler,state,auth,
                           loader_generators={k:v.generator.get_state() for k,v in loaders.items()})
        entry=store.publish(payload);write_samples.append(time.monotonic()-start)
    write=max(write_samples)
    start=time.monotonic();saved=store.load()
    with torch.no_grad():next(model.parameters()).add_(1)
    S.restore(saved,model,opt,scaler,auth);R.synchronize(device);read=time.monotonic()-start
    S.compare(saved,payload,exact=True)
    path=directory/'weights.pt';weight_samples=[]
    for _ in range(3):
        start=time.monotonic()
        atomic_torch_save(dict(model=S.cpu_copy(model.state_dict())),path);P.sync_directory(path.parent)
        weight_samples.append(time.monotonic()-start)
    weight_write=max(weight_samples);start=time.monotonic()
    model.load_state_dict(trusted_load(path)['model'],strict=True);R.synchronize(device)
    weight_load=time.monotonic()-start
    return dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,
        restart_seconds=write,load_seconds=read,weights_seconds=weight_write,weights_load_seconds=weight_load,
        restart_write_samples=write_samples,weights_write_samples=weight_samples,
        restart_bytes=(directory/entry['file']).stat().st_size,weights_bytes=path.stat().st_size,
        restart_sha256=entry['sha256'],weights_sha256=P.sha(path))

def finite_file_probe(model,spec,output,device):
    directory=Path(output)/'probes/io';record=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])[0]
    start=time.monotonic();scores=[];labels=[];model.eval();first=None
    with core_health() as covariance_health,torch.no_grad(),model_precision(model,device,training=False):
        for batch in finite_validation_loader(spec['inventory'],record):
            if R.stopped():raise TimeoutError('Incomplete finite-file probe')
            if first is None:first=time.monotonic()-start
            xs,y=R.tensors(batch,device);R.input_health(xs,y);pred=model(*xs).float()
            if not bool(pred.isfinite().all()):raise ValueError('Nonfinite finite-file predictions')
            scores.append(pred.cpu().numpy());labels.append(y.cpu().numpy())
    processing=time.monotonic()-start;a,y=np.concatenate(scores),np.concatenate(labels)
    if len(y)!=100000 or record['num_entries']!=100000:raise ValueError('Finite probe must cover one complete 100k file')
    path=directory/'predictions.npz';start=time.monotonic();atomic_predictions(path,a,y);write=time.monotonic()-start
    start=time.monotonic()
    with np.load(path,allow_pickle=False) as saved:
        if not np.array_equal(a,saved['logits']) or not np.array_equal(y,saved['labels']):
            raise ValueError('Prediction roundtrip differs')
    return dict(passed=True,events=len(y),file=record,reader='native_finite_file_workers0',
        covariance_health=covariance_health,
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
    gc.collect();torch.cuda.empty_cache();cold=time.monotonic()
    model,opt,scaler=R.fresh(arm,device);initial=R.parameter_digest(model);loaders={}
    if initial!=spec['initial_parameter_sha256'][arm]:raise ValueError('Fresh benchmark initialization changed')
    try:
        for split in ('train','val'):loaders[split],_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
        iterator,val=iter(loaders['train']),iter(loaders['val']);R.seed_everything(101)
        cold_seconds=time.monotonic()-cold
        torch.cuda.reset_peak_memory_stats(device)
        training=timed_training(model,opt,scaler,iterator,device,warmup=20,steps=4200,windows=POLICY['windows'])
        io=checkpoint_probe(model,opt,scaler,training,loaders,output,device) if arm=='covariance' else None
        # All timings include native and covariance work; no persistent input cache.
        validation=validate(model,val,device,128000,audit=True)
        if validation is None:raise TimeoutError('Incomplete validation measurement')
        V.activate(model);native_trim=model.mod.trimmer.enabled;model.mod.trimmer.enabled=False
        stress=timed_training(model,opt,scaler,None,device,warmup=10,steps=40,windows=[40],audit=True,full128=True)
        settled=[]
        fixed_values,fixed_labels=R.tensors(R.fixed_batch(512,128),device)
        for index in range(4):
            if R.stopped():raise TimeoutError('Incomplete graph-retention evidence')
            R.step(model,opt,scaler,fixed_values,fixed_labels,index,amp=True)
            opt.zero_grad(set_to_none=True);R.synchronize(device)
            settled.append(torch.cuda.memory_allocated(device))
        if max(settled)-min(settled)>64*2**20:raise ValueError('Live graph growth exceeds 64 MiB')
        del fixed_values,fixed_labels
        inference_evidence=inference(model,device)
        model.mod.trimmer.enabled=native_trim
        finite=finite_file_probe(model,spec,output,device) if arm=='covariance' else None
        peaks=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device),
                   host=D.memory(),settled_live_allocated=settled)
        return dict(arm=arm,parameters=COUNTS[arm],initial_parameter_sha256=initial,
            cold_start_seconds=cold_seconds+training['first_fetch_seconds'],
            training=training,stress=stress,validation=validation,inference=inference_evidence,
            memory=peaks,io=io,finite_file=finite)
    finally:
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
            production_sha256=production,accuracy=.1+i*.001)))
        refs.append(dict(file=path.relative_to(root).as_posix(),sha256=P.sha(path)))
    selected=root/'selected/check_50.pt';atomic_torch_save({'synthetic_transaction':True},selected)
    state.update(step=1000000,successful_updates=1000000,validated_checks=50,train_batches_consumed=1000000,
        validation_batches_consumed=125000,phase='complete',checks=refs,best_accuracy=.1+50*.001,
        best_check=50,best_file='selected/check_50.pt',best_checkpoint_sha256=P.sha(selected))
    final_store=CheckpointStore(root,production);final_store.publish(dict(state=state,model={'probe':torch.tensor(1.)}))
    finalize(root,final_store,state,dict(content_hash=production));before=P.sha(root/'training_complete.json')
    finalize(root,final_store,state,dict(content_hash=production))
    if P.sha(root/'training_complete.json')!=before:raise ValueError('Post-budget finalization not idempotent')
    return dict(passed=True,two_generations=True,atomic_pointer=True,orphan_reconciled=True,
        validation_crash_points=list(points),validation_selection_transaction=True,
        completion_idempotent=True,fixture='synthetic_transaction_metadata_not_training_results')

def run(output,spec,launch,device,runtime):
    output=Path(output);start=time.monotonic();R.DEADLINE=min(R.DEADLINE,start+POLICY['max_seconds'])
    evidence=dict(schema=SCHEMA,complete=False,campaign_sha256=spec['content_hash'],
        launch_sha256=launch['content_hash'],science_sha256=spec['science_sha256'],
        source_sha256=spec['source_sha256'],data_contents_sha256=spec['data_contents_sha256'],
        environment_sha256=P.digest(spec['environment']),parameters=COUNTS,runtime=runtime,models={},checks={})
    try:
        evidence.update(input_quality_sha256=spec['input_quality_sha256'],
                        job_id=os.environ.get('SLURM_JOB_ID'))
        checks=evidence['checks'];checks['math']=V.math_checks(device)
        checks['identity_fp32']=V.identity(device);checks['identity_amp']=V.identity(device,amp=True)
        checks['active_fp32']=V.active_parity(device);checks['active_amp']=V.active_parity(device,amp=True)
        checks['boundaries_fp32']=V.boundaries(device);checks['boundaries_amp']=V.boundaries(device,amp=True)
        checks['failure_detection']=V.failures(device)
        checks['adversarial_stress']=V.adversarial_stress(device)
        model,opt,scaler,checks['learning']=V.learning(device)
        checks['restart']=S.probe(model,opt,scaler,device,output/'probes/restart')
        del model,opt,scaler;gc.collect();torch.cuda.empty_cache()
        checks['stream_replay']=stream_replay(spec,device,output)
        checks['retention']=transaction_probe(output);checks['profile']=D.profile(device)
        gc.collect();torch.cuda.empty_cache()
        for arm in COUNTS:evidence['models'][arm]=run_arm(output,spec,launch,arm,device)
        checks['metrics']=metric_probe()
        if P.used_bytes(output/'probes')>POLICY['benchmark_bytes']:
            raise ValueError('Disposable probes exceed reviewed storage ceiling')
        evidence['storage']=dict(probe_bytes=P.used_bytes(output/'probes'),
            source_bytes=P.used_bytes(output/'source'),output_bytes=P.used_bytes(output))
        if R.stopped():raise TimeoutError('Benchmark deadline reached before complete publication')
        evidence.update(complete=True,seconds=time.monotonic()-start)
    except BaseException as exc:
        evidence.update(error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-start)
        P.write(output/'benchmark.json',P.hashed(evidence));raise
    P.write(output/'benchmark.json',P.hashed(evidence));return evidence
