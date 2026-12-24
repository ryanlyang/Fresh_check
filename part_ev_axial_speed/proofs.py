"""Raw numerical comparisons and native complete-state continuation witnesses."""
from copy import deepcopy
import torch
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_screen.precision import model_precision
from .runtime import ExecutionContext

def buffers(model):return {n:x.detach().cpu().clone() for n,x in model.named_buffers()}

def run_function(c,mode,raw,device,*,amp=False,seed=918101):
    x=ExecutionContext(c,mode,'legacy');R=x.runtime
    model=x.model.build_model(trim=False).to(device).train()
    if device.type=='cpu' and torch.distributed.is_initialized() and torch.distributed.get_world_size()>1:
        from part_ev_transformer_sporc.normalization import convert
        convert(model,cpu_equations=True)
    values=c.source('verification').values(raw,device)
    for v in values[:3]:v.requires_grad_()
    geometry=model.pair.geometry(values[2],values[3][:,0])
    R.seed_everything(seed)
    with c.precision.audit_precision(model,expected_dtype=torch.float16 if amp else torch.float32) as precision:
        with model_precision(model,device,training=amp):
            logits=model.forward_core(*values,fixed_geometry=geometry)
            loss=torch.nn.functional.cross_entropy(logits.float(),raw[1]['_label_'].to(device))
        after_forward=buffers(model);rng_forward=capture_rank_state(model)
        with c.precision.backward_phase():loss.backward()
    c.source('precision').validate(precision,str(torch.float16 if amp else torch.float32),
        inventory=c.source('precision').inventory(model),backward=True)
    result=dict(logits=logits.detach().float().cpu(),loss=loss.detach().cpu(),
        gradients={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None},
        input_gradients={n:v.grad.detach().cpu().clone() for n,v in zip(('points','features','vectors'),values[:3])},
        buffers_forward=after_forward,buffers_backward=buffers(model),rng_forward=rng_forward,
        rng_backward=capture_rank_state(model),precision=precision)
    x.model.close(model);return result

def validate_parity(raw,c):
    Q=c.source('packets');S=c.source('restart');a,b=raw['actual'],raw['reference'];amp=raw['amp']
    values=[Q.close(x,y,rtol=.002 if amp else 2e-5,atol=.002 if amp else 2e-6,norm=amp)
        for x,y in zip(a['logits'],b['logits'])]
    Q.close(a['loss'],b['loss'],rtol=.002 if amp else 2e-5,atol=.002 if amp else 2e-6)
    gradients=Q.compare_gradients(a['gradients'],b['gradients'],amp=amp,context=raw['mode'])
    for key in ('points','features','vectors'):
        Q.close(a['input_gradients'][key],b['input_gradients'][key],rtol=.01 if amp else 2e-4,
            atol=.001 if amp else 2e-5,norm=amp)
    for key in ('rng_forward','rng_backward'):S.compare(a[key],b[key],exact=True)
    for key in ('buffers_forward','buffers_backward'):
        if a[key].keys()!=b[key].keys():raise ValueError('Buffer inventory differs')
        for name,value in a[key].items():
            reference=b[key][name]
            if name.endswith(('running_mean','running_var')):
                Q.close(value,reference,rtol=2e-5,atol=2e-6)
            else:S.compare(value,reference,exact=True)
    for r in (a,b):
        S.compare(r['buffers_backward'],r['buffers_forward'],exact=True)
        if len(r['gradients'])!=595:raise ValueError('Every parameter gradient must be present')
        counters=[int(v) for k,v in r['buffers_forward'].items() if k.endswith('num_batches_tracked')]
        if counters!=[1]*12:raise ValueError('Exactly one forward per BN is required')
    return dict(passed=True,gradient_units=len(gradients),
        maximum_forward_ratio=max(r['maximum_tolerance_ratio'] for r in values),
        maximum_gradient_ratio=max(r['maximum_tolerance_ratio'] for r in gradients.values()),
        exact_rng=True,exact_bn_counters=True,exact_per_run_bn_through_backward=True)

def parity_case(c,mode,n,seed,device,*,amp=False,rank=0):
    raw=c.source('fixtures').batch(2,n,seed=seed)
    result=dict(mode=mode,n=n,seed=seed,amp=amp,inputs=raw,
        reference=run_function(c,'nested',raw,device,amp=amp,seed=918101+rank),
        actual=run_function(c,mode,raw,device,amp=amp,seed=918101+rank))
    return result

def independent_math(c):
    model=c.original.model.build_model(trim=False,checkpointed=False).double().eval() if isinstance(c,ExecutionContext) else c.model.build_model(trim=False,checkpointed=False).double().eval()
    raw=c.source('fixtures').batch(2,65,seed=618)
    v=c.source('verification').values(raw,torch.device('cpu'),torch.float64)
    geometry=model.pair.geometry(v[2],v[3][:,0])
    parameters={n:p.detach().clone().requires_grad_() for n,p in model.named_parameters()}
    parameters.update({n:b.clone() for n,b in model.named_buffers()})
    actual,states,fused=model.forward_core(*v,return_states=True,fixed_geometry=geometry)
    reference,rs,rf=c.source('oracle').full(*v[:3],v[3][:,0],parameters,geometry)
    weight=torch.arange(1,11,dtype=torch.float64)/10
    ga=torch.autograd.grad((actual*weight).sum(),tuple(model.parameters()))
    gb=torch.autograd.grad((reference*weight).sum(),tuple(parameters[n] for n,_ in model.named_parameters()))
    return dict(actual=actual.detach(),reference=reference.detach(),states=[s.detach() for s in states],
        reference_states=[s.detach() for s in rs],fused=fused.detach(),reference_fused=rf.detach(),
        gradients={n:g.detach() for (n,_),g in zip(model.named_parameters(),ga)},
        reference_gradients={n:g.detach() for (n,_),g in zip(model.named_parameters(),gb)})

def validate_math(raw,c):
    Q=c.source('packets');rows=[]
    for a,b in [(raw['actual'],raw['reference']),(raw['fused'],raw['reference_fused']),*zip(raw['states'],raw['reference_states'])]:
        rows.append(Q.close(a,b,rtol=1e-8,atol=1e-10))
    if raw['gradients'].keys()!=raw['reference_gradients'].keys() or len(raw['gradients'])!=595:raise ValueError('Independent derivative coverage')
    for n,a in raw['gradients'].items():rows.append(Q.close(a,raw['reference_gradients'][n],rtol=1e-7,atol=1e-9))
    if len(raw['states'])!=8:raise ValueError('All eight independent states required')
    return dict(passed=True,comparisons=len(rows),maximum_ratio=max(r['maximum_tolerance_ratio'] for r in rows))

def compare_history(actual,reference,c):
    if len(actual)!=len(reference):raise ValueError('Continuation attempted transcript length differs')
    p=c.source('config').PARITY
    for a,b in zip(actual,reference):
        if a.keys()!=b.keys() or any(a[k]!=b[k] for k in b if k!='loss'):
            raise ValueError('Continuation clock/scaler/Lookahead transcript differs')
        if abs(a['loss']-b['loss'])>min(p['loss_absolute'],p['loss_atol']+p['loss_rtol']*abs(b['loss'])):
            raise ValueError('Continuation loss trajectory bound exceeded')

class SyntheticStream:
    """Private synthetic stream, explicitly not a ROOT-loader qualification."""
    def __init__(self,c,rank,world):
        from part_ev_screen.data import batch_fingerprint
        self.c=c;self.rank=rank;self.world=world;self.generator=torch.Generator().manual_seed(1781+rank)
        raw=c.source('fixtures').learning_batch()
        self.raw=c.runtime.split_batch(raw,rank,world)
        self.fixed_hash=batch_fingerprint(self.raw)
        self.tracked=c.source('streams').TrackedIterator(iter(self))
    def __iter__(self):
        while True:
            raw=deepcopy(self.raw)
            raw[0]['pf_features'][0,0,0]+=float(torch.rand((),generator=self.generator))*1e-3
            yield raw
    def next(self):return next(self.tracked)
    def witnesses(self):
        return dict(train=self.tracked.witness(),val=dict(consumed=0,last_batch_sha256=None,next_batch_sha256=self.fixed_hash))
    def generators(self):
        return dict(train=self.generator.get_state(),val=torch.Generator().manual_seed(9182).get_state())

def advance(c,R,objects,stream,state,device,world,target,*,overflow_at=None,history=None):
    base,model,opt,scaler=objects;start=state['step'];history=[] if history is None else history
    S=c.source('restart')
    while state['successful_updates']<target:
        if state['step']-start>=64:raise ValueError('Short probe exceeded 64 attempted updates')
        before=S.cpu_copy(opt.state_dict()) if state['step']==overflow_at else None
        handle=None
        if state['step']==overflow_at and (world==1 or torch.distributed.get_rank()==0):
            # A real scaled derivative becomes nonfinite BEFORE native unscale.
            handle=next(base.parameters()).register_hook(lambda g:torch.full_like(g,float('inf')))
        values,y=R.tensors(stream.next(),device)
        try:row=R.step(base,model,opt,scaler,values,y,state['step'],world)
        finally:
            if handle is not None:handle.remove()
        if before is not None:
            if row['skipped']!=1:raise ValueError('Injected overflow did not skip')
            S.compare(S.cpu_copy(opt.state_dict()),before,exact=True)
        state['step']+=1;state['amp_skipped_steps']+=row['skipped']
        state['successful_updates']=state['step']-state['amp_skipped_steps'];state['train_batches_consumed']=state['step']
        state['exposure_train']['jets']+=row['exposure_counts']['jets']
        state['skip_window_start']=state['step']-state['step']%1000;state['skip_window_skips']=state['amp_skipped_steps']
        history.append({k:row[k] for k in ('attempt','loss','skipped','scale','growth_tracker','lookahead','learning_rate')})
    return history

def continuation(c,device,rank,world,*,publish,load):
    R=c.runtime;S=c.restart;objects=R.fresh('candidate',device,world,trim=False)
    if device.type=='cpu':objects=(*objects[:3],torch.amp.GradScaler('cpu',enabled=True))
    stream=SyntheticStream(c,rank,world);state=c.original.engine.initial_state()
    R.seed_everything(101+rank);history=[]
    advance(c,R,objects,stream,state,device,world,16,history=history)
    advance(c,R,objects,stream,state,device,world,19,history=history)
    authority=c.authority
    def capture():
        witnesses=stream.witnesses()  # Prefetch BEFORE serializing its generator.
        return S.snapshot(objects[0],objects[2],objects[3],state,authority,
            loader_generators=stream.generators(),world=world,streams=witnesses)
    split=capture();ref=publish('split',split);overflow_at=state['step'];tail=[]
    advance(c,R,objects,stream,state,device,world,28,overflow_at=overflow_at,history=tail)
    uninterrupted=capture();end_ref=publish('uninterrupted',uninterrupted)
    restored_refs=[];immediate_refs=[]
    for label in ('restored','restored_repeat'):
        objects=R.fresh('candidate',device,world,trim=False)
        if device.type=='cpu':objects=(*objects[:3],torch.amp.GradScaler('cpu',enabled=True))
        saved=load(ref)
        state=S.restore(saved,objects[0],objects[2],objects[3],authority,rank=rank,world=world,apply_rng=False)
        stream=SyntheticStream(c,rank,world)
        for _ in range(state['train_batches_consumed']):stream.next()
        S.compare(stream.witnesses(),saved['rank_states'][rank]['streams'],exact=True)
        S.compare(stream.generators(),saved['rank_states'][rank]['loader_generators'],exact=True)
        S.restore_rank(saved,objects[0],rank)
        S.exact_loaded(saved,objects[0],objects[2],objects[3],state,authority,stream.generators(),world,streams=stream.witnesses())
        immediate=capture();S.compare(immediate,saved,exact=True)
        immediate_refs.append(publish(label+'_immediate',immediate))
        actual_history=[]
        advance(c,R,objects,stream,state,device,world,28,overflow_at=overflow_at,history=actual_history)
        actual=capture();S.compare(actual,uninterrupted)
        for a,b in zip(actual['rank_states'],uninterrupted['rank_states']):
            for key in ('rng','modes','scaler','loader_generators','streams'):S.compare(a[key],b[key],exact=True)
        compare_history(actual_history,tail,c)
        restored_refs.append(publish(label,actual));c.model.close(objects[0])
    return dict(passed=True,split=ref,uninterrupted=end_ref,restored=restored_refs,immediate=immediate_refs,
        learning_history=history,tail_history=tail,successful_updates=28,
        exact_immediate_restore=True,trajectory='original_bounded_model_Ranger_exact_private_state',
        stream='synthetic_private_generator_and_consumed_next_witnesses',actual_ROOT_loader=False)
