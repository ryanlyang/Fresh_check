"""Populated native overflow proof; no production arithmetic or scaler changes."""
from pathlib import Path
from .amp_policy import require

VERSION='scalar_vector_tigris_populated_overflow_v1'
PROFILE=dict(version=VERSION,max_settling_attempts=64,successful_before_injection=1,
    fixture='learning_batch_10_3',native_initial_scale=65536.,max_numeric_states=2,
    max_transcript_bytes=8*2**20,skip='exact_model_and_full_Ranger_native_backoff')
AUTHORITY={'probe':VERSION}
FIELDS=('attempt','loss','skipped','scale','growth_tracker','lookahead','learning_rate','gradient_norm')


def binding(spec,job_id,gpu):
    from .amp_policy import binding as amp_binding
    row=amp_binding(spec,platform='tigris',rank=0,job_id=job_id,gpu=gpu)
    row.update(profile=VERSION,execution='gh200');row.pop('objective');row.pop('loss_scale')
    require(row['world_size']==1,'Single-GH200 overflow proof required')
    return row


def local_binding():
    return dict(profile=VERSION,platform='cpu_test',world_size=1,rank=0,
        execution='cpu_real_scaler',authorizes_training=False)


def summary(trace,packet):
    rows=trace['settling'];last=trace['injected']
    return dict(profile=VERSION,passed=True,execution=trace['binding']['execution'],
        attempt=last['attempt'],skipped=last['skipped'],optimizer_exact=True,attempt_advanced=True,
        initial_scale=rows[-1]['scale'],final_scale=last['scale'],lookahead=last['lookahead'],
        settling_attempts=len(rows),settling_skips=sum(r['skipped'] for r in rows),
        successful_updates_before=1,packet=packet)


def run(device,directory,*,proof_binding=None):
    import torch
    from . import runtime as R,restart as S,fixtures
    from .engine import initial_state
    from .restart_packets import Store
    from part_ev_screen.data import batch_fingerprint
    identity=proof_binding or local_binding()
    require(identity.get('profile')==VERSION and identity.get('world_size')==1,'Overflow proof binding changed')
    if device.type=='cuda':
        require(identity.get('platform')=='tigris' and identity.get('execution')=='gh200',
            'Actual source/job-bound GH200 overflow proof required')
    else:require(device.type=='cpu' and identity==local_binding(),'CPU overflow proof cannot claim GPU authority')
    directory=Path(directory);require(not (directory/'rank_0.json').exists(),'Use fresh overflow proof output')
    model,opt,_=R.fresh('candidate',device,trim=False)
    scaler=torch.amp.GradScaler(device.type,enabled=True)  # Native defaults, including 65536.
    raw=fixtures.learning_batch(10,3);values,y=R.tensors(raw,device)
    store=Store(directory,identity);state=initial_state()
    trace=dict(profile=PROFILE,binding=identity,complete=False,initial_scaler=scaler.state_dict(),
        input_sha256=batch_fingerprint(raw),settling=[],injected=None)
    def snapshot():return S.snapshot(model,opt,scaler,state,AUTHORITY)
    def point(saved):
        numeric=store.write({k:saved[k] for k in ('model','optimizer')})
        require(len(list((directory/'states').glob('*.npz')))<=PROFILE['max_numeric_states'],
            'Overflow numeric-state allowance exceeded')
        return store.point(saved,numeric)
    def publish():
        import json
        # The existing restart codec supplies bounded pickle-free numeric banks;
        # the separate binding/profile identifies this overflow proof exclusively.
        require(len(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
            <=PROFILE['max_transcript_bytes'],'Overflow transcript allowance exceeded')
        return store.transcript(trace,0)
    def advance(injected):
        if R.stopped():raise TimeoutError('Incomplete stopped/deadline overflow probe')
        before=snapshot()
        row=R.step(model,opt,scaler,values,y,state['step'],amp=device.type=='cuda',inject_overflow=injected)
        state.update(step=state['step']+1,train_batches_consumed=state['train_batches_consumed']+1,
            successful_updates=state['successful_updates']+1-row['skipped'],
            amp_skipped_steps=state['amp_skipped_steps']+row['skipped'])
        after=snapshot()
        if row['skipped']:
            for key in ('model','optimizer'):S.compare(after[key],before[key],exact=True)
        record={k:row[k] for k in FIELDS};record.update(snapshot=point(after),input_sha256=trace['input_sha256'])
        return row,record
    try:
        trace['initial']=point(snapshot())
        for _ in range(PROFILE['max_settling_attempts']):
            row,record=advance(False);trace['settling'].append(record)
            if not row['skipped']:break
        require(state['successful_updates']==1,'Overflow settling did not reach one success within 64 attempts')
        before=snapshot();S.validate_payload(before,model,AUTHORITY)
        require(len(before['optimizer']['inner']['state'])==len(list(model.parameters()))==277,
            'Populated full Ranger state required before overflow')
        row,trace['injected']=advance(True)
        require(row['skipped']==1 and opt.step_counter==1 and scaler.get_scale()==before['scaler']['scale']/2,
            'Incorrect populated overflow accounting')
        trace['complete']=True
    except BaseException as error:
        trace.update(error=type(error).__name__+': '+str(error));publish();raise
    row=summary(trace,publish())
    # Fail at this early probe, rather than discovering malformed raw evidence
    # only after both long timing arms. Summary/dispatch repeat reconstruction.
    validate(row,directory,identity,actual=device.type=='cuda',
        cuda_bytes=torch.cuda.get_rng_state(device).numel() if device.type=='cuda' else None)
    return row


def validate(row,root,identity,*,actual=False,cuda_bytes=None):
    import torch
    from . import restart as S
    from .model import build_model
    from .evidence import history
    from .restart_packets import Store,strict_json
    from .amp_policy import owned,sha
    require(row.get('profile')==VERSION and root is not None,'Populated overflow raw proof required; legacy record cannot admit')
    if actual:
        require(identity.get('execution')=='gh200' and identity.get('platform')=='tigris'
            and identity.get('world_size')==1 and type(cuda_bytes) is int and cuda_bytes>0,
            'Actual single-GH200 overflow authority required')
    else:require(identity==local_binding(),'Local overflow validation requires non-admitting CPU identity')
    packet=row['packet'];path=owned(root,'rank_0.json')
    require(set(packet)=={'file','sha256','bytes'} and packet['file']=='rank_0.json'
        and type(packet['bytes']) is int and 0<packet['bytes']<=PROFILE['max_transcript_bytes']
        and path.stat().st_size==packet['bytes'] and sha(path)==packet['sha256'],'Missing/changed overflow transcript')
    trace=strict_json(path.read_text(encoding='utf-8'))
    require(trace['profile']==PROFILE and trace['binding']==identity and trace['complete'] is True,'Incomplete or changed overflow authority')
    require(trace['initial_scaler']==dict(scale=65536.,growth_factor=2.,backoff_factor=.5,growth_interval=2000,_growth_tracker=0),
        'Original native overflow scaler initialization required')
    rows=trace['settling'];require(1<=len(rows)<=64 and [r['skipped'] for r in rows]==[1]*(len(rows)-1)+[0],
        'Exactly one first successful settling update required')
    forced=trace['injected'];require(forced['skipped']==1,'Actual injected overflow must skip')
    records=rows+[forced]
    require(all(r['input_sha256']==trace['input_sha256'] for r in records)
        and len(trace['input_sha256'])==64,'Complete overflow fixture identity')
    from .fixtures import learning_batch
    from part_ev_screen.data import batch_fingerprint
    require(trace['input_sha256']==batch_fingerprint(learning_batch(10,3)),'Frozen overflow input changed')
    skipped,counter,scale=history(records,len(records),0,65536.)
    require(skipped==len(rows) and counter==1 and forced['growth_tracker']==0 and scale==rows[-1]['scale']/2,
        'Populated native scaler/attempt/Lookahead progression')
    store=Store(root,identity);model=build_model(trim=False);previous=store.snapshot(trace['initial'])
    S.validate_payload(previous,model,AUTHORITY,cuda_bytes=cuda_bytes if actual else None)
    require(previous['state']['step']==previous['state']['successful_updates']==0
        and not previous['optimizer']['inner']['state'],'Fresh overflow origin required')
    S.compare(previous['model'],S.cpu_copy(model.state_dict()),exact=True)
    require(previous['scaler']==trace['initial_scaler'],'Initial raw scaler differs')
    numeric={trace['initial']['numeric']['file']};successes=0
    for offset,record in enumerate(records,1):
        current=store.snapshot(record['snapshot']);numeric.add(record['snapshot']['numeric']['file'])
        S.validate_payload(current,model,AUTHORITY,cuda_bytes=cuda_bytes if actual else None)
        successes+=1-record['skipped'];state=current['state']
        require(state['step']==state['train_batches_consumed']==record['attempt']==offset
            and state['successful_updates']==successes and state['amp_skipped_steps']==offset-successes,
            'Raw overflow attempted/successful/data counters changed')
        require(current['scaler']['scale']==record['scale'] and current['scaler']['_growth_tracker']==record['growth_tracker']
            and current['optimizer']['step_counter']==record['lookahead'],'Raw overflow scaler/counter differs')
        if record['skipped']:
            for key in ('model','optimizer'):S.compare(current[key],previous[key],exact=True)
        else:
            require(len(current['optimizer']['inner']['state'])==277 and successes==1,
                'Every Ranger tensor must be populated before injection')
            require(any(not torch.equal(current['model'][name],previous['model'][name]) for name,_ in model.named_parameters()),
                'Settling did not change any master parameter')
        previous=current
    require(len(numeric)==2 and len(list((Path(root)/'states').glob('*.npz')))==2,'Exactly two bounded overflow numerical states required')
    require(row==summary(trace,packet),'Overflow summary disagrees with raw proof')
    return True
