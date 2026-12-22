from .binding import bind
bind(__name__,'benchmark',globals())


def real_boundary(ctx,spec,output,device,rank,world,*,audit_health=True):
    """Three real successes and two independent complete restores of the ROOT tail."""
    R=ctx.runtime;S=ctx.restart;E=ctx.engine;loaders={};holders={}
    auth={'probe':'actual_sporc_root_train_val_v2'}
    state=E.initial_state();state['probe_validation_batches']=0;cleanups=[]
    def make():
        loaders['train'],_=R.all_call(lambda:build_loader('train',spec['inventory'],256,
            rank=rank,world_size=world,workers=1,seed=101),world)
        holders['train']=iter(loaders['train'])
        def val():
            loaders['val'],_=build_loader('val',spec['inventory'],512,workers=2,seed=101)
            holders['val']=iter(loaders['val'])
        R.root_call(val,rank,world)
    def private():
        return dict(train=loaders['train'].generator.get_state(),
            val=R.root_call(lambda:loaders['val'].generator.get_state(),rank,world))
    def snapshot():return S.snapshot(base,opt,scaler,state,auth,loader_generators=private(),world=world)
    def close():
        if loaders:cleanups.append(shutdown_loaders(loaders,R,world))
        loaders.clear();holders.clear()
    def advance():
        val_hash=None
        if state['phase']=='validation_pending':
            def validation():
                raw=next(holders['val']);xs,y=R.tensors(raw,device);base.eval()
                with torch.no_grad(),model_precision(base,device,training=False):pred=base(*xs)
                if len(y)!=512 or not bool(pred.isfinite().all()):raise ValueError('Invalid actual ROOT validation boundary')
                return batch_fingerprint(raw)
            val_hash=R.root_call(validation,rank,world)
            state['probe_validation_batches']+=1;state['phase']='train'
            state['exposure_validation']['jets']+=512
        rows=[];successes=0
        for i in range(64):
            if R.stopping(device,world):raise TimeoutError('Incomplete real ROOT continuation')
            raw=R.all_call(lambda:next(holders['train']),world);xs,y=R.tensors(raw,device)
            row=R.step(base,model,opt,scaler,xs,y,state['step'],world,audit=audit_health and i==0)
            state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=row['skipped']
            state['successful_updates']=state['step']-state['amp_skipped_steps']
            state['exposure_train']['jets']+=row['exposure_counts']['jets'];successes+=1-row['skipped']
            rows.append(dict(input_sha256=batch_fingerprint(raw),
                **{k:row[k] for k in ('attempt','loss','skipped','lookahead','scale','growth_tracker','learning_rate','gradient_norm')}))
            if successes==3:break
        if successes!=3:raise ValueError('Three real ROOT successes within 64 attempts required')
        return rows,val_hash
    def peek():
        # This disposable read is not an optimizer attempt and is never used to
        # initialize production. Its saved cursor remains before the read.
        return batch_fingerprint(R.all_call(lambda:next(holders['train']),world))
    try:
        base,model,opt,scaler=R.fresh('candidate',device,world);make();R.seed_everything(101+rank)
        prefix,_=advance();state['phase']='validation_pending';saved=snapshot()
        initial=R.root_call(lambda:Q.save(output,'probes/distributed/root_initial.pt',saved),rank,world)
        disk=R.all_call(lambda:Q.load(output,initial),world);S.compare(disk,saved,exact=True)
        records=[];payloads=[];refs=[];exact=[]
        for trial in ('uninterrupted','resumed','resumed_again'):
            if trial!='uninterrupted':
                base,model,opt,scaler=R.fresh('candidate',device,world)
                # Re-read the authenticated original save for each restoration.
                disk=R.all_call(lambda:Q.load(output,initial),world)
                state=S.restore(disk,base,opt,scaler,auth,rank=rank,world=world)
                make();R.replay(holders['train'],state['train_batches_consumed'],device,rank,world)
                R.replay(holders.get('val'),state['probe_validation_batches'],device,rank,world,root_only=True)
                S.compare(private(),disk['rank_states'][rank]['loader_generators'],exact=True)
                S.restore_rank(disk,base,rank)
                S.exact_loaded(disk,base,opt,scaler,state,auth,private(),world)
            rows,val_hash=advance();payload=snapshot()
            ref=R.root_call(lambda:Q.save(output,'probes/distributed/root_'+trial+'.pt',payload),rank,world)
            next_hash=peek()
            records.append(dict(trial=trial,rows=rows,validation_input_sha256=val_hash,next_train_input_sha256=next_hash))
            if payloads:
                S.compare(payload,payloads[0])
                reference=records[0]
                if val_hash!=reference['validation_input_sha256'] or next_hash!=reference['next_train_input_sha256']:
                    raise ValueError('Real ROOT next-input/validation replay changed')
                if len(rows)!=len(reference['rows']):raise ValueError('Real ROOT attempted continuation changed')
                for a,b in zip(rows,reference['rows']):
                    if any(a[k]!=b[k] for k in a if k not in ('loss','gradient_norm')):raise ValueError('ROOT discrete continuation changed')
                    if abs(a['loss']-b['loss'])>min(2e-4,1e-4+1e-5*abs(b['loss'])):
                        raise ValueError('ROOT continuation CE bound')
                    ga,gb=a['gradient_norm'],b['gradient_norm']
                    if (ga is None)!=(gb is None) or ga is not None and abs(ga-gb)>min(1e-4,1e-5+1e-4*abs(gb)):
                        raise ValueError('ROOT gradient-health trajectory bound')
            payloads.append(payload);refs.append(ref);exact.append(trial!='uninterrupted')
            close();ctx.model.close(base);del base,model,opt,scaler;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        transcript=R.all_call(lambda:Q.save(output,f'probes/distributed/root_transcript_rank{rank}.pt',
            dict(prefix=prefix,trials=records,initial_state=initial,states=refs,authority=auth)),world)
        return dict(passed=True,rank=rank,world_size=world,updates=3,successful_updates_per_phase=3,
            full_state=True,exact_restore=True,restored_again=True,validation_boundary=True,validation_batches=1,
            validation_input_sha256=records[1]['validation_input_sha256'],reference_validation_input_sha256=records[0]['validation_input_sha256'],
            first_input_sha256=records[1]['rows'][0]['input_sha256'],reference_input_sha256=records[0]['rows'][0]['input_sha256'],
            health_compared=audit_health,initial_state=initial,reference_state=refs[0],actual_state=refs[1],
            repeat_state=refs[2],transcript=transcript,loader_shutdown=cleanups,exact_restores=exact)
    finally:close()
