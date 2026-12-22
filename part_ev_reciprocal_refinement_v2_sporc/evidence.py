from .binding import bind
bind(__name__,'evidence',globals())

_native_validate_checks=validate_checks
_native_validate_loader_evidence=validate_loader_evidence


def validate_root_v2(rows,spec,root,gpu):
    ctx=context();ranks(rows);S=ctx.restart;model=ctx.model.build_model(trim=False)
    try:
        for proof in rows:
            require(proof.get('restored_again') is True and proof.get('successful_updates_per_phase')==3
                and proof.get('exact_restores')==[False,True,True],'Both actual ROOT restorations required')
            raw=Q.load(root,proof['transcript']);initial=Q.load(root,proof['initial_state'])
            require(raw['initial_state']==proof['initial_state'] and raw['authority']=={'probe':'actual_sporc_root_train_val_v2'},'ROOT transcript authority')
            refs=[proof[k] for k in ('reference_state','actual_state','repeat_state')]
            require(raw['states']==refs and [r['trial'] for r in raw['trials']]==['uninterrupted','resumed','resumed_again'],'Complete ROOT continuation trial identity')
            S.validate_payload(initial,model,raw['authority'],cuda_bytes=gpu['cuda_rng_state_bytes'],world=2)
            prefix=raw['prefix'];require(3<=len(prefix)<=64 and sum(1-r['skipped'] for r in prefix)==3,'Three actual prefix successes')
            M.history(prefix,len(prefix),0,65536.,growth_tracker=0)
            require(initial['state']['step']==len(prefix) and initial['state']['successful_updates']==3
                and initial['state']['phase']=='validation_pending','Populated pending ROOT checkpoint')
            baseline=None;first=None
            for ref,trial in zip(refs,raw['trials']):
                payload=Q.load(root,ref);S.validate_payload(payload,model,raw['authority'],cuda_bytes=gpu['cuda_rng_state_bytes'],world=2)
                rows=trial['rows'];require(3<=len(rows)<=64 and sum(1-r['skipped'] for r in rows)==3,'Three actual ROOT tail successes')
                start=initial['rank_states'][proof['rank']]['scaler']
                M.history(rows,len(rows),initial['shared']['optimizer']['step_counter'],start['scale'],
                    first=initial['state']['step']+1,growth_tracker=start['_growth_tracker'])
                require(M.hash_string(trial['validation_input_sha256']) and M.hash_string(trial['next_train_input_sha256'])
                    and all(M.hash_string(r['input_sha256']) for r in rows),'Complete real ROOT input identities')
                require([r['attempt'] for r in rows]==list(range(initial['state']['step']+1,initial['state']['step']+len(rows)+1)),'Complete ROOT attempted transcript')
                require(payload['state']['step']==initial['state']['step']+len(rows)
                    and payload['state']['successful_updates']==6 and payload['state']['probe_validation_batches']==1,'Complete ROOT state/cursor bookkeeping')
                health_inventory(payload['rank_states'][proof['rank']]['last_health'],spec)
                if baseline is None:baseline=payload;first=trial
                else:
                    S.compare(payload,baseline)
                    require(trial['validation_input_sha256']==first['validation_input_sha256']
                        and trial['next_train_input_sha256']==first['next_train_input_sha256'],'Exact next real ROOT inputs')
                    require(len(rows)==len(first['rows']),'Full ROOT transcript length')
                    for a,b in zip(rows,first['rows']):
                        require(all(a[k]==b[k] for k in a if k not in ('loss','gradient_norm')),'Exact ROOT discrete trajectory')
                        require(abs(a['loss']-b['loss'])<=min(2e-4,1e-4+1e-5*abs(b['loss'])),'Bounded ROOT CE')
                        ga,gb=a['gradient_norm'],b['gradient_norm']
                        require((ga is None)==(gb is None) and (ga is None
                            or abs(ga-gb)<=min(1e-4,1e-5+1e-4*abs(gb))),'Bounded ROOT gradient health')
    finally:ctx.model.close(model)


def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    _native_validate_checks(checks,spec,packet_root=packet_root,job_id=job_id,gpu=gpu)
    validate_root_v2(checks['actual_model_continuation'],spec,packet_root,gpu)


def validate_loader_evidence(row):
    # Preserve every original lifecycle check and validate the third real-loader
    # retirement added by the second complete restoration.
    proofs=row['checks']['actual_model_continuation'];ranks(proofs)
    reduced=[]
    for rank,proof in enumerate(proofs):
        groups=proof['loader_shutdown'];require(len(groups)==3,'All three ROOT loader lifecycles required')
        validate_group(groups[2],rank)
        reduced.append(dict(proof,loader_shutdown=groups[:2]))
    original=dict(row,checks=dict(row['checks'],actual_model_continuation=reduced))
    return _native_validate_loader_evidence(original)
