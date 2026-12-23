"""Independent raw-proof reconstruction and measured admission; no green-flag bypass."""
from pathlib import Path
import math
import torch
from part_ev_fullscale.protocol import digest
from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,PROFILE_SCOPES,AMP_GRADIENT_POLICY
from .continuation import recommend
from . import packets as Q

CHECKS={'math','active_fp32','active_amp','execution','failure_detection','learning','restart','stream_replay','retention','profile','metrics','overflow','submission','audit_pair'}

def require(value,message):
    if not value:raise ValueError(message)

def finite(value):return type(value) in (float,int) and math.isfinite(value)
def positive(value):return finite(value) and value>0
def hash_string(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)

def witness(row):
    require(set(row)=={'actual','reference','maximum_error','maximum_tolerance_ratio','rtol','atol','elements'},'Complete numeric comparison witness')
    require(all(finite(row[k]) for k in row if k!='elements') and type(row['elements']) is int and row['elements']>0,'Finite comparison operands')
    require(positive(row['atol']) and finite(row['rtol']) and row['rtol']>=0,'Declared comparison tolerance')
    error=abs(row['actual']-row['reference']);ratio=error/(row['atol']+row['rtol']*abs(row['reference']))
    require(math.isclose(ratio,row['maximum_tolerance_ratio'],rel_tol=1e-10,abs_tol=1e-12)
            and 0<=ratio<=1 and row['maximum_error']>=error-1e-14,'Reconstructed comparison limit')

def precision(row,dtype,arm,spec,*,backward=False):
    from .precision import validate as check
    check(row,dtype,candidate=arm=='candidate',inventory=spec['linear_inventories'][arm],backward=backward)

def history(rows,count,lookahead,scale,*,first=1,growth_tracker=0,enabled=True):
    require(type(lookahead) is int and 0<=lookahead<6 and positive(scale),'Initial optimizer/scaler state')
    require(type(growth_tracker) is int and 0<=growth_tracker<2000,'Initial native scaler growth position')
    require(len(rows)==count and [r['attempt'] for r in rows]==list(range(first,first+count)),'Complete attempted-update history')
    skipped=0
    for row in rows:
        require(finite(row['loss']) and row['skipped'] in (0,1) and positive(row['scale']) and row['learning_rate']==.001,'Finite native learning recipe')
        require((row['gradient_norm'] is None and row['skipped']==1) or positive(row['gradient_norm']),'Unscaled gradient health')
        lookahead=(lookahead+1-row['skipped'])%6
        require(row['lookahead']==lookahead,'Lookahead successful-step schedule')
        if enabled:
            growth_tracker=0 if row['skipped'] else growth_tracker+1
            expected_scale=scale/2 if row['skipped'] else scale*2 if growth_tracker==2000 else scale
            if growth_tracker==2000:growth_tracker=0
        else:expected_scale=1.;growth_tracker=0;require(row['skipped']==0,'Disabled scaler cannot skip')
        require(row['scale']==expected_scale and row['growth_tracker']==growth_tracker,'Native scaler progression')
        scale=row['scale'];skipped+=row['skipped']
    return skipped,lookahead,scale

def timed(row,*,warmup,steps,windows,arm,spec,capacity=False):
    require((row['warmup'],row['measured_steps'],row['global_batch'])==(warmup,steps,512),'Complete full-batch timing')
    _,counter,scale=history(row['warmup_history'],warmup,row['initial_lookahead'],row['initial_scale'],growth_tracker=row['initial_growth_tracker'])
    require(row['measured_initial_lookahead']==counter and row['measured_initial_scale']==scale,'Settling handoff')
    growth=row['warmup_history'][-1]['growth_tracker'] if warmup else row['initial_growth_tracker']
    require(row['measured_initial_growth_tracker']==growth,'Settled scaler growth position')
    skipped,counter,scale=history(row['attempts'],steps,counter,scale,first=warmup+1,growth_tracker=growth)
    require(skipped==row['skips'] and counter==row['final_lookahead'] and scale==row['final_scale'],'Complete skip/update history')
    require(skipped/steps<.05,'Excessive AMP skips')
    require([w['steps'] for w in row['windows']]==windows and all(positive(w['seconds']) for w in row['windows']),'Complete timing windows')
    require(math.isclose(sum(w['seconds'] for w in row['windows']),row['seconds'],rel_tol=1e-8,abs_tol=1e-6),'Timing total')
    require(hash_string(row['first_batch_sha256']) and row['first_fetch_seconds']>=0,'Actual first real input')
    precision(row['precision'],'torch.float16',arm,spec,backward=True)
    shapes=row.get('shape_witnesses',[])
    require(len(shapes)==2 and [r['attempt'] for r in shapes]==[1,warmup+steps],'Actual first/last complete-body shape witnesses')
    for item in shapes:
        require(len(item['body'])==8 and len(item['inputs'])==4 and item['inputs'][0][0]==512,'All eight actual backbone stages at batch512')
    if capacity:
        require(row['capacity_type']=='max_full','Explicit all-real maximum-capacity arm')
        from .fixtures import batch
        from part_ev_screen.data import batch_fingerprint
        require(row['first_batch_sha256']==batch_fingerprint(batch(512,128,seed=128512101,counts=[128]*512)),'Fixed full-capacity input identity')
        expected_body=[512,128,4,64] if arm=='candidate' else [128,512,128]
        for item in shapes:
            require(item['body']==[expected_body]*8 and item['inputs']==[[512,c,128] for c in (2,17,4,1)]
                and (item['valid_min'],item['valid_max'],item['valid_total'])==(128,128,512*128),'Measured512x128 full backward/recompute capacity')

def validate_io_cursor(state, training):
    """The I/O trials precede validation and the separate full-length stress arm."""
    settling, measured = training['warmup_history'], training['attempts']
    require((len(settling), len(measured)) == (POLICY['warmup'], POLICY['measured']),
            'Complete real-stream history before checkpoint I/O')
    total = POLICY['warmup'] + POLICY['measured']
    skips = sum(r['skipped'] for block in (settling, measured) for r in block)
    require(state['step'] == state['train_batches_consumed'] == total == measured[-1]['attempt']
            and state['amp_skipped_steps'] == skips and state['successful_updates'] == total - skips,
            'Populated I/O follows all measured real-stream attempts')


def process_peak(row):
    require(type(row.get('process_tree_hwm_sum')) is int and row['process_tree_hwm_sum']>0,'Observed host high water')
    return max(row['process_tree_hwm_sum'],row['process_tree_rss'],row.get('sampled_process_tree_peak',0))


def host_peak(rows):
    peak=0
    for row in rows:
        peak=max(peak,process_peak(row))
        if type(row.get('memory.max')) is int and type(row.get('memory.peak')) is int:peak=max(peak,row['memory.peak'])
        require(all(row.get('memory.events',{}).get(k,0)==0 for k in ('oom','oom_kill')),'Host OOM')
    return peak

def validate_math(row,*,small=False,packet_root=None):
    from .model import build_model
    from . import oracle as O
    from .pairs import PairEncoder
    require(row.get('execution')=='cpu_fp64_independent' and row.get('gradient_tensors')==595 and (row.get('case_n'),row.get('case_seed'))==(65,618),'Independent full FP64 mathematics crossing query tiles')
    require(packet_root is not None and 'packet' in row,'Raw mathematical packet required')
    raw=Q.load(packet_root,row['packet']);model=build_model(trim=False).double().eval()
    for name,value in model.state_dict().items():require(torch.equal(value,raw['state'][name]),'Mathematical fresh parameter/buffer identity')
    parameters={n:p.detach().clone().requires_grad_() for n,p in model.named_parameters()}
    parameters.update({n:b.clone() for n,b in model.named_buffers()})
    from .verification import values
    from .fixtures import batch
    from .restart import compare
    compare(raw['inputs'],values(batch(2,65,seed=618),torch.device('cpu'),torch.float64),exact=True)
    v=raw['inputs'];geo=PairEncoder.geometry(v[2],v[3][:,0]);expected,states,fused=O.full(*v[:3],v[3][:,0],parameters,geo)
    Q.close(raw['actual'],expected.detach(),rtol=1e-8,atol=1e-10)
    Q.close(raw['reference'],expected.detach(),rtol=1e-8,atol=1e-10)
    Q.close(raw['actual_fused'],fused.detach(),rtol=1e-8,atol=1e-10)
    require(len(raw['actual_states'])==len(raw['reference_states'])==8,'Eight raw stage witnesses')
    for a,b,c in zip(raw['actual_states'],raw['reference_states'],states):
        Q.close(a,c.detach(),rtol=1e-8,atol=1e-10);Q.close(b,c.detach(),rtol=1e-8,atol=1e-10)
    weights=torch.arange(1,11,dtype=torch.float64)/10
    grads=torch.autograd.grad((expected*weights).sum(),tuple(parameters[n] for n,_ in model.named_parameters()))
    names={n for n,_ in model.named_parameters()}
    require(set(raw['actual_gradients'])==set(raw['reference_gradients'])==names==set(row['active']),'Complete mathematical active gradients')
    for (name,_),ref in zip(model.named_parameters(),grads):
        Q.close(raw['actual_gradients'][name],ref.detach(),rtol=1e-7,atol=1e-9)
        Q.close(raw['reference_gradients'][name],ref.detach(),rtol=1e-7,atol=1e-9)
        require(float(ref.norm())>1e-12,'Nonzero mathematical parameter path')
    require(row['primitive_gradcheck'] is True and row.get('primitive_gradchecks')==['family_production','family_reference','particle_production'] and [r['step'] for r in row['directional']]==[1e-4,1e-5,1e-6],'Executed both-axis finite-difference inventory')
    for r in row['directional']:require(abs(r['actual']-r['reference'])<=1e-5+1e-3*abs(r['reference']),'Directional difference bound')
    require(set(row['checks'])==names|{'logits','fusion'}|{f'stage{i}' for i in range(8)},'Mathematical case inventory')
    for key,w in row['checks'].items():
        expected_limits=(1e-7,1e-9) if key in names else (1e-8,1e-10)
        require((w['rtol'],w['atol'])==expected_limits and 0<=w['maximum_tolerance_ratio']<=1,'Frozen mathematical limits')

def validate_active(row,spec,root,*,actual=True):
    from .model import build_model
    from . import fixtures
    from .verification import values
    from .restart import compare
    from . import oracle as O
    require(row['parameters']==2539618 and row['gradient_tensors']==595,'Axial numerical inventory')
    if actual:require(row['execution']=='gh200','Actual GH200 numerical execution')
    names={r['name'] for r in spec['model_inventories']['candidate']}
    require(set(row['active'])==names and len(row['cases'])==3,'All active tensors and three numerical gradient cases')
    roles={'fp16','fp32','fp64'} if row['amp'] else {'fp32','fp64'}
    model=build_model(trim=False).double().eval();active_units=set();observed_active={role:set() for role in roles}
    parameters={n:p.detach().clone().requires_grad_() for n,p in model.named_parameters()}
    parameters.update({n:b.clone() for n,b in model.named_buffers()})
    for ref,(n,seed) in zip(row['cases'],AMP_GRADIENT_POLICY['gradient_cases']):
        r=Q.load(root,ref);require((r['n'],r['seed'])==(n,seed),'Frozen gradient fixture')
        compare(r['inputs'],values(fixtures.batch(2,n,seed=seed),torch.device('cpu')),exact=True)
        require(roles<=set(r['gradients']) and roles<=set(r['outputs']),'Precision role coverage')
        for role in roles:
            for name,value in r['gradients'][role].items():
                for key,unit in Q.gradient_units(name,value).items():
                    if bool(torch.isfinite(unit).all()) and float(unit.double().norm())>0:observed_active[role].add(key)
        v=[t.double().requires_grad_() if i<3 else t for i,t in enumerate(r['inputs'])]
        expected,_,_=O.full(*v[:3],v[3][:,0],parameters,r['geometry'])
        objective=(expected*torch.arange(1,11,dtype=torch.float64)/10).sum()
        derived=torch.autograd.grad(objective,tuple(parameters[n] for n,_ in model.named_parameters())+tuple(v[:3]))
        Q.close(r['outputs']['fp64'],expected.detach(),rtol=1e-8,atol=1e-10)
        for (name,_),gradient in zip(model.named_parameters(),derived[:595]):
            Q.close(r['gradients']['fp64'][name],gradient.detach(),rtol=1e-7,atol=1e-9)
            for key,unit in Q.gradient_units(name,gradient).items():
                if float(unit.norm())>1e-12:active_units.add(key)
        for key,g in zip(('points','features','vectors'),derived[595:]):
            Q.close(r['input_gradients']['fp64'][key],g.detach(),rtol=1e-7,atol=1e-9)
            Q.close(r['input_gradients']['fp32'][key].double(),g.detach(),rtol=2e-4,atol=2e-5)
            if row['amp']:
                for role in ('fp32','fp64'):Q.close(r['input_gradients']['fp16'][key].double(),r['input_gradients'][role][key].double(),rtol=.01,atol=.001,norm=True)
        Q.compare_gradients(r['gradients']['fp32'],r['gradients']['fp64'],context=f'n={n} seed={seed} fp32 vs fp64')
        for a,b in zip(r['outputs']['fp32'],r['outputs']['fp64']):Q.close(a.double(),b.double(),rtol=2e-5,atol=2e-6)
        if row['amp']:
            for role in ('fp32','fp64'):
                Q.compare_gradients(r['gradients']['fp16'],r['gradients'][role],amp=True,
                                    context=f'n={n} seed={seed} fp16 vs {role}')
    expected_units=set()
    for name,p in model.named_parameters():expected_units.update(Q.gradient_units(name,p))
    require(active_units==expected_units,'Every named tensor/QKV weight slice/EV-State output head active')
    require(all(units==expected_units for units in observed_active.values()),'All observed precision roles retain active weight/message paths')
    if row['amp']:
        shared=Q.load(root,row['shared_state']);float_model=build_model(trim=False).eval()
        # Numerical packets use weights()'s plain mapping. Canonicalize the
        # live OrderedDict at this boundary; tensor bytes/keys stay exact.
        compare(dict(float_model.state_dict()),shared['state'],exact=True)
        expected=[(n,seed) for seed in AMP_GRADIENT_POLICY['forward_seeds'] for n in AMP_GRADIENT_POLICY['forward_lengths']]
        require(len(row['forward_cases'])==len(expected),'All forward AMP cases')
        for ref,case in zip(row['forward_cases'],expected):
            r=Q.load(root,ref);require((r['n'],r['seed'])==case,'Frozen forward fixture')
            compare(r['inputs'],values(fixtures.batch(2,case[0],seed=case[1]),torch.device('cpu')),exact=True)
            with torch.no_grad():computed=float_model.forward_core(*r['inputs'],fixed_geometry=shared['geometries'][r['geometry_key']])
            Q.close(r['reference'],computed,rtol=2e-5,atol=2e-6)
            for a,b in zip(r['actual'],r['reference']):Q.close(a,b,rtol=.002,atol=.002,norm=True)
            ce=torch.nn.functional.cross_entropy(r['actual'],r['labels']);refce=torch.nn.functional.cross_entropy(r['reference'],r['labels'])
            Q.close(ce,refce,rtol=.002,atol=.002);Q.close(r['ce'],ce,rtol=1e-6,atol=1e-7)

def validate_restart(row,spec,root,job,gpu,*,actual=True):
    from . import restart as S
    from .restart_probe import binding
    from .model import build_model
    require(row.get('kind')=='probe' and row.get('raw_states') is True,'Actual raw continuation trajectories')
    if actual:require(row.get('binding')==binding(spec,job,gpu) and row['overflow_executed'] is True,'Bound actual native-overflow continuation')
    expected=['uninterrupted','repeat','disk','resumed']+(['overflow_reference','overflow_restored','overflow_restored_again'] if row['overflow_executed'] else [])
    require([t['trial'] for t in row['trials']]==expected,'Complete continuation trial inventory')
    model=build_model(trim=False);references={}
    for trial in row['trials']:
        origin=Q.load(root,trial['initial_state']);auth=origin['authority'];S.validate_payload(origin,model,auth,cuda_bytes=gpu['cuda_rng_state_bytes'] if actual else None)
        family='overflow' if trial['trial'].startswith('overflow') else 'ordinary'
        require(trial['successes']==12 and 12<=len(trial['records'])<=64,'Twelve successes within bounded attempts')
        successes=0;previous=origin
        for index,record in enumerate(trial['records']):
            saved=Q.load(root,record['state']);S.validate_payload(saved,model,auth,cuda_bytes=gpu['cuda_rng_state_bytes'] if actual else None)
            require(record['attempt']==origin['state']['step']+index+1==saved['state']['step'],'Contiguous actual attempts')
            require(saved['state']['amp_skipped_steps']-previous['state']['amp_skipped_steps']==record['skipped'] and saved['state']['successful_updates']-previous['state']['successful_updates']==1-record['skipped'],'Raw successful/skip accounting')
            successes+=1-record['skipped'];require(record['successes']==successes,'Observed successful calls')
            require(record['lookahead']==saved['optimizer']['step_counter'] and record['learning_rate']==.001,'Locked probe Ranger/LR')
            if record['skipped']:
                S.compare(saved['optimizer'],previous['optimizer'],exact=True)
                for n,_ in model.named_parameters():S.compare(saved['model'][n],previous['model'][n],exact=True)
            if family=='overflow' and index==0:require(record['skipped']==1,'Genuine injected skip')
            if family in references:
                reference=references[family][index];target=Q.load(root,reference['state'])
                require(all(record[k]==reference[k] for k in ('attempt','successes','input_sha256','skipped','scale','lookahead','learning_rate','growth_tracker')),'Exact continuation transcript')
                require(abs(record['loss']-reference['loss'])<=min(2e-4,1e-4+1e-5*abs(reference['loss'])),'Continuation CE')
                for key in ('rng','scaler','modes','loader_generators'):S.compare(saved[key],target[key],exact=True)
                for key in ('model','optimizer','state'):S.compare(saved[key],target[key],path='state.'+key)
            previous=saved
        require(successes==12,'Full continuation success count')
        if family not in references:references[family]=trial['records']
        else:require(len(trial['records'])==len(references[family]),'Matching continuation attempt count')

def validate_execution(row,spec,root,*,actual=True):
    from .model import build_model
    from .verification import values
    from .fixtures import batch
    from .restart import compare
    shared=Q.load(root,row['packet']);raw=shared['execution'];model=build_model(trim=False)
    expected={n for n,_ in model.named_parameters()}
    compare(raw['inputs'],values(batch(2,65),torch.device('cpu')),exact=True)
    require(raw['initial_parameter_sha256']==row['initial_parameter_sha256']==spec['initial_parameter_sha256']['candidate'],'Fresh checkpoint comparison identity')
    require(len(raw['roles'])==2,'Both raw checkpoint/eager roles')
    a,b=raw['roles'];Q.close(a['logits'],b['logits'],rtol=2e-5,atol=2e-6)
    require(set(a['gradients'])==set(b['gradients'])==expected,'Complete checkpoint gradient inventory')
    for name in expected:
        Q.close(a['gradients'][name],b['gradients'][name],rtol=2e-4,atol=2e-5)
        require(float(a['gradients'][name].norm())>0 and float(b['gradients'][name].norm())>0,'Active actual recomputation route')
    compare(a['cpu_rng'],b['cpu_rng'],exact=True);compare(a['cuda_rng'],b['cuda_rng'],exact=True)
    if actual:require(isinstance(a['cuda_rng'],torch.Tensor) and a['cuda_rng'].dtype==torch.uint8,'Actual CUDA checkpoint RNG')
    bn_names={n for n,_ in model.named_buffers() if n.startswith('pair.')}
    for role in (a,b):
        bn=role['batchnorm'];require(set(bn['after_forward'])==set(bn['after_backward'])==bn_names,'All mutable BN witness fields')
        compare(bn['after_forward'],bn['after_backward'],exact=True)
        require(all(int(v)==1 for n,v in bn['after_forward'].items() if n.endswith('num_batches_tracked')),'One actual BN update')
    precision(row['precision'],'torch.float16' if actual else 'torch.float32','candidate',spec,backward=True)

def validate_failures(row,root,*,mass_policy=None,mass_binding=None,mass_execution='cuda'):
    if mass_policy is not None:
        require(isinstance(mass_binding,dict) and row.get('mass_policy')==mass_policy
            and row.get('binding')==mass_binding,'Bound approved structural mass policy required')
    from . import fixtures,oracle
    from .model import build_model
    from .restart import compare
    require(set(row['cases'])=={'empty','mask','nonfinite'},'Negative input cases')
    raw=Q.load(root,row['packet']);cases=fixtures.structural_cases()
    require(set(raw)==set(row['structural_cases'])==set(cases),'All domain/invariance witnesses')
    model=build_model(trim=False).double().eval();parameters=dict(model.state_dict())
    from .pairs import PairEncoder
    with torch.no_grad():
        for name,v in cases.items():
            geo=raw[name]['geometry'];reference_geo=PairEncoder.geometry(v[2],v[3][:,0])
            compare(geo[1:],reference_geo[1:],exact=True)
            if mass_policy is None:Q.close(geo[0],reference_geo[0],rtol=2e-5,atol=2e-6)
            else:
                Q.close(geo[0][:,:3],reference_geo[0][:,:3],rtol=2e-5,atol=2e-6)
                from part_ev_native_mass.verifier import validate as validate_mass
                validate_mass(v[2],v[3],geo,raw[name].get('mass_witness'),version=mass_policy,
                    binding=dict(mass_binding,purpose='structural_mass',case=name),execution=mass_execution,packed=True)
            expected,_,_=oracle.full(*(t.double() for t in v[:3]),v[3][:,0],parameters,geo)
            Q.close(raw[name]['logits'].double(),expected,rtol=2e-5,atol=2e-6)
    for name in ('permuted','poisoned'):Q.close(raw[name]['logits'],raw['wrapped']['logits'],rtol=2e-5,atol=2e-6)

def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    require(set(checks)==CHECKS and all(r.get('passed') is True for r in checks.values()),'Complete substantive benchmark gates')
    validate_math(checks['math'],packet_root=packet_root)
    from .restart_probe import binding
    require(checks['active_amp']['binding']==checks['active_fp32']['binding']==binding(spec,job_id,gpu),'Bound numerical packets/source/job')
    for key in ('active_fp32','active_amp'):validate_active(checks[key],spec,packet_root)
    require(checks['active_amp']['amp'] is True and checks['active_fp32']['amp'] is False,'Separate numerical roles')
    validate_restart(checks['restart'],spec,packet_root,job_id,gpu)
    learning=checks['learning'];history(learning['history'],learning['attempts'],0,65536.)
    require(learning['successful_updates']==16 and 16<=learning['attempts']<=64 and learning['same_final_bn'] is True,'Actual native Ranger learning')
    packet=Q.load(packet_root,learning['packet'])
    from .model import build_model
    from . import fixtures
    from .verification import values
    from .restart import compare
    model=build_model(trim=False).eval();compare(packet['inputs'],values(fixtures.learning_batch(),torch.device('cpu')),exact=True)
    with torch.no_grad():
        model.load_state_dict(packet['final']);final=torch.nn.functional.cross_entropy(model(*packet['inputs']).float(),packet['labels'])
        same=packet['initial'].copy()
        for name,_ in model.named_buffers():same[name]=packet['final'][name]
        model.load_state_dict(same);initial=torch.nn.functional.cross_entropy(model(*packet['inputs']).float(),packet['labels'])
    require(float(final)<=.99*float(initial),'Learning with identical final BN buffers')
    require(abs(float(final)-learning['final_loss'])<=.002+.002*abs(float(final)) and abs(float(initial)-learning['initial_loss'])<=.002+.002*abs(float(initial)),'Raw learning losses')
    require(checks['execution']['checkpoint_rng'] is True and checks['execution']['batchnorm_once'] is True and checks['execution']['query_chunk']==32,'Actual nested recomputation')
    validate_execution(checks['execution'],spec,packet_root)
    validate_failures(checks['failure_detection'],packet_root)
    replay=checks['stream_replay'];require(replay['real_root_stream'] is True and set(replay['splits'])=={'train','val'},'Both real ROOT streams')
    for item in replay['splits'].values():require(item['next_input_sha256']==item['reference_input_sha256'] and item['private_generator_exact'] is True and item['batch']==512 and item['workers']==2,'Private native streams')
    from .stream_probe import validate as validate_stream
    validate_stream(replay['model_continuation'],packet_root,spec,job_id,gpu)
    from .overflow_probe import validate as validate_overflow
    validate_overflow(checks['overflow'],checks['restart'])
    retention=checks['retention'];require(retention['validation_selection_transaction'] is True and retention['completion_idempotent'] is True,'Transactions and full-completion gate')
    require(set(retention['validation_crash_points'])=={'before_payload','after_payload','before_pointer','after_pointer','after_reclaim'},'Transaction fault inventory')
    require(set(retention['completion_rejections'])=={'step','validated_checks','validation_batches_consumed','successful_updates','best_check','phase'} and set(retention['evaluation_rejections'])=={'incomplete_population','wrong_checkpoint','changed_prediction_chunk'},'S4/S5 rejection tests')
    require(checks['submission']['source_sha256']==spec['source_sha256'] and set(checks['submission']['cases'])=={'initial_dispatch_dependency','duplicate_rejected','unknown_intent_no_retry'},'Submission/source safety probes')
    profile=checks['profile'];require(set(profile['stages'])==PROFILE_SCOPES and profile['events']==2,'Both axes/messages/backward/recompute profiled')
    require(all(r['calls']>0 and finite(r['cpu_us']) and finite(r['device_us']) for r in profile['stages'].values()),'Actual operation profile')
    metric=checks['metrics'];require(metric['events']==5000000 and metric['isolated_cpu_process'] is True and positive(metric['seconds']),'Full-size isolated metric cost')
    require(process_peak(metric['host'])<32*2**30,'Metric host budget')
    from .audit_probe import validate as validate_audit
    validate_audit(checks['audit_pair'],packet_root,spec)

def validate(row,spec,launch,*,packet_root=None):
    require(row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Raw proof checksum')
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'Incomplete benchmark')
    for key,expected in [('campaign_sha256',spec['content_hash']),('launch_sha256',launch['content_hash']),
        ('source_sha256',spec['source_sha256']),('science_sha256',spec['science_sha256']),
        ('data_contents_sha256',spec['data_contents_sha256']),('environment_sha256',digest(spec['environment']))]:
        require(row.get(key)==expected,'Evidence identity: '+key)
    require(row['parameters']==COUNTS and positive(row['seconds']) and row['seconds']<=POLICY['max_seconds'],'Complete benchmark duration/capacity')
    runtime=row['runtime'];gpu=runtime['gpu']
    require(runtime.get('fp16_reduced_precision_reduction') is True,'Frozen native FP16 reduction policy')
    require(runtime['cudnn_version']==spec['environment']['cudnn_version'],'Observed cuDNN library identity')
    require(runtime['platform']=='tigris' and runtime['resources']==PLATFORM and runtime['global_batch']==512 and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False and 'GH200' in gpu['name'] and positive(gpu['total_memory']) and type(gpu['cuda_rng_state_bytes']) is int and gpu['cuda_rng_state_bytes']>0,'Observed one-GH200 runtime')
    memory=row['memory'];require(0<memory['allocated']<=memory['reserved']<.90*gpu['total_memory']
        and memory['host'].get('samples',0)>0 and host_peak([memory['host']])<.90*128*2**30,'Complete benchmark transient memory')
    validate_checks(row['checks'],spec,packet_root=packet_root,job_id=row['job_id'],gpu=gpu);require(set(row['models'])==set(COUNTS),'Both disposable timing arms')
    for arm,model in row['models'].items():
        require(model['arm']==arm and model['parameters']==COUNTS[arm] and model['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm] and positive(model['cold_start_seconds']),'Fresh timing initialization')
        cold=model['cold_probe'];require(cold['from_process_entry'] is True and cold['events']==512
            and positive(cold['seconds']) and cold['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm]
            and cold['first_batch_sha256']==model['training']['first_batch_sha256'] and model['cold_start_seconds']>=cold['seconds'],
            'Actual cold process startup and first fetch')
        timed(model['training'],warmup=POLICY['warmup'],steps=POLICY['measured'],windows=POLICY['windows'],arm=arm,spec=spec)
        timed(model['stress'],warmup=10,steps=40,windows=[40],arm=arm,spec=spec,capacity=True)
        v=model['validation'];require(v['events']==128000 and positive(v['seconds']) and 0<=v['metric_seconds']<v['seconds'],'Actual validation timing')
        precision(v['precision'],'torch.float32',arm,spec)
        for key,batch,warm,steps in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]:
            inf=model['inference'][key];require((inf['batch'],inf['particles'],inf['warmup'],inf['steps'])==(batch,128,warm,steps) and positive(inf['seconds']),'Complete full-length inference')
            precision(inf['precision'],'torch.float32',arm,spec)
        memory=model['memory'];require(0<memory['allocated']<=memory['reserved']<.90*gpu['total_memory'],'Transient GPU allocated/reserved peak')
        require(memory['host'].get('samples',0)>0 and host_peak([memory['host']]+[w['host'] for k in ('training','stress') for w in model[k]['windows']])<.90*128*2**30,'Transient host peak')
        require(len(model['freed_live_bytes'])==4 and max(model['freed_live_bytes'])-min(model['freed_live_bytes'])<=64*2**20,'Settled graph lifetime')
    require(row['models']['control']['training']['first_batch_sha256']==row['models']['candidate']['training']['first_batch_sha256'],'Comparable real stream inputs')
    candidate=row['models']['candidate'];io=candidate['io'];file=candidate['finite_file']
    require(set(candidate['adversarial'])=={'near_collinear','mixed_multiplicity'},'Actual adversarial maximum-shape cases')
    for stress in candidate['adversarial'].values():timed(stress,warmup=10,steps=40,windows=[40],arm='candidate',spec=spec)
    require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True and len(io['samples'])==3,'Three complete checkpoint I/O trials')
    from .model import build_model
    from .restart import validate_payload
    io_model=build_model(trim=False)
    for sample in io['samples']:
        raw=Q.load(packet_root,sample['raw_state']);validate_payload(raw,io_model,{'probe':'disposable_io'},cuda_bytes=gpu['cuda_rng_state_bytes'])
        validate_io_cursor(raw['state'], candidate['training'])
    for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds','restart_bytes','weights_bytes'):
        require(all(positive(r[k]) for r in io['samples']) and io[k]==max(r[k] for r in io['samples']),'Worst-of-three measured I/O '+k)
    p=COUNTS['candidate'];require(io['restart_bytes']<=24*p+16*2**20 and io['weights_bytes']<=8*p+2*2**20,'Populated storage allowance')
    require(file['passed'] is True and file['events']==100000 and file['file']['num_entries']==100000 and file['reader']=='native_finite_file_workers0' and all(positive(file[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),'Complete finite-file evaluation I/O')
    for split in ('train','val'):
        replay=candidate['replay_timing'];windows=replay[split+'_windows']
        require([r['batches'] for r in windows]==[64,128,64] and all(positive(r['seconds']) for r in windows),'Complete future replay timing windows')
        require(replay[split+'_seconds_per_batch']==max(r['seconds']/r['batches'] for r in windows),'Reconstructed worst replay cost')
    require(0<row['storage']['probe_bytes']<=POLICY['benchmark_bytes'] and 0<row['storage']['source_bytes']<=POLICY['source_bytes'],'Owned storage ceilings')
    from .protocol import proof_storage
    require(row['storage']['proof_categories']==proof_storage(packet_root),'Reconstructed sealed proof-category ceilings')
    return candidate

def summarize(row,spec,launch,*,packet_root=None):
    result=dict(schema=SCHEMA,passed=False,complete=row.get('complete',False),authorizes_training=False,failures=[],recommendation=None)
    try:
        m=validate(row,spec,launch,packet_root=packet_root)
        audit=row['admission_audit']
        require(positive(audit['seconds']) and set(audit['operations'])=={'prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads'},'Measured complete admission startup audit')
        result['recommendation']=recommend(m,m['validation'],m['io'],m['cold_start_seconds'],m['replay_timing'],row['checks']['metrics']['seconds'],m['finite_file'],launch,audit_seconds=audit['seconds'])
        result['passed']=True
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError,IndexError,AttributeError,OSError) as error:result['failures'].append(type(error).__name__+': '+str(error))
    return result
