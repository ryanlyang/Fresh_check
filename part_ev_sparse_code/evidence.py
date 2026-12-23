"""Independent reconstruction of raw mathematical and actual GH200 admission evidence."""
from pathlib import Path
import math
import torch
from part_ev_fullscale.protocol import digest
from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,PROFILE_SCOPES,AMP_GRADIENT_POLICY
from . import packets as Q

def require(value,message):
    if not value:raise ValueError(message)
def finite(value):return type(value) in (float,int) and math.isfinite(value)
def positive(value):return finite(value) and value>0
def hash_string(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def precision(row,dtype,arm,spec,*,backward=False):
    from .precision import validate
    validate(row,dtype,candidate=arm=='candidate',inventory=spec['linear_inventories'][arm],backward=backward)

def validate_math(row,*,small=False,packet_root=None):
    from .model import build_model,nonzero_clone
    from . import oracle as O,fixtures
    from .verification import values,geometry
    from .restart import compare
    from .core_checks import reconstruct
    require(row['execution']=='cpu_fp64_independent' and (row['case_n'],row['case_seed'],row['state_clone_seed'])==(65,618,618),'Frozen full mathematics fixture')
    require(row['parameters']==2327478 and row['gradient_tensors']==293,'Mathematical inventory metadata')
    raw=Q.load(packet_root,row['packet']);model=nonzero_clone(build_model(trim=False,checkpointed=False),618).double().eval()
    compare(raw['state'],dict(model.state_dict()),exact=True)
    compare(raw['inputs'],values(fixtures.batch(2,65,seed=618),torch.device('cpu'),torch.float64),exact=True)
    compare(raw['geometry'],geometry(raw['inputs'][2]),exact=True)
    physical=Q.close(raw['geometry'],O.geometry(raw['inputs'][2]),rtol=2e-5,atol=2e-6)
    require(row['physical']==physical,'Reconstructed physical diagnostic/limits')
    parameters={n:p.detach().clone().requires_grad_() for n,p in model.named_parameters()}
    parameters.update({n:b.clone() for n,b in model.named_buffers()})
    expected,_=O.full(raw['inputs'][1],raw['inputs'][3][:,0],parameters,raw['geometry'].double())
    for key in ('actual','reference'):Q.close(raw[key],expected,rtol=1e-8,atol=1e-10)
    gradients=torch.autograd.grad((expected*torch.arange(1,11,dtype=torch.float64)/10).sum(),tuple(parameters[n] for n,_ in model.named_parameters()))
    names={n for n,_ in model.named_parameters()}
    require(names==set(row['active'])==set(raw['actual_gradients'])==set(raw['reference_gradients']) and len(names)==293,'Every active mathematical tensor')
    for (name,_),g in zip(model.named_parameters(),gradients):
        for key in ('actual_gradients','reference_gradients'):Q.close(raw[key][name],g,rtol=1e-7,atol=1e-9)
        require(float(g.norm())>1e-12,'Active all-route reference')
    require(set(row['checks'])==names|{'logits'},'Whole-program numerical coverage')
    for name,c in row['checks'].items():
        require((c['rtol'],c['atol'])==((1e-8,1e-10) if name=='logits' else (1e-7,1e-9)) and 0<=c['maximum_tolerance_ratio']<=1,'Frozen mathematical limits')
    reconstruct(row['core'],packet_root)

def validate_geometry(vectors,raw,*,context='',geometry_policy=None,witness=None,binding=None,execution='cuda'):
    if geometry_policy is not None:
        from part_ev_native_geometry.verifier import validate
        return validate(vectors.float(),raw,witness,version=geometry_policy,binding=binding,execution=execution)
    from . import oracle as O
    v=vectors.float();expected=O.geometry(v)
    require(raw.shape==expected.shape and raw.dtype==torch.float32 and bool(raw.isfinite().all()),'Native physical feature shape/dtype/domain')
    try:Q.close(raw[:,:3],expected[:,:3],rtol=2e-5,atol=2e-6)
    except ValueError as error:
        # Retain the original gate and identify the physical operand that
        # failed; CUDA/distributed wrappers otherwise erase this call site.
        delta=(raw[:,:3].double()-expected[:,:3].double()).abs()
        ratios=delta/(2e-6+2e-5*expected[:,:3].double().abs())
        flat=int(ratios.argmax());pairs=ratios.shape[-1]
        jet=flat//(3*pairs);feature=(flat//pairs)%3;pair=flat%pairs
        i,j=torch.tril_indices(v.shape[-1],v.shape[-1])
        name=('log_kt','log_z','log_delta')[feature]
        raise ValueError(f'Physical geometry {context} feature={name} jet={jet} pair=({int(i[pair])},{int(j[pair])}) '
            f'ratio={float(ratios[jet,feature,pair])} max_abs_error={float(delta.max())} '
            f'actual={float(raw[jet,feature,pair])} oracle_fp32={float(expected[jet,feature,pair])}') from error
    # Energy-minus-momentum cancellation is checked in its own FP32 arithmetic
    # domain, not by replacing the learned inputs with recomputed FP64 geometry.
    # Eight eps times sum-of-squares bounds the input additions, four squares,
    # three-term sum and final subtraction, including backend reduction order.
    i,j=torch.tril_indices(v.shape[-1],v.shape[-1]);a=v.double()[:,:,i];b=v.double()[:,:,j];total=a+b
    exact=total[:,3].square()-total[:,:3].square().sum(1)
    bound=8*torch.finfo(torch.float32).eps*total.square().sum(1)
    low=(exact-bound).clamp_min(1e-8).log();high=(exact+bound).clamp_min(1e-8).log()
    require(bool(((raw[:,3].double()>=low-2e-6)&(raw[:,3].double()<=high+2e-6)).all()),'Native FP32 mass arithmetic roundoff envelope')

def validate_probe_scale(packet,expected_names):
    probe=packet.get('fp16_probe',{})
    require(set(probe)=={'scale','scaled'} and type(probe['scale']) is int and
            probe['scale']==AMP_GRADIENT_POLICY['fp16_probe_loss_scale'],'Fixed FP16 probe loss scale')
    scaled=probe['scaled'];unscaled=packet['gradients']['fp16']
    require(set(scaled)==set(unscaled)==expected_names,'Complete scaled gradient evidence')
    for name,value in scaled.items():
        require(value.dtype==unscaled[name].dtype==torch.float32 and bool(value.isfinite().all()) and
                torch.equal(value/probe['scale'],unscaled[name]),'FP16 gradient unscale mismatch: '+name)

def validate_active(row,spec,root,*,actual=True,geometry_policy=None,geometry_binding=None,geometry_execution='cuda'):
    if geometry_policy is not None:
        require(isinstance(geometry_binding,dict) and row.get('geometry_policy')==geometry_policy and row.get('binding')==geometry_binding,
            'Bound scoped native geometry policy required')
    from .model import build_model,nonzero_clone
    from . import oracle as O,fixtures
    from .verification import values
    from .restart import compare
    if actual:require(row['execution']=='gh200','Actual GH200 numerical execution')
    require(row['parameters']==2327478 and row['gradient_tensors']==293,'Full candidate numerical inventory')
    expected_names={p['name'] for p in spec['model_inventories']['candidate']}
    require(set(row['active'])==expected_names and len(row['cases'])==3,'Full gradient case/name coverage')
    roles=('fp16','fp32','fp64') if row['amp'] else ('fp32','fp64');active_units={r:set() for r in roles}
    for ref,(n,seed) in zip(row['cases'],AMP_GRADIENT_POLICY['gradient_cases']):
        r=Q.load(root,ref);require((r['n'],r['seed'])==(n,seed),'Frozen gradient case identity')
        require('failure' not in r,'Failed gradient fixture cannot authorize production')
        if row['amp'] or 'fp16' in r['gradients']:
            validate_probe_scale(r,expected_names)
        case=f'n={n} seed={seed}'
        compare(r['inputs'],values(fixtures.batch(2,n,seed=seed),torch.device('cpu')),exact=True)
        opts={} if geometry_policy is None else dict(geometry_policy=geometry_policy,
            witness=r.get('geometry_witness'),binding=dict(geometry_binding,purpose='gradient',n=n,seed=seed),execution=geometry_execution)
        validate_geometry(r['inputs'][2],r['geometry'],context=case,**opts)
        model=nonzero_clone(build_model(trim=False,checkpointed=False),seed).double().eval()
        params={name:p.detach().clone().requires_grad_() for name,p in model.named_parameters()};params.update(dict(model.named_buffers()))
        x=r['inputs'];expected,codes=O.full(x[1].double(),x[3][:,0],params,r['geometry'].double(),return_codes=True)
        Q.close(r['outputs']['fp64'],expected,rtol=1e-8,atol=1e-10)
        derived=torch.autograd.grad((expected*torch.arange(1,11,dtype=torch.float64)/10).sum(),tuple(params[name] for name,_ in model.named_parameters()))
        require(set(r['gradients']['fp64'])==expected_names,'Independent gradient reference coverage')
        for (name,_),g in zip(model.named_parameters(),derived):Q.close(r['gradients']['fp64'][name],g,rtol=1e-7,atol=1e-9)
        Q.compare_gradients(r['gradients']['fp32'],r['gradients']['fp64'],context=f'{case} fp32_vs_fp64')
        Q.close(r['outputs']['fp32'].double(),r['outputs']['fp64'],rtol=2e-5,atol=2e-6)
        if row['amp']:
            for role in ('fp32','fp64'):
                Q.compare_gradients(r['gradients']['fp16'],r['gradients'][role],amp=True,context=f'{case} fp16_vs_{role}')
                for a,b in zip(r['outputs']['fp16'],r['outputs'][role]):Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
        for role in roles:
            require(set(r['gradients'][role])==expected_names,'Complete observed gradient role')
            for name,g in r['gradients'][role].items():
                for key,unit in Q.gradient_units(name,g).items():
                    if bool(unit.isfinite().all()) and float(unit.double().norm())>0:active_units[role].add(key)
        samples=Q.load(root,r['coding_samples'])
        from .health import validate_sample
        require(set(roles)<=set(samples),'All raw code precision roles')
        positions=torch.tensor([(b,i) for b in range(min(2,len(x[3]))) for i in torch.where(x[3][b,0])[0].tolist()[:8]],dtype=torch.int64)
        for role in roles:
            require(set(samples[role])=={str(i) for i in range(8)},'Every block sampled before hidden LN')
            for block in range(8):
                sample=samples[role][str(block)];validate_sample(sample)
                compare(sample['positions'],positions,exact=True);compare(sample['valid'],x[3][:2,0],exact=True)
                for key,name in [('raw_dictionary','raw_dictionary'),('threshold_raw','threshold_raw'),('step_raw','step_raw')]:
                    expected_parameter=params[f'mod.blocks.{block}.coding.{name}'].detach()
                    if role!='fp64':expected_parameter=expected_parameter.float()
                    compare(sample[key],expected_parameter,exact=True)
                if role=='fp64':
                    b,i=positions.unbind(-1)
                    for key in ('x','a','t1','c1','reconstruction','feedback','t2','c2'):
                        Q.close(sample[key],codes[block][key][i,b],rtol=1e-8,atol=1e-10)
        activity={role:{str(i):dict(t1_sign_changes=int(((samples[role][str(i)]['t1']>0)!=(samples['fp64'][str(i)]['t1']>0)).sum()),
          t2_sign_changes=int(((samples[role][str(i)]['t2']>0)!=(samples['fp64'][str(i)]['t2']>0)).sum()),
          cast_activity_changes=int(((samples[role][str(i)]['returned']>0)!=(samples['fp64'][str(i)]['returned']>0)).sum()))
          for i in range(8)} for role in samples}
        require(r['code_active_set_changes']==activity,'Reconstructed code active-set diagnostics')
        pairs={'fp32_vs_fp64':('fp32','fp64',False)}
        if 'fp16' in r['gradients']:pairs.update({'fp16_vs_'+role:('fp16',role,True) for role in ('fp32','fp64')})
        require(set(r['numerical_diagnostics'])==set(pairs),'Every elementwise/norm error diagnostic')
        for key,(a,b,is_amp) in pairs.items():
            derived_stats=Q.compare_gradients(r['gradients'][a],r['gradients'][b],amp=is_amp,context=f'{case} {key}')
            reported=r['numerical_diagnostics'][key];require(reported.keys()==derived_stats.keys(),'Numerical diagnostic unit coverage')
            for name,stats in derived_stats.items():
                require(reported[name].keys()==stats.keys(),'Numerical statistic coverage')
                for field,value in stats.items():
                    actual_value=reported[name][field]
                    require(math.isclose(actual_value,value,rel_tol=1e-10,abs_tol=1e-12) if type(value) is float else actual_value==value,'Reconstructed numeric diagnostic')
    units=set()
    for name,p in model.named_parameters():units.update(Q.gradient_units(name,p))
    require(len(units)==467 and all(u==units for u in active_units.values()),'Active tensor/QKV/EV-State head/two-step routes')
    if row['amp']:
        shared=Q.load(root,row['shared_state']);model=build_model(trim=False).double().eval()
        if geometry_policy is not None:
            from part_ev_native_geometry.verifier import validate_pool
            validate_pool(shared,{f'n{n}_s{s}' for s in AMP_GRADIENT_POLICY['forward_seeds'] for n in AMP_GRADIENT_POLICY['forward_lengths']})
        compare({n:v.float() for n,v in model.state_dict().items() if v.is_floating_point()},
                {n:v for n,v in shared['state'].items() if v.is_floating_point()},exact=True)
        required=[(n,s) for s in AMP_GRADIENT_POLICY['forward_seeds'] for n in AMP_GRADIENT_POLICY['forward_lengths']]
        require(len(row['forward_cases'])==len(required),'All sixteen forward fixtures')
        for ref,case in zip(row['forward_cases'],required):
            r=Q.load(root,ref);require((r['n'],r['seed'])==case,'Forward fixture identity')
            compare(r['inputs'],values(fixtures.batch(2,case[0],seed=case[1]),torch.device('cpu')),exact=True)
            opts={} if geometry_policy is None else dict(geometry_policy=geometry_policy,
                witness=shared['geometry_witnesses'][r['geometry_key']],
                binding=dict(geometry_binding,purpose='forward',n=case[0],seed=case[1]),execution=geometry_execution)
            validate_geometry(r['inputs'][2],shared['geometries'][r['geometry_key']],context=f'forward n={case[0]} seed={case[1]}',**opts)
            with torch.no_grad():expected,_=O.full(r['inputs'][1].double(),r['inputs'][3][:,0],dict(model.state_dict()),shared['geometries'][r['geometry_key']].double())
            Q.close(r['outputs']['fp64'],expected,rtol=1e-8,atol=1e-10)
            Q.close(r['outputs']['fp32'].double(),expected,rtol=2e-5,atol=2e-6)
            for role in ('fp32','fp64'):
                for a,b in zip(r['outputs']['fp16'],r['outputs'][role]):Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
                Q.close(torch.nn.functional.cross_entropy(r['outputs']['fp16'].double(),r['labels']),torch.nn.functional.cross_entropy(r['outputs'][role].double(),r['labels']),rtol=.002,atol=.002)

def validate_execution(row,spec,root,*,actual=True):
    from .model import build_model
    from .verification import values
    from .fixtures import batch
    from .restart import compare
    raw=Q.load(root,row['packet'])['execution'];model=build_model(trim=False)
    compare(raw['inputs'],values(batch(2,65),torch.device('cpu')),exact=True)
    require(raw['initial_parameter_sha256']==row['initial_parameter_sha256']==spec['initial_parameter_sha256']['candidate'],'Fresh checkpoint comparison')
    require(len(raw['roles'])==2,'Both checkpoint/eager roles')
    a,b=raw['roles'];Q.close(a['logits'],b['logits'],rtol=2e-5,atol=2e-6)
    names={n for n,_ in model.named_parameters()};require(set(a['gradients'])==set(b['gradients'])==names,'Full checkpoint gradient inventory')
    for name in names:Q.close(a['gradients'][name],b['gradients'][name],rtol=2e-4,atol=2e-5)
    compare(a['cpu_rng'],b['cpu_rng'],exact=True);compare(a['cuda_rng'],b['cuda_rng'],exact=True)
    if actual:require(isinstance(a['cuda_rng'],torch.Tensor) and a['cuda_rng'].dtype==torch.uint8,'Actual CUDA checkpoint RNG')
    names={n for n,_ in model.named_buffers()}
    for role in (a,b):
        bn=role['batchnorm'];require(set(bn['after_forward'])==set(bn['after_backward'])==names,'All13 native mutable BN witnesses')
        compare(bn['after_forward'],bn['after_backward'],exact=True)
        counters=[v for n,v in bn['after_forward'].items() if n.endswith('num_batches_tracked')]
        require(len(counters)==13 and all(int(v)==1 for v in counters),'One native BN update per forward')
    precision(row['precision'],'torch.float16' if actual else 'torch.float32','candidate',spec,backward=True)

def validate_failures(row,root,*,geometry_policy=None,geometry_binding=None,geometry_execution='cuda',
        mass_policy=None,mass_binding=None,mass_execution='cuda'):
    if geometry_policy is not None:
        require(isinstance(geometry_binding,dict) and row.get('geometry_policy')==geometry_policy and row.get('binding')==geometry_binding,
            'Bound structural geometry policy required')
    if mass_policy is not None:
        require(isinstance(mass_binding,dict) and row.get('mass_policy')==mass_policy
            and row.get('binding')==mass_binding,'Bound approved structural mass policy required')
    from . import fixtures,oracle as O
    from .model import build_model
    from .verification import geometry
    require(set(row['cases'])=={'empty','mask','nonfinite'},'Native invalid input rejection')
    raw=Q.load(root,row['packet']);cases=fixtures.structural_cases()
    require(set(raw)==set(cases)==set(row['structural_cases']),'Native structural fixture coverage')
    model=build_model(trim=False).double().eval();params=dict(model.state_dict())
    with torch.no_grad():
        for name,x in cases.items():
            if geometry_policy is None:
                channels=slice(None) if mass_policy is None else slice(0,3)
                Q.close(raw[name]['geometry'][:,channels],geometry(x[2])[:,channels],rtol=2e-5,atol=2e-6)
            else:
                validate_geometry(x[2],raw[name]['geometry'],geometry_policy=geometry_policy,
                    witness=raw[name].get('geometry_witness'),binding=dict(geometry_binding,purpose='structural',case=name),execution=geometry_execution)
                if mass_policy is None:Q.close(raw[name]['geometry'][:,3],geometry(x[2])[:,3],rtol=2e-5,atol=2e-6)
            if mass_policy is not None:
                from part_ev_native_mass.verifier import validate as validate_mass
                validate_mass(x[2],x[3],raw[name]['geometry'],raw[name].get('mass_witness'),version=mass_policy,
                    binding=dict(mass_binding,purpose='structural_mass',case=name),execution=mass_execution)
            out,_=O.full(x[1].double(),x[3][:,0],params,raw[name]['geometry'].double())
            Q.close(raw[name]['logits'].double(),out,rtol=2e-5,atol=2e-6)
    Q.close(raw['wrapped']['logits'],raw['permuted']['logits'],rtol=2e-5,atol=2e-6)

CHECKS={'retention', 'math', 'execution', 'submission', 'restart', 'audit_pair', 'overflow', 'active_amp', 'failure_detection', 'learning', 'stream_replay', 'active_fp32', 'profile', 'metrics'}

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
        expected_body=[128,512,128]
        for item in shapes:
            require(item['body']==[expected_body]*8 and item['inputs']==[[512,c,128] for c in (2,17,4,1)]
                and (item['valid_min'],item['valid_max'],item['valid_total'])==(128,128,512*128),'Measured512x128 full backward/recompute capacity')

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


def validate_learning(learning,packet_root,*,actual=True):
    skips,_,_=history(learning['history'],learning['attempts'],0,65536. if actual else 1.,enabled=actual)
    require(learning['successful_updates']==16 and 16<=learning['attempts']<=64 and learning['same_final_bn'] is True,'Actual native Ranger learning')
    require(learning['attempts']-skips==16,'Sixteen observed successful native updates')
    packet=Q.load(packet_root,learning['packet'])
    from .model import build_model
    from . import fixtures
    from .verification import values
    from .restart import compare
    model=build_model(trim=False).eval();compare(packet['inputs'],values(fixtures.learning_batch(),torch.device('cpu')),exact=True)
    compare(packet['labels'],fixtures.learning_batch()[1]['_label_'],exact=True)
    compare(packet['initial'],dict(model.state_dict()),exact=True)
    require(set(learning['active'])=={n for n,_ in model.named_parameters()},'Learning parameter-route coverage')
    from .health import validate as validate_health,validate_sample
    validate_health(packet['first_health'])
    require(packet['first_health']['attempt']==1,'Learning begins at fresh first attempt')
    for block,sample in packet['first_health']['blocks'].items():
        prefix=f'mod.blocks.{block}.coding.'
        for key in ('raw_dictionary','threshold_raw','step_raw'):compare(sample[key],packet['initial'][prefix+key],exact=True)
        require(validate_sample(sample)['offdiagonal_code_difference_norm']>1e-12,'Actual pre-dropout cross-atom revision in learning')
    with torch.no_grad():
        model.load_state_dict(packet['final']);final=torch.nn.functional.cross_entropy(model(*packet['inputs']).float(),packet['labels'])
        same=packet['initial'].copy()
        for name,_ in model.named_buffers():same[name]=packet['final'][name]
        model.load_state_dict(same);initial=torch.nn.functional.cross_entropy(model(*packet['inputs']).float(),packet['labels'])
    require(float(final)<=.99*float(initial),'Learning with identical final BN buffers')
    require(abs(float(final)-learning['final_loss'])<=.002+.002*abs(float(final)) and abs(float(initial)-learning['initial_loss'])<=.002+.002*abs(float(initial)),'Raw learning losses')


def validate_io(io,training,packet_root,*,cuda_bytes=None):
    """Rebuild populated I/O proof, including the actual periodic health state."""
    require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True and len(io['samples'])==3,'Three complete checkpoint I/O trials')
    from .model import build_model
    from .restart import validate_payload,compare
    from .health import validate as validate_health
    model=build_model(trim=False);health=Q.load(packet_root,training['last_health_packet']);validate_health(health)
    count=len(training['warmup_history'])+len(training['attempts'])
    require(count>0 and health['attempt']<=count,'Actual timing health position')
    for sample in io['samples']:
        raw=Q.load(packet_root,sample['raw_state']);validate_payload(raw,model,{'probe':'disposable_io'},cuda_bytes=cuda_bytes)
        require(raw['state']['step']==count,'Populated I/O follows all measured real-stream attempts')
        require(raw['state']['last_health'] is not None,'I/O includes actual bounded health payload')
        compare(raw['state']['last_health'],health,exact=True)
    for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds','restart_bytes','weights_bytes'):
        require(all(positive(r[k]) for r in io['samples']) and io[k]==max(r[k] for r in io['samples']),'Worst-of-three measured I/O '+k)
    p=COUNTS['candidate'];require(io['restart_bytes']<=24*p+16*2**20 and io['weights_bytes']<=8*p+2*2**20,'Populated storage allowance')


def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    require(set(checks)==CHECKS and all(r.get('passed') is True for r in checks.values()),'Complete substantive benchmark gates')
    validate_math(checks['math'],packet_root=packet_root)
    from .restart_probe import binding
    require(checks['active_amp']['binding']==checks['active_fp32']['binding']==binding(spec,job_id,gpu),'Bound numerical packets/source/job')
    for key in ('active_fp32','active_amp'):validate_active(checks[key],spec,packet_root)
    require(checks['active_amp']['amp'] is True and checks['active_fp32']['amp'] is False,'Separate numerical roles')
    validate_restart(checks['restart'],spec,packet_root,job_id,gpu)
    validate_learning(checks['learning'],packet_root)
    require(checks['execution']['checkpoint_rng'] is True and checks['execution']['batchnorm_once'] is True and checks['execution']['query_chunk']==64,'Actual nested recomputation')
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
    profile=checks['profile'];require(set(profile['stages'])==PROFILE_SCOPES and profile['events']==2,'Native attention/coding/reconstruction/backward/recompute profiled')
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
        timed(model['training'],warmup=20,steps=4200,windows=POLICY['windows'],arm=arm,spec=spec)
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
    validate_io(io,candidate['training'],packet_root,cuda_bytes=gpu['cuda_rng_state_bytes'])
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
