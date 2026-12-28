"""CPU reconstruction of source and distributed proofs before any production."""
from pathlib import Path
from contextlib import contextmanager
import math
import torch
from .context import context
from .config import SCHEMA,PLATFORM,COUNTS,POLICY,PROFILE_SCOPES
from .continuation import recommend
from .memory_evidence import validate as memory_trace
from .loader_evidence import validate_group,validate_shutdown
from . import proofs as Q

M=context().source('evidence')
require=M.require;positive=M.positive;finite=M.finite
CHECKS={'independent','gradients','normalization','failures','learning','restart','stream_replay','actual_model_continuation','profile','metrics','software'}

def ranks(rows):require(isinstance(rows,list) and len(rows)==2 and [r['rank'] for r in rows]==[0,1],'Both actual rank records required')
def validate_math(*args,**kwargs):return M.validate_math(*args,**kwargs)
def process_peak(row):return M.process_peak(row)

def precision(row,dtype,arm,spec,*,backward=False,forwards=1):
    from .precision import validate
    coverage=dict(forwards=forwards) if 'forward_calls' in row else {}
    validate(row,dtype,candidate=arm=='candidate',inventory=spec['linear_inventories'][arm],backward=backward,**coverage)
    if 'forward_calls' in row:
        require(type(row['forward_calls']) is int and row['forward_calls']==forwards,'Complete measured forward precision coverage')
    if backward:require(sum(row.get('gradient_buckets',[]))==COUNTS[arm],'Full actual DDP bucket inventory')

def health_inventory(row,spec):
    context().source('health').validate(row)
    sizes={p['name']:p['parameters'] for p in spec['model_inventories']['candidate']}
    require(set(row['gradients'])==set(sizes) and all(row['gradients'][n]['elements']==v for n,v in sizes.items()),'Complete rank health inventory')

def timed(row,*,warmup,steps,windows,arm,spec,capacity=False,full_population=False):
    require((row['warmup'],row['measured_steps'],row['global_batch'],row['local_batch'])==(warmup,steps,512,256),'Complete global/local timing batch and work')
    skipped,counter,scale=M.history(row['warmup_history'],warmup,row['initial_lookahead'],row['initial_scale'],growth_tracker=row['initial_growth_tracker'])
    require(row['measured_initial_lookahead']==counter and row['measured_initial_scale']==scale,'Settled optimizer/scaler handoff')
    growth=row['warmup_history'][-1]['growth_tracker'] if warmup else row['initial_growth_tracker']
    require(row['measured_initial_growth_tracker']==growth,'Settled scaler growth position')
    skipped,counter,scale=M.history(row['attempts'],steps,counter,scale,first=warmup+1,growth_tracker=growth)
    require(skipped==row['skips'] and skipped<.05*steps and counter==row['final_lookahead'] and scale==row['final_scale'],'Complete shared update/skip history')
    require([w['steps'] for w in row['windows']]==windows and all(positive(w['seconds']) for w in row['windows']),'Complete timed windows')
    require(math.isclose(sum(w['seconds'] for w in row['windows']),row['seconds'],rel_tol=1e-8,abs_tol=1e-6),'Measured timing total')
    require(M.hash_string(row['first_batch_sha256']) and row['first_fetch_seconds']>=0,'Actual input and first fetch')
    require(positive(row['settling_seconds']) and row['settling_seconds']>=row['first_fetch_seconds'],'Complete first-fetch and forward/backward/optimizer settling cost')
    precision(row['precision'],'torch.float16',arm,spec,backward=True)
    shapes=row['shape_witnesses'];require([p['attempt'] for p in shapes]==[1,warmup+steps],'First and last actual body shapes')
    blocks=8 if arm=='control' or context().C.METHOD!='reciprocal_refinement' else 2
    for proof in shapes:
        require(len(proof['inputs'])==4 and all(s[0]==256 for s in proof['inputs']) and len(proof['body'])==blocks,'Actual entire local body/batch inventory')
        require(1<=proof['valid_min']<=proof['valid_max']<=128 and proof['valid_total']>=256,'Actual local valid population')
        for shape in proof['body']:
            if arm=='candidate' and context().C.METHOD=='measurement_axial':
                require(len(shape)==4 and shape[0]==256 and shape[2:]==[4,64],'Full axial family body shape')
            else:require(len(shape)==3 and shape[1:]==[256,128],'Full native-width body shape')
        if capacity:
            require(all(shape[-1]==128 for shape in proof['inputs']) and proof['valid_max']==128,'Maximum input capacity, including valid N=128 jets')
            axis=1 if arm=='candidate' and context().C.METHOD=='measurement_axial' else 0
            require(all(shape[axis]==128 for shape in proof['body']),'No hidden sequence trimming in capacity evidence')
        if full_population:require(proof['valid_min']==128 and proof['valid_total']==256*128,'Full local 256 x 128 real-particle training capacity')

def validate_gradients(rows,spec,root):
    from .verification import geometry,activate
    from part_ev_screen.data import batch_fingerprint
    ctx=context();ranks(rows);names={p['name'] for p in spec['model_inventories']['candidate']}
    close=ctx.source('packets').close
    for rank,proof in enumerate(rows):
        require(proof['world_size']==2 and proof['gradient_tensors']==len(names) and len(proof['cases'])==3,'Full DDP gradient case inventory')
        active=set()
        for n,ref in zip((3,7,128),proof['cases']):
            packet=Q.load(root,ref);raw=ctx.source('fixtures').batch(8,n,seed=618,counts=[n]*8)
            require(packet['n']==n and packet['rank']==rank and packet['world_size']==2,'Gradient witness execution identity')
            require(batch_fingerprint(packet['global_input'])==batch_fingerprint(raw) and batch_fingerprint(packet['rank_input'])==batch_fingerprint(ctx.runtime.split_batch(raw,rank,2)),'Declared rank sharding and inputs')
            model=ctx.model.build_model(trim=False,checkpointed=False).eval();activate(model)
            ctx.restart.compare(ctx.restart.cpu_copy(model.state_dict()),packet['state'],exact=True)
            xs,y=ctx.runtime.tensors(raw,torch.device('cpu'))
            with geometry(model,raw):
                logits=model(*xs);torch.nn.functional.cross_entropy(logits.float(),y).backward()
            close(packet['reference_logits'],logits.detach(),rtol=2e-5,atol=2e-6)
            close(packet['actual_logits'],logits.detach().chunk(2)[rank],rtol=2e-5,atol=2e-6)
            require(set(packet['actual_gradients'])==set(packet['reference_gradients'])==names,'Every distributed parameter tensor')
            for name,p in model.named_parameters():
                require(p.grad is not None,'CPU serial gradient disconnected')
                close(packet['reference_gradients'][name],p.grad,rtol=2e-4,atol=2e-5)
                close(packet['actual_gradients'][name],packet['reference_gradients'][name],rtol=2e-4,atol=2e-5)
                if bool(packet['actual_gradients'][name].count_nonzero()):active.add(name)
            ctx.model.close(model)
        require(active==set(proof['active'])==names,'All nonzero distributed routes')

def validate_normalization(rows,root,*,actual=True):
    ctx=context();ranks(rows);close=ctx.source('packets').close
    for rank,proof in enumerate(rows):
        require(proof['world_size']==2 and proof['execution']==('CUDA_native_SyncBatchNorm' if actual else 'CPU_Gloo_equation_emulation'),'Normalization execution authority')
        packet=Q.load(root,proof['packet']);g=torch.Generator().manual_seed(617)
        arrays=[torch.randn(1,3,5,generator=g),torch.randn(1,3,9,generator=g)]
        ctx.restart.compare(packet['inputs'],arrays,exact=True)
        x=torch.cat(arrays,2).double().requires_grad_()
        weight=torch.ones(3,dtype=torch.float64,requires_grad=True);bias=torch.zeros(3,dtype=torch.float64,requires_grad=True)
        mean=x.mean((0,2));centered=x-mean[None,:,None];variance=centered.square().mean((0,2))
        out=centered*torch.rsqrt(variance[None,:,None]+1e-5)*weight[None,:,None]+bias[None,:,None]
        coefficients=torch.linspace(-.7,1.1,x.numel()).reshape_as(x).double()
        (out*coefficients+.13*out.square()).mean().backward();start=0 if rank==0 else 5;stop=start+arrays[rank].shape[-1]
        out=out.detach().float()
        close(packet['actual'],out[:,:,start:stop].detach(),rtol=2e-4,atol=2e-5)
        close(packet['reference'],out.detach(),rtol=2e-4,atol=2e-5)
        close(packet['input_gradient'],x.grad[:,:,start:stop].float(),rtol=2e-4,atol=2e-5)
        for name,p in (('weight',weight),('bias',bias)):close(packet['gradients'][name],p.grad.float(),rtol=2e-4,atol=2e-5)
        states=dict(weight=weight.detach().float(),bias=bias.detach().float(),running_mean=(.1*mean).detach().float(),
            running_var=(.9+.1*variance*14/13).detach().float(),num_batches_tracked=torch.tensor(1,dtype=torch.int64))
        for name,value in states.items():close(packet['state'][name],value,rtol=2e-4,atol=2e-5)

def validate_continuation(proof,root,*,ctx=None,cuda_bytes=None):
    ctx=ctx or context();S=ctx.restart;auth=proof['authority'];model=ctx.model.build_model(trim=False)
    origin=Q.load(root,proof['origin']);S.validate_payload(origin,model,auth,cuda_bytes=cuda_bytes,world=2)
    labels=['uninterrupted','repeat','disk','resumed','overflow','overflow_resumed','overflow_resumed_again']
    require([t['trial'] for t in proof['trials']]==labels,'Complete ordinary and genuine-overflow trajectory families')
    references={}
    for trial in proof['trials']:
        family='overflow' if trial['trial'].startswith('overflow') else 'ordinary';previous=origin;successes=0
        require(trial['exact_restore'] is True and 12<=len(trial['records'])<=64,'Full twelve-success tail and exact serialized restoration')
        for index,row in enumerate(trial['records']):
            saved=Q.load(root,row['state']);S.validate_payload(saved,model,auth,cuda_bytes=cuda_bytes,world=2)
            require(saved['state']['step']==row['attempt']==origin['state']['step']+index+1,'Contiguous continuation attempted clock')
            require(saved['state']['successful_updates']-previous['state']['successful_updates']==1-row['skipped'] and saved['state']['amp_skipped_steps']-previous['state']['amp_skipped_steps']==row['skipped'],'Raw continuation success/skip arithmetic')
            successes+=1-row['skipped'];require(row['successes']==successes,'Observed successful calls')
            require(all(p['scaler'].get('scale',1.)==row['scale'] and p['scaler'].get('_growth_tracker',0)==row['growth_tracker'] for p in saved['rank_states']),'Both private scalers match measured transcript')
            require(saved['shared']['optimizer']['step_counter']==row['lookahead'],'Actual Ranger/Lookahead counter')
            if row['skipped']:
                S.compare(saved['shared']['optimizer'],previous['shared']['optimizer'],exact=True)
                for name,_ in model.named_parameters():S.compare(saved['shared']['model'][name],previous['shared']['model'][name],exact=True)
            if family=='overflow' and index==0:require(row['skipped']==1,'Actual joint injected overflow')
            if family in references:
                other=references[family][index];target=Q.load(root,other['state'])
                require(all(row[k]==other[k] for k in ('attempt','skipped','scale','growth_tracker','lookahead','input_sha256','successes')),'Exact private replay/RNG/optimizer transcript')
                require(abs(row['loss']-other['loss'])<=min(2e-4,1e-4+1e-5*abs(other['loss'])),'Bounded continued CE')
                S.compare(saved,target)
            previous=saved
        require(successes==trial['successes']==12,'All twelve successful updates')
        references.setdefault(family,trial['records'])
    ctx.model.close(model)

def validate_precision_pool(rows,spec,local,*,ctx=None,geometry_binding=None):
    """Authenticate the FP32 projection, then reconstruct ALL three raw roles.

    active() already computes FP32/FP64 and AMP on one immutable pool. Relabelling
    a second copy amp=False must not feed three-role packets to a two-role native
    validator. Its exact projection is checked; the full native AMP validator
    independently reconstructs FP32/FP64, FP16 against both, all units and forwards.
    """
    ctx=ctx or context();amp=rows['active_amp'];fp32=rows['active_fp32']
    require(amp.get('amp') is True and fp32.get('amp') is False and fp32==dict(amp,amp=False),'Exact shared FP32/AMP precision-pool binding')
    probe_options=dict(fp16_probe_loss_scale=ctx.C.AMP_GRADIENT_POLICY['fp16_probe_loss_scale']) if ctx.C.METHOD=='mixed_orthogonal' else {}
    if getattr(ctx.C,'GEOMETRY_POLICY',None) is not None:
        require(isinstance(geometry_binding,dict),'Independent geometry source/job/rank binding required')
        probe_options.update(geometry_policy=ctx.C.GEOMETRY_POLICY,geometry_binding=geometry_binding,geometry_execution='cuda')
    ctx.source('evidence').validate_active(amp,spec,local,actual=False,**probe_options)

@contextmanager
def audit_context(label):
    try:yield
    except Exception as error:
        raise ValueError(label+': '+type(error).__name__+': '+str(error)) from error


def validate_independent(rows,spec,*,packet_root=None,job_id=None,gpu=None):
    """Same CPU reconstruction before long timing and again at final admission."""
    ctx=context();root=Path(packet_root);ranks(rows)
    for proof in rows:
        require(proof['gpu']==gpu and proof['job_id']==job_id and proof['world_size']==2 and proof['source_package']==ctx.C.SOURCE_PACKAGE,'Independent rank/device/job source binding')
        require(proof['root']==f"probes/local_rank{proof['rank']}",'Isolated rank proof roots')
        local=ctx.protocol.owned(root,proof['root']);checks=proof['checks']
        expected_checks={'math','active_fp32','active_amp','execution','failures'}
        if getattr(ctx.C,'GEOMETRY_POLICY',None) is not None:expected_checks.add('geometry_bank')
        require(set(checks)==expected_checks,'Complete native source proof inventory')
        label=ctx.C.METHOD+'/independent/rank'+str(proof['rank'])
        geometry_binding=None;geometry_options={}
        if getattr(ctx.C,'GEOMETRY_POLICY',None) is not None or getattr(ctx.C,'MASS_POLICY',None) is not None:
            from part_ev_native_geometry.policy import proof_binding
            require(proof.get('hardware')=='actual_two_A100_rank_local_source_proofs'
                and checks['active_amp'].get('execution')=='actual_A100_rank_local',
                'Actual rank-local A100 coordinate proof execution required')
            geometry_binding=proof_binding(spec,job_id,proof['rank'],gpu,ctx.C.SOURCE_PACKAGE)
        if getattr(ctx.C,'GEOMETRY_POLICY',None) is not None:
            geometry_options=dict(geometry_policy=ctx.C.GEOMETRY_POLICY,geometry_binding=geometry_binding,geometry_execution='cuda')
            from part_ev_native_geometry import bank
            with audit_context(label+'/geometry_bank'):
                bank.validate(checks['geometry_bank'],ctx.source('fixtures'),root=local,packets=ctx.source('packets'),
                    version=ctx.C.GEOMETRY_POLICY,binding=geometry_binding,execution='cuda')
        with audit_context(label+'/math'):M.validate_math(checks['math'],packet_root=local)
        with audit_context(label+'/precision_pool'):validate_precision_pool(checks,spec,local,ctx=ctx,geometry_binding=geometry_binding)
        with audit_context(label+'/execution'):M.validate_execution(checks['execution'],spec,local,actual=True)
        structural_options=dict(geometry_options)
        if getattr(ctx.C,'MASS_POLICY',None) is not None:
            structural_options.update(mass_policy=ctx.C.MASS_POLICY,mass_binding=geometry_binding,mass_execution='cuda')
        with audit_context(label+'/failures'):M.validate_failures(checks['failures'],local,**structural_options)


def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    require(set(checks)==CHECKS,'Every substantive local/distributed/software gate required')
    ctx=context();root=Path(packet_root)
    validate_independent(checks['independent'],spec,packet_root=root,job_id=job_id,gpu=gpu)
    validate_gradients(checks['gradients'],spec,root);validate_normalization(checks['normalization'],root)
    ranks(checks['failures'])
    for proof in checks['failures']:
        require(set(proof['rejected'])=={'empty','nonfinite'} and all(proof[k] is True for k in ('coordinated_overflow','rank_local_io','optimizer_exact','parameters_exact','coordinated_stop','success_after')),'Coordinated malformed-input/I/O/overflow/stop/recovery gates')
        require(len(proof['bn_attempts'])==ctx.C.BN_MODULES and set(proof['bn_attempts'])=={1},'Overflow consumes exactly one BN forward on each rank')
    ranks(checks['learning'])
    for proof in checks['learning']:
        require(proof['successful_updates']==16 and 16<=proof['attempts']<=64 and proof['initial_parameter_sha256']==spec['initial_parameter_sha256']['candidate'],'Fresh sixteen-success distributed learning')
        require(proof['final_loss_mean']<=.99*proof['initial_loss_mean'] and positive(proof['initial_loss_mean']),'Same-final-buffer CE improvement')
        skipped,_,_=M.history(proof['history'],proof['attempts'],0,proof['initial_scale'],growth_tracker=0)
        require(proof['attempts']-skipped==16,'Learning transcript successful-call budget')
        precision(proof['history'][0]['precision'],'torch.float16','candidate',spec,backward=True)
        saved=Q.load(root,proof['state']);repeat=Q.load(root,proof['fresh_repeat']['state'])
        ctx.restart.compare(saved,repeat)
        names={p['name'] for p in spec['model_inventories']['candidate']}
        require(set(proof['active_parameters'])==names and set(proof['changed_parameters'])<=names,'Fresh active route and descriptive changed-parameter inventory')
        for part in saved['rank_states']:health_inventory(part['last_health'],spec)
    ranks(checks['restart'])
    for proof in checks['restart']:validate_continuation(proof,root,cuda_bytes=gpu['cuda_rng_state_bytes'])
    ranks(checks['stream_replay'])
    for proof in checks['stream_replay']:
        require(proof['world_size']==2 and proof['real_root_stream'] is True and set(proof['splits'])=={'train','val'},'Both real sharded/private ROOT streams')
        for split,row in proof['splits'].items():
            require(row['replayed']==2 and row['private_generator_exact'] is True and row['batch']==(256 if split=='train' else 512) and row['workers']==(1 if split=='train' else 2) and row['next_input_sha256']==row['reference_input_sha256'],'Real private next-batch recovery')
    ranks(checks['actual_model_continuation'])
    for proof in checks['actual_model_continuation']:
        require(proof['updates']==3 and proof['validation_batches']==1 and proof['validation_boundary'] is True and proof['exact_restore'] is True and proof['first_input_sha256']==proof['reference_input_sha256'] and proof['validation_input_sha256']==proof['reference_validation_input_sha256'],'Real ROOT train/validation model continuation')
        actual=Q.load(root,proof['actual_state']);reference=Q.load(root,proof['reference_state'])
        ctx.restart.compare(actual,reference)
        for part in actual['rank_states']:health_inventory(part['last_health'],spec)
    ranks(checks['profile'])
    for proof in checks['profile']:require(proof['world_size']==2 and proof['backward'] is True and set(proof['stages'])==set(PROFILE_SCOPES) and all(p['calls']>0 for p in proof['stages'].values()),'Actual complete DDP operation profile')
    proof=checks['metrics'];require(proof['events']==5000000 and proof['isolated_cpu_process'] is True and positive(proof['seconds']) and process_peak(proof['host'])<=8*2**30,'Full-size isolated metric reducer')
    proof=checks['software'];require(proof['passed'] is True and set(proof['transaction_points'])=={'before_payload','after_payload','before_pointer','after_pointer','after_reclaim'} and len(proof['completion_rejections'])==6 and set(proof['evaluation_rejections'])=={'incomplete_population','wrong_checkpoint','changed_chunk'} and proof['initial_phases']==['prepare','benchmark','summary','dispatch'] and proof['unknown_no_retry'] is True,'Substantive completion/evaluation/transaction/fake-scheduler rejection gates')

def host(records):
    peak=sum(M.process_peak(r) for r in records)
    for r in records:
        require(not any(r.get('memory.events',{}).get(k,0) for k in ('oom','oom_kill')),'Host OOM')
        if type(r.get('memory.max')) is int and type(r.get('memory.peak')) is int:peak=max(peak,r['memory.peak'])
    require(peak<.90*128*2**30,'Complete joint host high-water bound')

def validate_loader_evidence(row):
    """Summary and dispatch require new real lifecycle proofs, never the diagnostic."""
    for rank,p in enumerate(row['checks']['stream_replay']):
        for split in ('train','val'):
            rows=p['splits'][split]['loader_shutdown']
            require(isinstance(rows,list) and len(rows)==2,'Both fresh replay loader shutdowns')
            for proof in rows:
                if split=='val' and rank==1:require(proof is None,'Peer must not own a validation loader')
                else:validate_shutdown(proof,1 if split=='train' else 2)
    for rank,p in enumerate(row['checks']['actual_model_continuation']):
        rows=p['loader_shutdown']
        require(isinstance(rows,list) and len(rows)==2,'Uninterrupted and resumed loader shutdowns')
        for proof in rows:validate_group(proof,rank)
    margin=max(900,row['models']['candidate']['io']['restart_seconds'])
    for m in row['models'].values():
        rows=m['loader_shutdown']
        require(isinstance(rows,list) and len(rows)==2,'Both timing-arm loader shutdown ranks')
        for rank,proof in enumerate(rows):
            validate_group(proof,rank)
            require(sum(r['seconds'] for r in proof.values())<=margin,'Measured cleanup exceeds existing shutdown allowance')
    rows=row['models']['candidate']['replay_timing']['loader_shutdown']
    require(isinstance(rows,list) and len(rows)==2,'Both replay-timing loader shutdown ranks')
    for rank,proof in enumerate(rows):validate_group(proof,rank)

def validate(row,spec,launch,*,packet_root=None):
    from part_ev_fullscale.protocol import digest
    require(row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Raw proof checksum')
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'Incomplete actual SPORC benchmark')
    for key,expected in [('campaign_sha256',spec['content_hash']),('launch_sha256',launch['content_hash']),
        ('source_sha256',spec['source_sha256']),('science_sha256',spec['science_sha256']),
        ('data_contents_sha256',spec['data_contents_sha256']),('environment_sha256',digest(spec['environment']))]:require(row.get(key)==expected,'Evidence identity '+key)
    require(row['parameters']==COUNTS and positive(row['seconds']) and row['seconds']<=POLICY['max_seconds'],'Benchmark completeness/cap')
    runtime=row['runtime'];gpu=runtime['gpu']
    require(runtime['platform']=='sporc' and runtime['resources']==PLATFORM and runtime['world_size']==2
        and runtime['global_batch']==512 and runtime['local_batch']==256 and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False
        and 'A100' in gpu['name'] and gpu['capability']==[8,0] and positive(gpu['total_memory']) and gpu['cuda_rng_state_bytes']>0,'Actual two-A100 execution')
    validate_checks(row['checks'],spec,packet_root=packet_root,job_id=row['job_id'],gpu=gpu)
    require(set(row['models'])=={'control','candidate'},'Both disposable timing arms')
    validate_loader_evidence(row)
    ranks(row['memory']);require(all(r['host'].get('samples',0)>0 for r in row['memory']),'Continuous host sampling required')
    host([r['host'] for r in row['memory']])
    require(len(row['verification_memory'])==2,'Both verification memory peaks')
    for r in row['verification_memory']:require(0<r['allocated']<=r['reserved']<.90*gpu['total_memory'],'Verification transient GPU peak')
    for arm,m in row['models'].items():
        require(m['arm']==arm and m['parameters']==COUNTS[arm] and m['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm]
            and positive(m['cold_start_seconds']) and m['cold_start_seconds']>=row['process_entry_seconds'],'Actual fresh initialization/startup timing')
        memory_trace(m,context().C.METHOD,arm,gpu['total_memory'])
        for name,warm,count,windows in [('training',20,4200,POLICY['windows']),('stress',10,40,[40])]:
            ranks(m[name])
            for timing in m[name]:
                require(timing['local_batch']==256,'Local batch 256')
                timed(timing,warmup=warm,steps=count,windows=windows,arm=arm,spec=spec,capacity=name=='stress',full_population=name=='stress')
                require(all(r['exposure_counts']=={'jets':512} for r in timing['warmup_history']+timing['attempts']),'Global batch-512 attempted exposure')
                for w in timing['windows']:
                    require(0<w['allocated_after']<=w['reserved_after']<.90*gpu['total_memory'],'Measured post-backward memory capacity')
                if name=='training':require(timing['windows'][-1]['allocated_after']-timing['windows'][0]['allocated_after']<=64*2**20,'Post-backward allocation growth')
                if arm=='candidate':
                    require([r['attempt'] for r in timing['health_samples']]==[1]+[i for i in range(1000,warm+count+1,1000)],'Periodic typed training health coverage')
                    for r in timing['health_samples']:health_inventory(Q.load(packet_root,r['packet']),spec)
            for key in ('warmup_history','attempts'):
                for a,b in zip(m[name][0][key],m[name][1][key]):
                    require(all(a[k]==b[k] for k in ('skipped','scale','growth_tracker','lookahead','exposure_counts')),'Shared rank optimizer/scaler/attempt clocks')
            for i in range(len(windows)):host([r['windows'][i]['host'] for r in m[name]])
        v=m['validation'];require(v['events']==128000 and 0<=v['metric_seconds']<v['seconds'],'128k global validation timing')
        precision(v['precision'],'torch.float32',arm,spec)
        for key,batch,warm,steps in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]:
            p=m['inference'][key];require((p['batch'],p['particles'],p['warmup'],p['steps'])==(batch,128,warm,steps) and positive(p['seconds']),'Complete FP32 inference timing')
            precision(p['precision'],'torch.float32',arm,spec,forwards=steps)
        ranks(m['memory']);host([r['host'] for r in m['memory']])
        for p in m['memory']:require(0<p['allocated']<=p['reserved']<.90*gpu['total_memory'],'Full-arm transient device peak')
        require(len(m['freed_live_bytes'])==2 and all(len(p)==4 and max(p)-min(p)<=64*2**20 for p in m['freed_live_bytes']),'Settled allocation lifetime')
    for rank in range(2):
        require(row['models']['candidate']['training'][rank]['first_batch_sha256']==row['models']['control']['training'][rank]['first_batch_sha256'],
            'Timing arms must begin with identical rank input streams')
    m=row['models']['candidate'];require(isinstance(m['pathological'],list) and len(m['pathological'])==2,'Both rank adversarial records')
    for rank,cases in enumerate(m['pathological']):
        # Gathered mapping is rank-ordered by the surrounding list.
        require(set(cases)=={'near_collinear','mixed_multiplicity'},'Maximum-shape adversarial capacity')
        for p in cases.values():
            require(p['rank']==rank and p['local_batch']==256,'Actual rank adversarial batch')
            timed(p,warmup=10,steps=40,windows=[40],arm='candidate',spec=spec,capacity=True)
            require(all(r['exposure_counts']=={'jets':512} for r in p['warmup_history']+p['attempts']),'Global adversarial batch')
    io=m['io'];require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True,
        'Actual populated complete I/O')
    saved=Q.load(packet_root,io['state_packet']);model=context().model.build_model('candidate')
    context().restart.validate_payload(saved,model,{'probe':'actual_ddp_io'},cuda_bytes=gpu['cuda_rng_state_bytes'],world=2)
    require(saved['state']['step']==4220 and saved['state']['validated_checks']==0,'Populated full benchmark I/O clock')
    for part in saved['rank_states']:
        require(part['streams']['train']['consumed']==4220 and part['streams']['val']['consumed']==0,'Complete consumed/next private I/O cursors')
    from .retention import CheckpointStore
    store=CheckpointStore(Path(packet_root)/'probes/io','actual_ddp_io');actual=store.load()
    context().restart.compare(actual,saved,exact=True)
    require(store.index()['latest']['sha256']==io['restart_sha256'],'Retained roundtrip payload identity')
    from part_ev_fullscale.checkpoint import trusted_load
    weights=Path(packet_root)/'probes/io/weights.pt'
    require(context().protocol.sha(weights)==io['weights_sha256'],'Retained whole-model weight bytes')
    context().restart.compare(trusted_load(weights)['model'],saved['shared']['model'],exact=True)
    context().model.close(model)
    for key,samples in [('restart_seconds','restart_write_samples'),('load_seconds','restart_load_samples'),
            ('weights_seconds','weight_write_samples'),('weights_load_seconds','weight_load_samples'),
            ('restart_bytes','restart_byte_samples'),('weights_bytes','weight_byte_samples')]:
        require(len(io[samples])==3 and all(positive(v) for v in io[samples]) and io[key]==max(io[samples]),'Actual worst-of-three I/O '+key)
    require(all(positive(io[k]) for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds','restart_bytes','weights_bytes'))
        and io['restart_bytes']<=24*COUNTS['candidate']+32*2**20 and io['weights_bytes']<=8*COUNTS['candidate']+2*2**20,'Populated bounded checkpoint storage')
    finite_file=m['finite_file'];require(finite_file['passed'] is True and finite_file['events']==100000
        and finite_file['file']['num_entries']==100000 and finite_file['sidecar_authenticated'] is True
        and all(positive(finite_file[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),'Actual complete finite-file evaluation I/O')
    for split in ('train','val'):
        replay=m['replay_timing'];windows=replay[split+'_windows']
        require([p['batches'] for p in windows]==[64,128,64] and all(positive(p['seconds']) for p in windows)
            and replay[split+'_seconds_per_batch']==max(p['seconds']/p['batches'] for p in windows),'Actual replay work and conservative rate')
    require(0<row['storage']['probe_bytes']<=POLICY['benchmark_bytes'] and 0<row['storage']['source_bytes']<=POLICY['source_bytes'],'Owned storage ceiling')
    require(context().protocol.used_bytes(Path(packet_root)/'probes')==row['storage']['probe_bytes']
        and context().protocol.used_bytes(Path(packet_root)/'source')==row['storage']['source_bytes'],'Actual retained proof/source byte inventory')
    context().protocol.proof_storage(packet_root)
    require(positive(row['admission_audit_seconds']) and positive(row['process_entry_seconds'])
        and set(row['admission_audit_operations'])=={'prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads'},
        'Measured complete startup/source/accounting audit')
    return m

def summarize(row,spec,launch,*,packet_root=None):
    result=dict(schema=SCHEMA,complete=row.get('complete',False),passed=False,authorizes_training=False,failures=[],recommendation=None)
    try:
        m=validate(row,spec,launch,packet_root=packet_root)
        def slowest(rows):
            row=dict(rows[0]);row['windows']=[dict(steps=a['steps'],seconds=max(b['windows'][i]['seconds'] for b in rows)) for i,a in enumerate(rows[0]['windows'])]
            row['seconds']=sum(w['seconds'] for w in row['windows']);return row
        timing=dict(training=slowest(m['training']),stress=slowest(m['stress']))
        result['recommendation']=recommend(timing,m['validation'],m['io'],m['cold_start_seconds'],m['replay_timing'],
            row['checks']['metrics']['seconds'],m['finite_file'],launch,audit_seconds=row['admission_audit_seconds'])
        result['passed']=True
    except (ValueError,KeyError,TypeError,OSError,IndexError,AttributeError,OverflowError,ZeroDivisionError) as error:
        result['failures'].append(type(error).__name__+': '+str(error))
    return result


