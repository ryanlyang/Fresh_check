"""Tigris-only orthogonal AMP operators and actual dual-signal backward bridge.

The legacy combined cross-head AMP gradients remain visible diagnostics; they
are never relabelled as passed. No SPORC runtime or admission evidence is reused.
"""
import copy
import math
from pathlib import Path
from types import SimpleNamespace
from .active_probe import error
from part_ev_fullscale.protocol import write_json
from part_ev_state_compare.identity import validate_post_forward_state

KIND="tigris_orthogonal_amp_components_v2"
HEAD_NAMES={"mod.fc.prototypes","mod.fc.class_bias","mod.fc.raw_scale"}


def create(ctx):
    if ctx.config.method!="modes":raise ValueError("Tigris modes-only component verification")
    POLICY=ctx.config.SCIENCE["active_probe"]
    PARITY,IDENTITY_POLICY=ctx.config.PARITY,ctx.config.IDENTITY_POLICY

    def limits(precision,kind):
        if precision=='math':return dict(rtol=PARITY['math_rtol'],atol=PARITY['math_atol'])
        prefix='amp_' if precision=='amp' else ''
        return dict(rtol=PARITY[prefix+kind+'_rtol'],atol=PARITY[prefix+kind+'_atol'])


    def require(ok,path):
        if not ok:raise ValueError('Tigris AMP component admission: '+path)


    def tensor(row,shape,dtype,precision,kind,*,bounded=True,path='tensor'):
        require(isinstance(row,dict),path+'.record')
        b=limits(precision,kind)
        require(row.get('shape')==shape and row.get('dtype')==dtype
            and all(row.get(k)==v for k,v in b.items()),path+'.shape_dtype_bounds')
        for key in ('max_abs_error','max_tolerance_ratio'):
            require(type(row.get(key)) in (int,float) and math.isfinite(row[key]) and row[key]>=0,path+'.finite_error')
        n=math.prod(shape);m=row.get('mismatched_elements');ratio=row['max_tolerance_ratio']
        require(type(row.get('elements')) is int and row['elements']==n and type(m) is int and 0<=m<=n
            and (m>0)==(ratio>1),path+'.mismatch_coverage')
        index=row.get('worst_index')
        require(isinstance(index,list) and len(index)==len(shape)
            and all(type(i) is int and 0<=i<s for i,s in zip(index,shape)),path+'.index')
        a,c=row.get('actual_at_worst'),row.get('expected_at_worst')
        require(all(type(v) in (int,float) and math.isfinite(v) for v in (a,c)),path+'.witness')
        witness=abs(a-c)/(b['atol']+b['rtol']*abs(c))
        require(math.isclose(witness,ratio,rel_tol=1e-8,abs_tol=1e-10)
            and abs(a-c)<=row['max_abs_error']+1e-12
            and (row['max_abs_error']==0)==(ratio==0),path+'.consistent_error')
        if bounded:require(ratio<=1 and m==0,path+'.unchanged_bound')


    def validate(row,spec,*,rank,world=1):
        p=POLICY['modes_amp'];params=spec['model_inventories']['candidate'];native={n:v for n,v in params.items() if not n.startswith('mod.fc.')}
        require(set(params)-set(native)==HEAD_NAMES,'prepared_head_inventory')
        require(type(rank) is int and world==1 and 0<=rank<world,'rank_contract')
        require(row.get('passed') is True and row.get('kind')==KIND and row.get('policy')==POLICY==spec.get('active_probe_policy')
            and row.get('arm')=='candidate' and row.get('amp') is True and type(row.get('rank')) is int and row['rank']==rank
            and world==1 and row.get('world_size')==world and row.get('initial_exact') is True,'identity_policy_rank')
        require(row.get('normalization')==dict(native_batchnorm=True,syncbatchnorm_modules=0,ddp=False),
            'one_gh200_native_batchnorm_execution')
        layout=row['inventory'];shared=spec['identity_inventory'];local=POLICY['global_events']//world
        require({n:m['shape'] for n,m in layout['tensors'].items() if m['role']=='parameter'}=={n:m['shape'] for n,m in params.items()},'prepared_parameters')
        require(all(layout['tensors'].get(n)==m for n,m in shared['tensors'].items())
            and layout['batchnorm_running_stats']==shared['batchnorm_running_stats'] and layout['batchnorm_running_stats'],'prepared_bn')
        for n,m in params.items():require(layout['tensors'][n]['dtype']=='torch.float32','master_dtype.'+n)
        require([f.get('particles') for f in row.get('fixtures',[])]==p['particles'],'fixture_coverage')
        def proof(value,names,path):
            require([v.get('name') for v in value]==names,path+'.fixed_order')
            for v in value:
                require(all(v.get(k) is True for k in ('full_restore_exact','rng_restore_exact','gradients_cleared',
                    'parameters_unchanged','optimizer_unchanged','scaler_unchanged','inputs_unchanged')),path+'.restores')
        def comparison(c,features,gradients,precision,path,*,gradient_bound=True,state=True):
            require(set(c.get('features',{}))==set(features) and set(c.get('gradients',{}))==set(gradients),path+'.complete_tensors')
            for group,items,kind in (('features',features,'forward'),('gradients',gradients,'gradient')):
                for name,(shape,dtype) in items.items():
                    tensor(c[group][name],shape,dtype,precision,kind,
                        bounded=gradient_bound if group=='gradients' else True,path=path+'.'+group+'.'+name)
            if state:
                require(c.get('rng_exact') is True,path+'.rng')
                validate_post_forward_state(c['post_forward_state'],layout,IDENTITY_POLICY)
        def sha(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
        legacy_ok=True;legacy_max=0.
        for f in row['fixtures']:
            path='fixture_'+str(f['particles']);dtype=f.get('input_dtype')
            require(f.get('local_events')==local and dtype in ('torch.float16','torch.float32'),path+'.shape_dtype')
            proof(f['trials'],p['warmups']+p['trials'],path+'.ce_trials')
            forward={'z':([local,128],dtype),'logits':([local,10],'torch.float32'),'loss':([],'torch.float32')}
            gradients={n:(m['shape'],'torch.float32') for n,m in params.items()};body={n:gradients[n] for n in native}
            records=f['sources'];require(set(records)==set(p['trials']),path+'.source_coverage')
            zhash=records['A_a']['z_sha256'];require(sha(zhash),path+'.z_hash')
            for name,s in records.items():
                require(s.get('z_sha256')==zhash and sha(s.get('dz_sha256')) and s.get('all_gradients_nonzero') is True
                    and s.get('prototype_rows_active') is True,path+'.exact_inputs_and_active_gradients.'+name)
            require(set(f['repeats'])==set(p['variants']),path+'.repeat_coverage')
            for name,c in f['repeats'].items():comparison(c,forward,gradients,'amp',path+'.repeat.'+name)
            require(set(f['checkpoint'])==set(p['checkpoint_pairs']),path+'.checkpoint_coverage')
            for name,rows in f['checkpoint'].items():
                require(len(rows)==2,path+'.checkpoint_repeats')
                for i,c in enumerate(rows):comparison(c,forward,gradients,'amp',path+'.checkpoint.'+name+str(i))
            require(set(f['legacy_combined'])==set(p['legacy_pairs']),path+'.legacy_coverage')
            for name,rows in f['legacy_combined'].items():
                require(len(rows)==2,path+'.legacy_repeats')
                for i,c in enumerate(rows):
                    require(c.get('gradient_role')==p['legacy_gradient_role'],path+'.legacy_role')
                    comparison(c,forward,gradients,'amp',path+'.legacy.'+name+str(i),gradient_bound=False)
                    measured=all(e['max_tolerance_ratio']<=1 for e in c['gradients'].values())
                    require(c.get('within_old_gradient_bounds') is measured,path+'.honest_legacy_result')
                    legacy_ok=legacy_ok and measured;legacy_max=max(legacy_max,max(e['max_tolerance_ratio'] for e in c['gradients'].values()))
            require(set(f['heads'])==set(p['head_precisions']),path+'.head_precisions')
            for mode,h in f['heads'].items():
                precision=p['head_precisions'][mode];input_dtype=dtype if mode=='incoming' else 'torch.float32' if mode=='fp32' else 'torch.float64'
                master='torch.float64' if mode=='fp64' else 'torch.float32'
                hf={'input':([local,128],input_dtype),'logits':([local,10],master),'loss':([],master)}
                hg={'z':([local,128],input_dtype),**{n:(params[n]['shape'],master) for n in HEAD_NAMES}}
                proof(h['trials'],p['head_warmups']+p['head_trials'],path+'.head.'+mode)
                require(set(h['comparisons'])=={'a','b'} and set(h['repeats'])=={'production','oracle'},path+'.head_repeats')
                for name,c in {**h['comparisons'],**h['repeats']}.items():comparison(c,hf,hg,precision,path+'.head.'+mode+'.'+name,state=False)
            hf={'input':([local,128],dtype),'logits':([local,10],'torch.float32'),'loss':([],'torch.float32')}
            hg={'z':([local,128],dtype),**{n:gradients[n] for n in HEAD_NAMES}}
            require(set(f['head_source_links'])==set(p['head_trials']),path+'.head_source_links')
            for name,c in f['head_source_links'].items():comparison(c,hf,hg,'amp',path+'.link.'+name,state=False)
            b=f['bridge'];proof(b['trials'],p['bridge_warmups']+p['bridge_trials'],path+'.bridge_trials')
            require(set(b['source_matches'])==set(p['bridge_trials']) and set(b['signals'])==set(p['bridge_trials']),path+'.bridge_coverage')
            bf={'z':forward['z']}
            for name,c in b['source_matches'].items():
                source,repeat,target=name.split('_');s=b['signals'][name]
                require(s==dict(source=source+'_'+repeat,target=target,sha256=records[source+'_'+repeat]['dz_sha256'],
                    shape=[local,128],dtype=dtype,exact_injected=True,exact_retained=True),path+'.bridge_signal.'+name)
                comparison(c,bf,body,'amp',path+'.bridge_match.'+name)
            require(set(b['residuals'])=={'a_A','a_B','b_A','b_B'} and set(b['checkpoint_pairs'])=={'A_a','A_b','D_a','D_b'},path+'.bridge_residual_coverage')
            for name,c in b['checkpoint_pairs'].items():comparison(c,bf,body,'amp',path+'.bridge_checkpoint.'+name)
            for name,c in b['residuals'].items():comparison(c,{},body,'amp',path+'.residual.'+name,state=False)
        require(row.get('legacy_gradients_within_old_bounds') is legacy_ok
            and row.get('legacy_gradient_max_tolerance_ratio')==legacy_max,'honest_legacy_summary')
        return dict(legacy_gradients_within_old_bounds=legacy_ok,legacy_gradient_max_tolerance_ratio=legacy_max)


    def run(device,rank,world,*,directory=None):
        import torch
        from torch.nn import functional as F
        from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
        from part_ev_screen.precision import model_precision
        from part_ev_state_compare.model import state_branches
        from part_ev_state_compare.identity import state_inventory,post_forward_state
        from importlib import import_module
        R,S,V,M=ctx.runtime,ctx.restart,ctx.local_verification,ctx.model
        oracles=import_module(ctx.config.source_package+'.oracles')
        p=POLICY['modes_amp'];evidence=dict(passed=False,kind=KIND,policy=copy.deepcopy(POLICY),arm='candidate',amp=True,
            rank=rank,world_size=world,fixtures=[],normalization=dict(native_batchnorm=True,syncbatchnorm_modules=0,ddp=False))
        stage='initialization';models={};initial={};rngs={}
        if world!=1 or rank!=0:raise ValueError('AMP component rank contract')
        def metrics(actual,expected,precision,kind):return error(actual,expected,**limits(precision,kind))
        def groups(actual,expected,precision,*,keys=None):
            return {n:metrics(actual[n],expected[n],precision,'gradient') for n in (keys if keys is not None else expected)}
        def compare(actual,expected,*,features=('z','logits','loss'),keys=None):
            result=dict(features={n:metrics(actual['features'][n],expected['features'][n],'amp','forward') for n in features},
                gradients=groups(actual['gradients'],expected['gradients'],'amp',keys=keys),rng_exact=False)
            S.compare(actual['rng'],expected['rng'],exact=True);result['rng_exact']=True
            result['post_forward_state']=post_forward_state(actual['state'],expected['state'],layout,IDENTITY_POLICY)
            return result
        try:
            for particles in p['particles']:
                stage='fixture_'+str(particles)
                # Construct through the Tigris native-BatchNorm runtime only.
                def initialize():
                    nonlocal models,initial,rngs
                    base,native_model,opt,scaler=R.fresh('candidate',device,1,trim=False)
                    if native_model is not base or any(isinstance(m,torch.nn.SyncBatchNorm) for m in base.modules()):
                        raise ValueError('Tigris component probe requires native BatchNorm without DDP')
                    R.seed_everything(84);V.activate(base)
                    models={n:base if n=='A' else copy.deepcopy(base) for n in p['variants']};initial={};rngs={}
                    for owner,model in models.items():
                        kind,checkpointed=p['variants'][owner]
                        if kind=='oracle':model.mod.fc.__class__=V.OracleHead
                        model.train()
                        if not checkpointed:
                            for branch in state_branches(model):branch.eval()
                        if any(not m.training for m in model.modules() if isinstance(m,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.Dropout))):
                            raise ValueError('AMP component changed BN/dropout training mode')
                        S.compare(model.state_dict(),base.state_dict(),exact=True)
                        initial[owner]=S.cpu_copy(model.state_dict());R.seed_everything(75+rank);rngs[owner]=S.cpu_copy(capture_rank_state(model))
                    xs,y=R.tensors(R.split_batch(R.fixed_batch(4,particles),rank,world),device)
                    return base,opt,scaler,xs,y
                base,opt,scaler,xs,y=R.all_call(initialize,world)
                layout=state_inventory(base);evidence['inventory']=layout;evidence['initial_exact']=True
                params=M.inventory(base);native=[n for n in params if not n.startswith('mod.fc.')]
                opt_state=S.cpu_copy(opt.state_dict());scale=S.cpu_copy(scaler.state_dict());inputs=S.cpu_copy((xs,y))
                f=dict(particles=particles,local_events=len(y),trials=[],sources={},repeats={},checkpoint={},legacy_combined={},
                    heads={},head_source_links={},bridge=dict(trials=[],signals={},source_matches={},checkpoint_pairs={},residuals={}))
                evidence['fixtures'].append(f)
                def trial(owner,name,*,signal=None,ledger=None):
                    nonlocal stage
                    stage=f'fixture_{particles}.{name}';model=models[owner]
                    def restore():
                        model.load_state_dict(initial[owner],strict=True);model.zero_grad(set_to_none=True)
                        restore_rank_state(model,S.cpu_copy(rngs[owner]));S.compare(model.state_dict(),initial[owner],exact=True)
                        S.compare(capture_rank_state(model),rngs[owner],exact=True)
                        if any(t.grad is not None for t in model.parameters()):raise ValueError('AMP component uncleared gradients')
                    R.all_call(restore,world);observed={}
                    def observe(m,args):observed['z']=args[0];args[0].retain_grad()
                    hook=model.mod.fc.register_forward_pre_hook(observe)
                    try:
                        with model_precision(model,device,training=True):pred=model(*xs);loss=F.cross_entropy(pred.float(),y)
                        if signal is None:loss.backward()
                        else:
                            incoming=signal.to(device)
                            def verify_signal():
                                if incoming.shape!=observed['z'].shape or incoming.dtype!=observed['z'].dtype:raise ValueError('AMP bridge signal identity changed')
                                S.compare(incoming,signal,exact=True)
                            R.all_call(verify_signal,world);torch.autograd.backward(observed['z'],incoming)
                    finally:hook.remove()
                    def inspect():
                        gradients={}
                        for n,t in model.named_parameters():
                            S.compare(t,initial[owner][n],exact=True,path=n)
                            if signal is not None and n not in native:continue
                            if t.grad is None or not torch.isfinite(t.grad).all() or not t.grad.count_nonzero():raise ValueError('Missing/nonfinite/zero AMP component gradient: '+n)
                            if n=='mod.fc.prototypes' and not (t.grad.norm(dim=-1)>0).all():raise ValueError('Inactive prototype gradient row')
                            gradients[n]=S.cpu_copy(t.grad)
                        S.compare(opt.state_dict(),opt_state,exact=True);S.compare(scaler.state_dict(),scale,exact=True);S.compare((xs,y),inputs,exact=True)
                        if model._state_pair_cache.stem is not None or model.mod.pair_embed._trimmed_mask is not None:raise ValueError('AMP component cache leaked')
                        z=observed['z'];dz=z.grad
                        if dz is None or not torch.isfinite(dz).all():raise ValueError('Missing/nonfinite classifier-input gradient')
                        if signal is not None:S.compare(dz,signal,exact=True)
                        (f['trials'] if ledger is None else ledger).append(dict(name=name,full_restore_exact=True,rng_restore_exact=True,
                            gradients_cleared=True,parameters_unchanged=True,optimizer_unchanged=True,scaler_unchanged=True,inputs_unchanged=True))
                        return dict(features=S.cpu_copy(dict(z=z,logits=pred,loss=loss)),dz=S.cpu_copy(dz),gradients=gradients,
                            state=S.cpu_copy(model.state_dict()),rng=S.cpu_copy(capture_rank_state(model)))
                    return R.all_call(inspect,world)
                for name in p['warmups']:trial(name[0],name)
                rows={name:trial(name[0],name) for name in p['trials']}
                def ce_evidence():
                    for name,r in rows.items():
                        S.compare(r['features']['z'],rows['A_a']['features']['z'],exact=True)
                        f['sources'][name]=dict(z_sha256=R.state_digest(r['features']['z']),dz_sha256=R.state_digest(r['dz']),
                            all_gradients_nonzero=True,prototype_rows_active=True)
                    f['input_dtype']=str(rows['A_a']['features']['z'].dtype)
                    for owner in p['variants']:f['repeats'][owner]=compare(rows[owner+'_b'],rows[owner+'_a'])
                    for name,(left,right) in p['checkpoint_pairs'].items():f['checkpoint'][name]=[compare(rows[right+'_'+i],rows[left+'_'+i]) for i in ('a','b')]
                    for name,(left,right) in p['legacy_pairs'].items():
                        f['legacy_combined'][name]=[]
                        for i in ('a','b'):
                            c=compare(rows[right+'_'+i],rows[left+'_'+i]);c['gradient_role']=p['legacy_gradient_role']
                            c['within_old_gradient_bounds']=all(e['max_tolerance_ratio']<=1 for e in c['gradients'].values());f['legacy_combined'][name].append(c)
                R.all_call(ce_evidence,world)
                def head_compare(actual,expected,precision):
                    return dict(features={n:metrics(actual['features'][n],expected['features'][n],precision,'forward') for n in expected['features']},
                        gradients=groups(actual['gradients'],expected['gradients'],precision))
                for mode,precision in p['head_precisions'].items():
                    dtype=rows['A_a']['features']['z'].dtype if mode=='incoming' else torch.float32 if mode=='fp32' else torch.float64
                    h=dict(trials=[],comparisons={},repeats={});f['heads'][mode]=h
                    def head_trial(name):
                        nonlocal stage
                        stage=f'fixture_{particles}.head.{mode}.{name}';kind=name.split('_')[0]
                        def action():
                            before=S.cpu_copy(capture_rank_state(base));head=copy.deepcopy(models['A'].mod.fc).to(device=device,dtype=torch.float64 if mode=='fp64' else torch.float32)
                            head.zero_grad(set_to_none=True);z=rows['A_a']['features']['z'].to(device=device,dtype=dtype).detach().requires_grad_(True)
                            saved=S.cpu_copy(head.state_dict());z0=S.cpu_copy(z)
                            if kind=='oracle' and mode!='fp64':head.__class__=V.OracleHead
                            if kind=='oracle' and mode=='fp64':
                                with torch.autocast(device.type,enabled=False):pred=oracles.logits(z,head.prototypes,head.class_bias,head.raw_scale)
                            else:pred=head(z)
                            loss=F.cross_entropy(pred,y);loss.backward()
                            S.compare(head.state_dict(),saved,exact=True);S.compare(z,z0,exact=True);S.compare(capture_rank_state(base),before,exact=True)
                            S.compare(opt.state_dict(),opt_state,exact=True);S.compare(scaler.state_dict(),scale,exact=True);S.compare((xs,y),inputs,exact=True)
                            g={'z':S.cpu_copy(z.grad),**{'mod.fc.'+n:S.cpu_copy(t.grad) for n,t in head.named_parameters()}}
                            if any(t is None or not torch.isfinite(t).all() or not t.count_nonzero() for t in g.values()):raise ValueError('Missing/nonfinite/zero independent head gradient')
                            if not (g['mod.fc.prototypes'].norm(dim=-1)>0).all():raise ValueError('Inactive detached prototype gradient')
                            h['trials'].append(dict(name=name,full_restore_exact=True,rng_restore_exact=True,gradients_cleared=True,
                                parameters_unchanged=True,optimizer_unchanged=True,scaler_unchanged=True,inputs_unchanged=True))
                            return dict(features=S.cpu_copy(dict(input=z,logits=pred,loss=loss)),gradients=g)
                        return R.all_call(action,world)
                    for name in p['head_warmups']:head_trial(name)
                    heads={name:head_trial(name) for name in p['head_trials']}
                    def head_evidence():
                        for i in ('a','b'):h['comparisons'][i]=head_compare(heads['oracle_'+i],heads['production_'+i],precision)
                        for kind in ('production','oracle'):h['repeats'][kind]=head_compare(heads[kind+'_b'],heads[kind+'_a'],precision)
                        if mode=='incoming':
                            for name,r in heads.items():
                                kind,i=name.split('_');source=rows[('A' if kind=='production' else 'D')+'_'+i]
                                expected=dict(features=dict(input=source['features']['z'],logits=source['features']['logits'],loss=source['features']['loss']),
                                    gradients=dict(z=source['dz'],**{n:source['gradients'][n] for n in HEAD_NAMES}))
                                f['head_source_links'][name]=head_compare(r,expected,'amp')
                    R.all_call(head_evidence,world)
                b=f['bridge'];bridge_rows={}
                for name in p['bridge_warmups']:
                    source,target,_=name.split('_');trial(target,name,signal=rows[source+'_a']['dz'],ledger=b['trials'])
                for name in p['bridge_trials']:
                    source,i,target=name.split('_');origin=source+'_'+i;signal=rows[origin]['dz']
                    r=trial(target,name,signal=signal,ledger=b['trials']);bridge_rows[name]=r
                    def signal_evidence():
                        b['signals'][name]=dict(source=origin,target=target,sha256=R.state_digest(signal),shape=list(signal.shape),
                            dtype=str(signal.dtype),exact_injected=True,exact_retained=True)
                        b['source_matches'][name]=compare(r,rows[origin],features=('z',),keys=native)
                    R.all_call(signal_evidence,world)
                def bridge_evidence():
                    for source in p['bridge_sources']:
                        for i in ('a','b'):b['checkpoint_pairs'][source+'_'+i]=compare(bridge_rows[source+'_'+i+'_B'],bridge_rows[source+'_'+i+'_A'],features=('z',),keys=native)
                    for i in ('a','b'):
                        expected={n:rows['D_'+i]['gradients'][n]-rows['A_'+i]['gradients'][n] for n in native}
                        for target in p['bridge_backbones']:
                            actual={n:bridge_rows['D_'+i+'_'+target]['gradients'][n]-bridge_rows['A_'+i+'_'+target]['gradients'][n] for n in native}
                            b['residuals'][i+'_'+target]=dict(features={},gradients=groups(actual,expected,'amp'))
                R.all_call(bridge_evidence,world)
                del rows,bridge_rows,heads,models;models={};initial={};rngs={}
            entries=[c for f in evidence['fixtures'] for rows in f['legacy_combined'].values() for c in rows]
            evidence.update(legacy_gradients_within_old_bounds=all(c['within_old_gradient_bounds'] for c in entries),
                legacy_gradient_max_tolerance_ratio=max(e['max_tolerance_ratio'] for c in entries for e in c['gradients'].values()),passed=True)
            stage='admission';validate(evidence,dict(model_inventories={'candidate':params},identity_inventory=layout,active_probe_policy=POLICY),rank=rank,world=world)
            R.log('orthogonal_amp_admission',rank=rank,policy_version=POLICY['version'],legacy_gradients_within_old_bounds=evidence['legacy_gradients_within_old_bounds'],
                legacy_gradient_max_tolerance_ratio=evidence['legacy_gradient_max_tolerance_ratio'])
            return dict(passed=True,amp=True,gradients=len(params),checkpoint_backward=True,dense_active_reference=True,source_gradients=True,
                verification_kind=KIND,full_amp_oracle_gradient_admission=False,active_repeat=evidence)
        except Exception as exc:
            evidence.update(passed=False,error=dict(stage=stage,type=type(exc).__name__,message=str(exc)))
            R.log('active_component_failure',rank=rank,error=evidence['error']);raise
        finally:
            for owner,model in models.items():
                if owner in initial:model.load_state_dict(initial[owner],strict=True);model.zero_grad(set_to_none=True)
            if models and 'A' in rngs:restore_rank_state(models['A'],rngs['A'])
            if directory is not None:write_json(Path(directory)/'probe.json',evidence)

    return SimpleNamespace(run=run,validate=validate,limits=limits,tensor=tensor)
