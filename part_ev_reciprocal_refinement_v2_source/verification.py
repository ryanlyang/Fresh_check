"""Native proof interfaces, v2 initialization, exact fixed256 and adopted core bank."""
from part_ev_reciprocal_refinement_v2_sporc.binding import bind
bind(__name__,'verification',globals())
from part_ev_reciprocal_refinement_v2 import verification as W
from part_ev_reciprocal_refinement_v2.policy import FP16_PROBE_LOSS_SCALE,CORE_QUALIFICATION_POLICY
from .config import AMP_GRADIENT_POLICY as POLICY


def forward_bank(device,*,amp=False,packet_root=None,geometry_policy=None,identity=None):
    rows=[];geometries={};witnesses={};roles=('fp16','fp32','fp64') if amp else ('fp32','fp64')
    for seed in POLICY['forward_seeds']:
        for n in POLICY['forward_lengths']:
            raw=fixtures.batch(2,n,seed=seed);geo=geometry(values(raw,device)[2]);key=f'n{n}_s{seed}'
            records={r:W.run_role(raw,geo,device,r) for r in roles}
            outputs={r:d['logits'] for r,d in records.items()}
            forces={r:[[d['samples'][str(k)]['steps'][j]['force'] for j in range(2)]
                for k in range(3)] for r,d in records.items()}
            for k in range(3):
                for j in range(2):
                    Q.close(forces['fp32'][k][j].double(),forces['fp64'][k][j],rtol=2e-4,atol=2e-5)
                    if amp:
                        for role in ('fp32','fp64'):
                            for a,b in zip(forces['fp16'][k][j],forces[role][k][j]):
                                Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
            Q.close(outputs['fp32'].double(),outputs['fp64'],rtol=2e-5,atol=2e-6)
            labels=raw[1]['_label_']
            if amp:
                for role in ('fp32','fp64'):
                    for a,b in zip(outputs['fp16'],outputs[role]):Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
                    Q.close(F.cross_entropy(outputs['fp16'].double(),labels),F.cross_entropy(outputs[role].double(),labels),rtol=.002,atol=.002)
            geometries[key]=geo.cpu()
            if geometry_policy is not None:
                from part_ev_native_geometry.capture import capture
                witnesses[key]=capture(values(raw,device)[2],geo,version=geometry_policy,
                    binding=dict(identity,purpose='forward',n=n,seed=seed))
            row=dict(n=n,seed=seed,inputs=values(raw,torch.device('cpu')),geometry_key=key,outputs=outputs,forces=forces,labels=labels)
            rows.append(Q.save(packet_root,f'probes/forward/{key}.pt',row,limit=8*2**20) if packet_root is not None else row)
    shared=dict(state=weights(build_model(trim=False)),geometries=geometries)
    if geometry_policy is not None:shared['geometry_witnesses']=witnesses
    return rows,Q.save(packet_root,'probes/numerical_state.pt',shared,limit=128*2**20) if packet_root is not None else shared


def active(device,*,amp=False,packet_root=None,identity=None,_cpu_amp_emulation=False,geometry_policy=None):
    if _cpu_amp_emulation and (not amp or device.type!='cpu'):raise ValueError('Explicit CPU-only AMP test emulation')
    if amp and device.type!='cuda' and not _cpu_amp_emulation:raise ValueError('Actual CUDA required')
    if packet_root is None:raise ValueError('Complete bounded raw proof root required')
    refs=[];active_names=set();roles=('fp16','fp32','fp64') if amp else ('fp32','fp64')
    for n,seed in POLICY['gradient_cases']:
        raw=fixtures.batch(2,n,seed=seed);geo=geometry(values(raw,device)[2])
        records={r:W.run_role(raw,geo,device,r,clone_seed=seed,backward=True) for r in roles}
        outputs={r:d['logits'] for r,d in records.items()};grads={r:d['gradients'] for r,d in records.items()}
        inputs={r:d['input_gradient'] for r,d in records.items()};numeric={}
        samples=Q.save(packet_root,f'probes/math/operators_n{n}_s{seed}.pt',
            {r:d['samples'] for r,d in records.items()},limit=32*2**20)
        row=dict(n=n,seed=seed,inputs=values(raw,torch.device('cpu')),geometry=geo.cpu(),outputs=outputs,
            gradients=grads,input_gradients=inputs,operator_samples=samples,numerical_diagnostics=numeric)
        if geometry_policy is not None:
            from part_ev_native_geometry.capture import capture
            row['geometry_witness']=capture(values(raw,device)[2],geo,version=geometry_policy,
                binding=dict(identity,purpose='gradient',n=n,seed=seed))
        if amp:row['fp16_probe']=records['fp16']['fp16_probe']
        path=f'probes/gradients/n{n}_s{seed}.pt'
        try:
            Q.close(inputs['fp32'].double(),inputs['fp64'],rtol=2e-5,atol=2e-4)
            Q.close(outputs['fp32'].double(),outputs['fp64'],rtol=2e-5,atol=2e-6)
            numeric['fp32_vs_fp64']=Q.compare_gradients(grads['fp32'],grads['fp64'])
            if amp:
                W.validate_unscale(dict(gradients=grads['fp16'],input_gradient=inputs['fp16'],fp16_probe=row['fp16_probe']))
                for role in ('fp32','fp64'):
                    Q.close(inputs['fp16'].double(),inputs[role].double(),rtol=.01,atol=.001,norm=True)
                    numeric['fp16_vs_'+role]=Q.compare_gradients(grads['fp16'],grads[role],amp=True)
                    for a,b in zip(outputs['fp16'],outputs[role]):Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
        except ValueError as error:
            Q.save(packet_root,path,dict(row,failure=str(error),binding=identity),limit=48*2**20)
            raise
        active_names.update(name for name,g in grads['fp64'].items() if float(g.norm())>1e-12)
        refs.append(Q.save(packet_root,path,row,limit=48*2**20))
    result=dict(passed=True,amp=amp,execution='gh200' if device.type=='cuda' else 'cpu',binding=identity,
        parameters=1238324,gradient_tensors=147,active=sorted(active_names),cases=refs,
        fp16_probe_loss_scale=FP16_PROBE_LOSS_SCALE,core_qualification_policy=CORE_QUALIFICATION_POLICY)
    if geometry_policy is not None:result['geometry_policy']=geometry_policy
    if amp:
        result['forward_cases'],result['shared_state']=forward_bank(device,amp=True,packet_root=packet_root,
            geometry_policy=geometry_policy,identity=identity)
        from .force_bank import checks
        result['force_bank']=checks(device,packet_root=packet_root)
    return result
