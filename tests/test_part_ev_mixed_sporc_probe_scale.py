"""Fixed qualification scaling and shared raw-pool binding, never training."""
import copy
from importlib import import_module
from types import SimpleNamespace
import pytest
import torch

def context(method):return import_module('part_ev_'+method+'_sporc.context').context()

class TinyGradients(torch.nn.Module):
    def __init__(self):
        super().__init__();self.p=torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(.5)) for _ in range(293)])
    def forward(self):
        # Analytic master gradient is 2^-26. The explicitly half intermediate
        # underflows its unscaled cotangent; fixed scale256 preserves it.
        return sum(p.half().float()*2**-26 for p in self.p)

@pytest.mark.parametrize('scale',[1,256])
def test_fixed_probe_backward_against_analytic_program(scale):
    from part_ev_mixed_orthogonal.verification import fp16_probe_backward
    from part_ev_mixed_orthogonal.evidence import validate_probe_scale
    m=TinyGradients();state=copy.deepcopy(m.state_dict());loss=m()
    grads,proof=fp16_probe_backward(m,loss,scale=scale)
    expected=0. if scale==1 else 2**-26
    assert all(float(v)==expected for v in grads.values())
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in state.items())
    assert torch.equal(loss,m())
    packet=dict(fp16_probe=proof,gradients={'fp16':grads})
    validate_probe_scale(packet,set(grads),expected_scale=scale)
    wrong=copy.deepcopy(packet);wrong['fp16_probe']['scale']=1 if scale==256 else 256
    with pytest.raises(ValueError,match='Fixed FP16 probe'):validate_probe_scale(wrong,set(grads),expected_scale=scale)
    wrong=copy.deepcopy(packet);wrong['gradients']={'fp16':{k:v.clone() for k,v in grads.items()}}
    wrong['gradients']['fp16'][next(iter(grads))]+=1e-4
    with pytest.raises(ValueError,match='unscale mismatch'):validate_probe_scale(wrong,set(grads),expected_scale=scale)
    wrong=copy.deepcopy(packet);wrong['fp16_probe']['scaled'][next(iter(grads))].fill_(float('inf'))
    with pytest.raises(ValueError,match='unscale mismatch'):validate_probe_scale(wrong,set(grads),expected_scale=scale)

@pytest.mark.parametrize('bad',[0,255,512,256.,True,None])
def test_undeclared_scale_is_rejected(bad):
    from part_ev_mixed_orthogonal.verification import fp16_probe_backward
    m=TinyGradients()
    with pytest.raises(ValueError,match='Declared fixed FP16 probe scale'):fp16_probe_backward(m,m(),scale=bad)

def test_only_sporc_mixed_policy_changes_and_hash_binds_it(monkeypatch):
    c=context('mixed_orthogonal');native=c.source('config')
    assert 'fp16_probe_loss_scale' not in native.AMP_GRADIENT_POLICY
    assert c.C.AMP_GRADIENT_POLICY['fp16_probe_loss_scale']==256
    assert c.protocol.amp_fixtures()==c.C.AMP_GRADIENT_POLICY
    independent=c.protocol.amp_fixtures();independent['fp16_probe_loss_scale']=1
    assert c.C.AMP_GRADIENT_POLICY['fp16_probe_loss_scale']==256
    assert c.C.SCIENCE['architecture']==native.SCIENCE and c.C.PARITY==native.PARITY
    h=c.C.science_hash();monkeypatch.setitem(c.C.AMP_GRADIENT_POLICY,'fp16_probe_loss_scale',1)
    assert h!=c.C.science_hash()
    for method in ('measurement_axial','sparse_code','reciprocal_refinement'):
        other=context(method);assert other.C.AMP_GRADIENT_POLICY==other.source('config').AMP_GRADIENT_POLICY

@pytest.mark.parametrize('method',['measurement_axial','sparse_code','mixed_orthogonal','reciprocal_refinement'])
def test_one_complete_precision_pool_is_authenticated_and_reconstructed(method):
    c=context(method);E=c.port('evidence');calls=[]
    native=SimpleNamespace(validate_active=lambda *args,**kwargs:calls.append((args,kwargs)))
    fake=SimpleNamespace(C=c.C,source=lambda name:native)
    amp=dict(amp=True,cases=[dict(file='probes/case.pt',sha256='x',bytes=17)],forward_cases=['all sixteen'],active=['all units'])
    rows=dict(active_amp=amp,active_fp32=dict(amp,amp=False))
    E.validate_precision_pool(rows,{'science':'fixed'},'/raw',ctx=fake)
    assert len(calls)==1 and calls[0][0][0]['amp'] is True
    assert calls[0][0][0]['cases']==amp['cases'] and calls[0][1]['actual'] is False
    assert calls[0][1].get('fp16_probe_loss_scale')==(256 if method=='mixed_orthogonal' else None)
    for key in ('cases','forward_cases','active','amp'):
        wrong=copy.deepcopy(rows);wrong['active_fp32'][key]=[] if key!='amp' else True
        with pytest.raises(ValueError,match='precision-pool binding'):E.validate_precision_pool(wrong,{},'/raw',ctx=fake)
    wrong=copy.deepcopy(rows);wrong['active_amp']['amp']=False
    with pytest.raises(ValueError,match='precision-pool binding'):E.validate_precision_pool(wrong,{},'/raw',ctx=fake)
    wrong=copy.deepcopy(rows);wrong['active_fp32']['amp']=0
    with pytest.raises(ValueError,match='precision-pool binding'):E.validate_precision_pool(wrong,{},'/raw',ctx=fake)

def test_scaled_real_model_packet_stays_in_original_48_mib_bound(tmp_path):
    from part_ev_mixed_orthogonal import verification as V,model as M,packets as Q,evidence as E
    torch.set_num_threads(2);raw=V.fixtures.batch(2,3,seed=618);geo=V.geometry(V.values(raw,torch.device('cpu'))[2])
    values={};gradients={};proof=None
    for role in ('fp16','fp32','fp64'):
        m=M.nonzero_clone(M.build_model(trim=False,checkpointed=False),618).eval()
        if role=='fp64':m=m.double()
        xs=V.values(raw,torch.device('cpu'),torch.float64 if role=='fp64' else torch.float32)
        with V.fixed_geometry(m,geo),torch.autocast('cpu',dtype=torch.float16,enabled=role=='fp16'):
            logits=m(*xs);loss=(logits*torch.arange(1,11,dtype=torch.float64 if role=='fp64' else torch.float32)/10).sum()
        if role=='fp16':gradients[role],proof=V.fp16_probe_backward(m,loss,scale=256)
        else:loss.backward();gradients[role]=V.gradients(m)
        values[role]=logits.detach()
    row=dict(gradients=gradients,outputs=values,fp16_probe=proof,geometry=geo,inputs=raw)
    ref=Q.save(tmp_path,'probes/three_roles_scaled.pt',row,limit=48*2**20)
    restored=Q.load(tmp_path,ref)
    E.validate_probe_scale(restored,set(gradients['fp16']),expected_scale=256)
    assert ref['bytes']<48*2**20

def test_complete_real_three_role_pool_controller_reconstruction(tmp_path):
    """CPU half emulation tests the real controller, without GPU admission."""
    c=context('mixed_orthogonal');M=c.source('model');V=c.source('verification');Q=c.source('packets')
    from part_ev_mixed_orthogonal.observations import collect
    torch.set_num_threads(2);device=torch.device('cpu')
    amp=V.active(device);refs=[]
    for row in amp['cases']:
        n,seed=row['n'],row['seed'];raw=V.fixtures.batch(2,n,seed=seed)
        m=M.nonzero_clone(M.build_model(trim=False,checkpointed=False),seed).eval();xs=V.values(raw,device)
        with collect() as samples,V.fixed_geometry(m,row['geometry']),torch.autocast('cpu',dtype=torch.float16):
            out=m(*xs);loss=(out*torch.arange(1,11,dtype=torch.float32)/10).sum()
        gradients,probe=V.fp16_probe_backward(m,loss,scale=256)
        row['outputs']['fp16']=out.detach();row['gradients']['fp16']=gradients;row['fp16_probe']=probe
        row['operator_samples']['fp16']=samples['blocks']
        for ref in ('fp32','fp64'):
            row['numerical_diagnostics']['fp16_vs_'+ref]=Q.compare_gradients(gradients,row['gradients'][ref],amp=True)
        row['operator_samples']=Q.save(tmp_path,f'probes/math/operators_n{n}_s{seed}.pt',row['operator_samples'],limit=32*2**20)
        refs.append(Q.save(tmp_path,f'probes/gradients/n{n}_s{seed}.pt',row,limit=48*2**20))
    amp.update(amp=True,cases=refs,fp16_probe_loss_scale=256);forwards=[];geometries={}
    for seed in c.C.AMP_GRADIENT_POLICY['forward_seeds']:
        for n in c.C.AMP_GRADIENT_POLICY['forward_lengths']:
            raw=V.fixtures.batch(2,n,seed=seed);key=f'n{n}_s{seed}';geo=V.geometry(V.values(raw,device)[2]);outputs={}
            geometries[key]=geo
            for role in ('fp16','fp32','fp64'):
                m=M.build_model(trim=False,checkpointed=False).eval()
                if role=='fp64':m=m.double()
                xs=V.values(raw,device,torch.float64 if role=='fp64' else torch.float32)
                with torch.no_grad(),V.fixed_geometry(m,geo),torch.autocast('cpu',dtype=torch.float16,enabled=role=='fp16'):
                    outputs[role]=m(*xs)
            forwards.append(Q.save(tmp_path,f'probes/forward/{key}.pt',dict(n=n,seed=seed,inputs=V.values(raw,device),
                geometry_key=key,outputs=outputs,labels=raw[1]['_label_']),limit=256*2**10))
    amp['forward_cases']=forwards
    amp['shared_state']=Q.save(tmp_path,'probes/numerical_state.pt',dict(state=V.weights(M.build_model(trim=False)),geometries=geometries),limit=128*2**20)
    spec=dict(model_inventories={'candidate':M.inventory(M.build_model(trim=False))})
    rows=dict(active_amp=amp,active_fp32=dict(amp,amp=False))
    c.port('evidence').validate_precision_pool(rows,spec,tmp_path)
