"""Mandatory model-free geometry bank for each fresh sparse/mixed A100 rank."""
import math
import torch
from .policy import VERSION,require_policy
from .capture import capture
from .verifier import validate as validate_geometry,require

GRADIENT_CASES=((3,618),(7,1770),(128,4291))
FORWARD_LENGTHS=(1,2,3,7,17,65,97,128)
FORWARD_SEEDS=(2409,4291)
CONTROLS=('hand_values','wrap_boundary','signed_pi_boundary','duplicates',
          'near_collinear','floor_neighborhood','wrapped_padding','permuted_padding')


def case_names():
    return [f'gradient_n{n}_s{s}' for n,s in GRADIENT_CASES]+[
        f'forward_n{n}_s{s}' for s in FORWARD_SEEDS for n in FORWARD_LENGTHS]+list(CONTROLS)


def cases(fixtures):
    out={}
    for purpose,pairs in (('gradient',GRADIENT_CASES),('forward',[(n,s) for s in FORWARD_SEEDS for n in FORWARD_LENGTHS])):
        for n,seed in pairs:
            raw=fixtures.batch(2,n,seed=seed)[0]
            out[f'{purpose}_n{n}_s{seed}']=(raw['pf_vectors'],raw['pf_mask'])
    def add(name,v,mask=None):
        if v.ndim==2:v=v.T[None].expand(2,-1,-1).clone()
        v=v.float();out[name]=(v,torch.ones(len(v),1,v.shape[-1],dtype=torch.bool) if mask is None else mask)
    add('hand_values',torch.tensor([[3.,0.,0.,5.],[0.,4.,0.,5.]],dtype=torch.float64))
    phi=torch.tensor([math.pi-2**-16,-math.pi+2**-16],dtype=torch.float64)
    add('wrap_boundary',torch.stack((3*phi.cos(),3*phi.sin(),phi*0,phi*0+5),-1))
    add('signed_pi_boundary',torch.tensor([[-3.,0.,0.,5.],[-3.,-0.,0.,5.]],dtype=torch.float64))
    add('duplicates',fixtures.batch(2,7,seed=765)[0]['pf_vectors'][:,:,:1].expand(-1,-1,7).clone())
    add('near_collinear',torch.tensor([[1e-6,1e-10,1e-6,1.],[1e-6,-1e-10,1e-6,1.],[1e-6,0.,1e-6,1.]],dtype=torch.float64))
    add('floor_neighborhood',torch.tensor([[0.,0.,0.,1.],[1e-4,0.,0.,1.],[1e-4,1e-8,0.,1.]],dtype=torch.float64))
    raw=fixtures.batch(2,17,seed=2409,counts=[3,1])[0]
    add('wrapped_padding',raw['pf_vectors'],raw['pf_mask'])
    order=torch.randperm(17,generator=torch.Generator().manual_seed(765))
    add('permuted_padding',raw['pf_vectors'][:,:,order],raw['pf_mask'][:,:,order])
    require(list(out)==case_names(),'Complete fixed geometry bank')
    return out


def collect(fixtures,geometry,device,*,root,packets,version,binding):
    require_policy(version);rows={}
    for name,(v,mask) in cases(fixtures).items():
        actual=geometry(v.to(device))
        witness=capture(v.to(device),actual,version=version,binding=dict(binding,purpose='geometry_bank',case=name))
        rows[name]=dict(vectors=v,mask=mask,geometry=actual.cpu(),witness=witness)
    packet=packets.save(root,'probes/native_geometry_bank.pt',rows,limit=8*2**20)
    return dict(policy=VERSION,binding=binding,execution=device.type,cases=case_names(),packet=packet)


def validate(proof,fixtures,*,root,packets,version,binding,execution):
    require_policy(version)
    require(isinstance(proof,dict) and set(proof)=={'policy','binding','execution','cases','packet'}
        and proof['policy']==VERSION and proof['binding']==binding and proof['execution']==execution
        and proof['cases']==case_names(),'Complete source/job/rank-bound geometry bank required')
    raw=packets.load(root,proof['packet']);expected=cases(fixtures)
    require(isinstance(raw,dict) and set(raw)==set(expected),'Every geometry bank raw case required')
    results={}
    def equal(a,b):
        return (isinstance(a,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and a.device.type=='cpu'
            and torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8)))
    for name,(v,mask) in expected.items():
        r=raw[name]
        require(isinstance(r,dict) and set(r)=={'vectors','mask','geometry','witness'}
            and equal(r['vectors'],v) and equal(r['mask'],mask),'Exact geometry bank input/mask identity required: '+name)
        try:
            results[name]=validate_geometry(v,r['geometry'],r['witness'],version=version,
                binding=dict(binding,purpose='geometry_bank',case=name),execution=execution)
        except ValueError as error:raise ValueError('Geometry bank '+name+': '+str(error)) from error
    return results
