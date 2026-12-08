"""Declared mathematical views; never model accuracy or real-data evidence."""
import torch

KINDS=('ordinary','constant','near_constant','rank_one','masked','extreme_scores','floor_dominated','maximal_trace')

def view_fixture(n,kind,device):
    generator=torch.Generator().manual_seed(818+n)
    x=(torch.rand(1,n,32,generator=generator)*1.4-.7).double().to(device)
    raw=torch.randn(1,n,generator=generator,dtype=torch.float64).to(device)*.3
    valid=torch.ones(1,n,device=device,dtype=torch.bool)
    if kind=='constant':x.fill_(.25)
    if kind=='near_constant':x=(.25+x.float()*1e-6).double()
    if kind=='rank_one':x=x[:,:,:1].expand(-1,-1,32).clone()
    if kind=='masked' and n>1:valid[:,1::2]=False;x[:,1::2]=float('nan');raw[:,1::2]=float('nan')
    if kind=='extreme_scores':raw=torch.where(torch.arange(n,device=device)%2==0,raw.new_tensor(1e30),raw.new_tensor(-1e30))[None]
    if kind=='floor_dominated':x=x*1e-10
    if kind=='maximal_trace':
        x=torch.where(torch.arange(n,device=device)%2==0,x.new_tensor(1.),x.new_tensor(-1.))[None,:,None].expand(1,n,32).clone()
        raw=raw*0
    return x,raw,valid

def isotropic_fixture(device,n=64,scale=.2):
    from scipy.linalg import hadamard
    x=torch.tensor(hadamard(n)[:,1:33],device=device,dtype=torch.float64)[None]*scale
    return x,torch.zeros(1,n,device=device,dtype=torch.float64),torch.ones(1,n,device=device,dtype=torch.bool)
