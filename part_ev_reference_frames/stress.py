"""Fixed physical stress inputs, never used for real-data runtime projection."""
import math
from .config import PHYS

def fixed(kind,events=512):
    from .runtime import fixed_batch
    batch=fixed_batch(events,128);v=batch[0]['pf_vectors']
    if kind in ('highboost','transition','collinear_low'):
        rho={'highboost':PHYS['rho_hi']*1.1,'transition':(PHYS['rho_lo']+PHYS['rho_hi'])/2,'collinear_low':0.}[kind]
        v.zero_();v[:,0]=math.sqrt(1-rho);v[:,3]=1.
        if kind=='collinear_low':v[:,:,1::2]*=1e-12
    elif kind=='mixed':
        v[0].zero_();v[0,0]=math.sqrt(1-PHYS['rho_hi']*1.1);v[0,3]=1.
        if events>1:v[1].zero_()
        if events>2:batch[0]['pf_mask'][2,:,1:]=False
        if events>3:v[3].zero_();v[3,0]=1.;v[3,3]=1.
        if events>4:v[4].zero_();v[4,0]=1.;v[4,3]=.5
    elif kind!='real':raise ValueError('Unknown physical stress fixture')
    return batch
