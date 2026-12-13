"""Differentiable uniform/energy measures with explicit count and amplitude."""
import torch
from .observations import typed,observe,threshold,real_dtype,target

@torch.profiler.record_function('particle_field.measures')
def measures(score,valid,raw_energy,total,fractions,floor,count):
    with torch.autocast(score.device.type,enabled=False):
        dtype=real_dtype(score);n=count.to(dtype);prob=typed('sigmoid',torch.sigmoid(score.to(dtype)))
        emphasis=.5+prob
        u=valid.to(dtype)/n[:,None]
        den=typed('energy_denominator',(fractions*emphasis).sum(-1)+floor)
        weighted=(fractions*emphasis+floor[:,None]/n[:,None])/den[:,None]
        e=torch.where(valid,.25/n[:,None]+.75*weighted,0)
        mu=typed('measures',torch.stack((u,e),1))
        neff=1/e.square().sum(-1)
        weighted_total=(raw_energy*emphasis.double()).sum(-1)
        amplitude=typed('amplitude_logs',torch.stack((torch.log1p(total/20),torch.log1p(weighted_total/20)),-1))
        stats=typed('statistics',torch.cat(((n/128)[:,None],amplitude.to(dtype),(neff/n)[:,None]),-1))
        if target() is not None:
            with torch.no_grad():
                observe('measures',sum_error=(mu.sum(-1)-1).abs(),floor_margin=(e-.25/n[:,None])[valid],
                    denominator=den,support=neff,relative_support=neff/n,statistics=stats,
                    support_lower_error=(1-neff).clamp_min(0),support_upper_error=(neff-n).clamp_min(0))
        threshold('gate_saturated',prob[valid],low=.01,high=.99)
        return mu,stats
