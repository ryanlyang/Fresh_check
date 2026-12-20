"""Native CUDA SyncBN; labelled differentiable CPU/Gloo equation emulation."""
import torch
from torch import nn
import torch.distributed as dist

class DistributedBatchNorm1d(nn.SyncBatchNorm,nn.BatchNorm1d):
    """Also a BatchNorm1d, preserving native complete-state/counter validators."""
    def forward(self,x):
        if x.device.type!='cpu' or not self.training or not dist.is_initialized() or dist.get_world_size(self.process_group)==1:
            return nn.SyncBatchNorm.forward(self,x)
        from torch.distributed.nn.functional import all_reduce
        if not self.track_running_stats:raise ValueError('Native running-statistics normalization required')
        work=x if x.dtype==torch.float64 else x.float()
        dimensions=(0,*range(2,x.ndim));count=work.numel()//work.shape[1]
        total=work.new_tensor(count);dist.all_reduce(total,group=self.process_group)
        if total<=1:raise ValueError('Global BN needs at least two observations')
        mean=all_reduce(work.sum(dimensions),group=self.process_group)/total
        shape=[1,-1]+[1]*(x.ndim-2);centered=work-mean.reshape(shape)
        variance=all_reduce(centered.square().sum(dimensions),group=self.process_group)/total
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            factor=self.momentum if self.momentum is not None else 1/float(self.num_batches_tracked)
            self.running_mean.lerp_(mean.detach().to(self.running_mean),factor)
            self.running_var.lerp_((variance.detach()*total/(total-1)).to(self.running_var),factor)
        out=centered*torch.rsqrt(variance.reshape(shape)+self.eps)
        if self.affine:out=out*self.weight.reshape(shape)+self.bias.reshape(shape)
        return out.to(x.dtype)

class CPUEquationBatchNorm1d(nn.BatchNorm1d):
    """Gloo test adapter; never used as evidence of CUDA SyncBN execution."""
    forward=DistributedBatchNorm1d.forward
    process_group=None
    _check_non_zero_input_channels=nn.SyncBatchNorm._check_non_zero_input_channels

def convert(module,*,cpu_equations=False):
    target=CPUEquationBatchNorm1d if cpu_equations else DistributedBatchNorm1d
    for name,child in list(module.named_children()):
        if isinstance(child,nn.BatchNorm1d) and type(child) is not target:
            if not child.track_running_stats:raise ValueError('Unexpected native BN policy')
            replacement=target(child.num_features,eps=child.eps,momentum=child.momentum,
                affine=child.affine,track_running_stats=child.track_running_stats)
            replacement.weight=child.weight;replacement.bias=child.bias
            replacement.running_mean=child.running_mean;replacement.running_var=child.running_var
            replacement.num_batches_tracked=child.num_batches_tracked;replacement.training=child.training
            setattr(module,name,replacement)
        else:convert(child,cpu_equations=cpu_equations)
    return module
