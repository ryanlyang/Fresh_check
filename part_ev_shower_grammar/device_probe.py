"""Benchmark-only resident-scaffold CUDA event timing; not a production path."""
import time
import torch

class ResidentHandle:
    def __init__(self,tree):self.tree=tree
    def join(self):return self.tree
    def close(self):pass

class ResidentExecutor:
    def __init__(self,model,tree):self.model=model;self.tree=tree
    def start(self,vectors,mask):
        if self.model.training or tuple(mask.shape)!=(self.tree['B'],1,self.tree['N']):raise ValueError('Fixed evaluation probe only')
        return ResidentHandle(self.tree)

def measure(model,values,device,warmup,steps):
    if device.type!='cuda':raise ValueError('Device-only timing requires actual CUDA events')
    if model.training or torch.is_grad_enabled():raise ValueError('Resident-scaffold timing is evaluation/no-grad only')
    original=getattr(model.mod,'geometry_executor',None)
    if original is not None:
        handle=original.start(values[2],values[3])
        try:tree=handle.join()
        finally:handle.close()
        model.mod.geometry_executor=ResidentExecutor(model,tree)
    try:
        for _ in range(warmup):model(*values)
        torch.cuda.synchronize(device);start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        wall=time.monotonic();start.record()
        for _ in range(steps):
            output=model(*values)
            if not bool(output.isfinite().all()):raise ValueError('Nonfinite resident inference')
        end.record();end.synchronize()
        return dict(kind='fixed_resident_scaffold_cuda_events_not_end_to_end',warmup=warmup,steps=steps,
            seconds=start.elapsed_time(end)/1000,wall_seconds=time.monotonic()-wall,
            includes_python_launch_gaps=True,excludes_geometry_and_metadata_copies=True)
    finally:
        if original is not None:model.mod.geometry_executor=original
