"""Per-model bounded overlap; every handle owns its staging and device metadata."""
from concurrent.futures import ThreadPoolExecutor,Future
import threading
import time
import torch

class TreeHandle:
    def __init__(self,owner,slot,future,copies,started):
        self.owner=owner;self.slot=slot;self.future=future;self.copies=copies;self.started=started
        self.upload=None;self.upload_start=None;self.copy_start=None;self.tree=None;self.closed=False;self.stats={}

    def join(self):
        if self.closed:raise RuntimeError('Closed scaffold handle')
        if self.tree is not None:return self.tree
        start=time.monotonic()
        with torch.profiler.record_function('grammar.wait_for_scaffold'):cpu,stats=self.future.result()
        self.stats=dict(stats,wait_seconds=time.monotonic()-start)
        self.owner.last_fingerprint=stats.get('scaffold_sha256')
        device=self.owner.device
        with torch.profiler.record_function('grammar.metadata_h2d'):
            if device.type=='cuda':
                with torch.cuda.stream(self.owner.upload_stream):
                    self.upload_start=torch.cuda.Event(enable_timing=True);self.upload_start.record()
                    self.tree,self.transfer_owners=cpu.transfer(device);self.upload=torch.cuda.Event(enable_timing=True);self.upload.record()
                torch.cuda.current_stream(device).wait_event(self.upload)
            else:self.tree=cpu
        self.cpu=cpu;self.owner.last_stats=self.stats
        return self.tree

    def close(self):
        if self.closed:return
        try:
            try:self.future.result() # joins even on forward failure
            finally:
                if self.copies is not None:self.copies.synchronize()
                # Also drains a partly enqueued upload when transfer() raised
                # before its completion event could be recorded.
                if self.owner.device.type=='cuda':self.owner.upload_stream.synchronize()
            if self.copy_start is not None:self.stats['d2h_seconds']=self.copy_start.elapsed_time(self.copies)/1000
            if self.upload_start is not None and self.upload is not None:self.stats['h2d_seconds']=self.upload_start.elapsed_time(self.upload)/1000
        finally:
            self.closed=True;self.owner.active=None;self.owner.available.append(self.slot)


class GeometryExecutor:
    def __init__(self,backend,*,synchronous=False):
        self.backend=backend;self.device=None;self.pool=None;self.active=None
        self.synchronous=synchronous;self.audit_fingerprint=False;self.pending_future=None;self.closed=False
        self.slots=[None,None];self.available=[0,1];self.last_stats={};self.last_fingerprint=None;self.started=0;self.completed=0

    def start(self,vectors,mask):
        if self.closed:raise RuntimeError('Scaffold executor was shut down')
        if self.active is not None:raise RuntimeError('One scaffold future per model allowed')
        try:return self._start(vectors,mask)
        except BaseException:
            try:
                if self.pending_future is not None:self.pending_future.result()
            finally:
                if self.device is not None and self.device.type=='cuda':
                    for name in ('copy_stream','upload_stream'):
                        stream=getattr(self,name,None)
                        if stream is not None:stream.synchronize()
                self.pending_future=None;self.available=[0,1];self.active=None;self.started=self.completed
            raise

    def _start(self,vectors,mask):
        if self.device is None:
            self.device=vectors.device
            if self.device.type=='cuda':
                self.copy_stream=torch.cuda.Stream(device=self.device);self.upload_stream=torch.cuda.Stream(device=self.device)
            self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='shower-scaffold')
        if vectors.device!=self.device:raise ValueError('Move an idle model before first forward, not during geometry work')
        slot=self.available.pop(0);started=time.monotonic();B,_,N=vectors.shape
        copies=None;copy_start=None
        if self.device.type=='cuda':
            if self.slots[slot] is None or self.slots[slot][0].shape!=(B,N,4):
                self.slots[slot]=(torch.empty(B,N,4,dtype=torch.float64,pin_memory=True),torch.empty(B,N,dtype=torch.uint8,pin_memory=True))
            host,hm=self.slots[slot]
            with torch.profiler.record_function('grammar.geometry_d2h'):
                self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(self.copy_stream):
                    copy_start=torch.cuda.Event(enable_timing=True);copy_start.record()
                    host.copy_(vectors.detach().transpose(1,2),non_blocking=True);hm.copy_(mask[:,0].detach(),non_blocking=True)
                    vectors.record_stream(self.copy_stream);mask.record_stream(self.copy_stream)
                    copies=torch.cuda.Event(enable_timing=True);copies.record()
        else:host=vectors.detach().transpose(1,2).double().contiguous();hm=mask[:,0].detach().byte().contiguous()
        def work():
            if copies is not None:copies.synchronize()
            begin=time.monotonic()
            try:cpu=self.backend.build(host.numpy(),hm.numpy())
            finally:self.completed+=1
            stats=dict(cpu_total_seconds=time.monotonic()-begin,
                native_threads=4,python_thread=threading.get_ident(),events=B,particles=N)
            if hasattr(cpu,'host_stats'):
                # Reading production telemetry must not materialize the lazy
                # Python scaffolds and accidentally undo the packing speedup.
                stats.update(cpu.host_stats)
            else:
                stats.update(build_nanoseconds=sum(s.counters.get('build_nanoseconds',0) for s in cpu.scaffolds if hasattr(s,'counters')),
                    schedule_nanoseconds=sum(s.counters.get('schedule_nanoseconds',0) for s in cpu.scaffolds if hasattr(s,'counters')))
                internal=sum(s.schedule.vertices for s in cpu.scaffolds)
                stats.update(internal_nodes=internal,
                    multiway_fraction=sum(len(c)>2 for s in cpu.scaffolds for c in s.children)/max(1,internal),
                    maximum_height=max(s.height[s.root] for s in cpu.scaffolds),
                    maximum_contraction_rounds=max((max((p['round']+1 for p in s.schedule.phases),default=0) for s in cpu.scaffolds),default=0),
                    zero_energy_jets=sum(float(s.vectors[s.root][3])==0 for s in cpu.scaffolds),
                    zero_energy_internal=sum(float(s.vectors[i][3])==0 for s in cpu.scaffolds for i,c in enumerate(s.children) if c))
            if self.audit_fingerprint:
                from part_ev_fullscale.protocol import digest
                import hashlib
                stats['scaffold_sha256']=digest(dict(raw_vectors=hashlib.sha256(host.numpy().tobytes()).hexdigest(),
                    mask=hashlib.sha256(hm.numpy().tobytes()).hexdigest(),trees=[dict(root=s.root,children=s.children,parent=s.parent,
                    schedule=dict(root=s.schedule.root,vertices=s.schedule.vertices,edges=s.schedule.edges,phases=s.schedule.phases,
                        unary_versions=s.schedule.unary_versions,edge_versions=s.schedule.edge_versions,final_root_unary=s.schedule.final_root_unary))
                    for s in cpu.scaffolds]))
            return cpu,stats
        self.started+=1
        try:
            if self.synchronous:
                future=Future()
                try:future.set_result(work())
                except BaseException as exc:future.set_exception(exc)
            else:future=self.pool.submit(work)
            self.pending_future=future
            self.active=TreeHandle(self,slot,future,copies,started);self.active.copy_start=copy_start
            self.pending_future=None
        except BaseException:
            if copies is not None:copies.synchronize()
            self.available.append(slot);raise
        return self.active

    def drain(self):
        if self.active is not None:self.active.close()
        if self.started!=self.completed:raise RuntimeError('Geometry future did not finish')

    def shutdown(self):
        try:self.drain()
        finally:
            if self.pool is not None:self.pool.shutdown(wait=True);self.pool=None
            self.closed=True


def drain(model):
    executor=getattr(model.mod,'geometry_executor',None)
    if executor is not None:executor.drain()
