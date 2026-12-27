"""Relational SPORC native streams with cooperative, verified final retirement.

Active samples, batching, worker seeds and private generators remain native.
Retirement is terminal: prefetched batches are discarded only after the caller
has finished model/replay work, never through its logical iterator or cursor.
Ported from part_ev_particle_field_sporc.loaders; no shared campaign is changed.
"""
import threading
import time
import torch
from part_ev_fullscale.data import build_loader as native_loader
from part_ev_fullscale.data import shutdown_loader as native_shutdown
from .loader_evidence import POLICY,validate_shutdown,validate_group


class RetiringDataset(torch.utils.data.IterableDataset):
    def __init__(self,native,event):self.native=native;self.event=event
    def __iter__(self):
        if self.event.is_set():return
        stream=iter(self.native)
        while not self.event.is_set():
            try:value=next(stream)
            except StopIteration:return
            yield value


def cooperative_loader(native):
    """Copy the diagnostic-qualified public settings before any iterator starts."""
    if (native.num_workers<1 or not native.persistent_workers
            or not isinstance(native.dataset,torch.utils.data.IterableDataset)
            or getattr(native,'_iterator',None) is not None):
        raise ValueError('Retirement requires an unstarted native persistent iterable loader')
    event=native.multiprocessing_context.Event()
    settings={k:getattr(native,k) for k in ('batch_size','num_workers','collate_fn','pin_memory','drop_last',
        'timeout','worker_init_fn','multiprocessing_context','generator','prefetch_factor','persistent_workers','pin_memory_device')}
    if hasattr(native,'in_order'):settings['in_order']=native.in_order
    loader=torch.utils.data.DataLoader(RetiringDataset(native.dataset,event),**settings)
    loader._relational_retirement=event
    return loader


def build_loader(split,*args,**kwargs):
    if split not in ('train','val'):raise ValueError('Only the approved continuous train/validation streams')
    native,config=native_loader(split,*args,**kwargs)
    return cooperative_loader(native),config


def retire(loader):
    """Drain only outstanding prefetch; errors/excess work are never accepted."""
    iterator=loader._iterator;generator=loader.generator.get_state().clone()
    bound=loader.prefetch_factor*loader.num_workers;drained=0
    loader._relational_retirement.set()
    for batch in iterator:
        drained+=1;del batch
        if drained>bound:raise ValueError('Retirement exceeded the outstanding-prefetch bound')
    statuses=list(iterator._workers_status)
    if len(statuses)!=loader.num_workers or any(statuses):raise ValueError('Worker exhaustion was not acknowledged')
    if not torch.equal(generator,loader.generator.get_state()):raise ValueError('Retirement changed the private loader generator')
    return dict(drained_batches=drained,prefetch_bound=bound,all_workers_exhausted=True,private_generator_exact=True)


def shutdown_loader(loader):
    """Retire on the rank's main thread, release, then require clean worker exits."""
    if threading.current_thread() is not threading.main_thread():
        raise ValueError('Cooperative loader shutdown must run on the main thread')
    if not hasattr(loader,'_relational_retirement'):raise ValueError('Unqualified loader retirement')
    start=time.monotonic();iterator=getattr(loader,'_iterator',None)
    if iterator is None:
        loader._relational_retirement.set()
        return dict(policy=POLICY,started=False,main_thread=True,seconds=time.monotonic()-start)
    workers=list(iterator._workers);pin=getattr(iterator,'_pin_memory_thread',None)
    try:
        if len(workers)!=loader.num_workers:raise ValueError('Incomplete loader worker inventory')
        retirement=retire(loader)
    finally:native_shutdown(loader)
    rows=[dict(pid=w.pid,alive=w.is_alive(),exitcode=w.exitcode) for w in workers]
    pin_alive=False if pin is None else pin.is_alive()
    if any(r['alive'] or r['exitcode']!=0 for r in rows) or pin_alive:
        raise ValueError('Worker shutdown did not produce clean zero exits and a stopped pin thread')
    return dict(policy=POLICY,started=True,main_thread=True,seconds=time.monotonic()-start,
        worker_count=loader.num_workers,workers=rows,pin_thread_present=pin is not None,
        pin_thread_alive=pin_alive,**retirement)


def shutdown_loaders(loaders,runtime,world):
    """All ranks close local workers on main, including root-only validation.

    The callback has no collectives. Attempt every local close before sharing
    failures, so one broken stream does not abandon the other one's workers.
    """
    def close():
        rows={};errors=[]
        for split,loader in loaders.items():
            try:rows[split]=shutdown_loader(loader)
            except Exception as error:errors.append(f'{split}: {type(error).__name__}: {error}')
        if errors:raise RuntimeError('; '.join(errors))
        return rows
    return runtime.all_call(close,world)
