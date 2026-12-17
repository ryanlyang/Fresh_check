"""Consumed versus prefetched cursors with replayable next-batch fingerprints."""
from part_ev_screen.data import batch_fingerprint

def descriptors(inventory):
    from part_ev_fullscale.data import _stream_seed,rank_file_dict
    return {split:dict(split=split,seed=101,epoch=0,rank=0,world_size=1,workers=2,
      batch=512,fetch_step=.01,private_seed=_stream_seed(101,split,0,0),
      file_groups=rank_file_dict(split,inventory,0,1),
      worker_seed='native_torch_initial_seed_python_numpy_uint32') for split in ('train','val')}

class TrackedIterator:
    def __init__(self,iterator):self.iterator=iterator;self.pending=None;self.consumed=0;self.last=None
    def __iter__(self):return self
    def peek(self):
        if self.pending is None:self.pending=next(self.iterator)
        return self.pending
    def __next__(self):
        raw=self.peek();self.pending=None;self.consumed+=1;self.last=batch_fingerprint(raw)
        return raw
    def witness(self):
        return dict(consumed=self.consumed,last_batch_sha256=self.last,next_batch_sha256=batch_fingerprint(self.peek()))
    def verify(self,expected):
        if self.witness()!=expected:raise ValueError('Reconstructed consumed/next native stream differs')
