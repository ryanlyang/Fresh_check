"""Versioned native file sharding and private worker-generator authority."""
def descriptors(inventory):
    from part_ev_fullscale.data import _stream_seed,rank_file_dict
    def entry(split,rank,world,workers,batch):
        return dict(split=split,seed=101,epoch=0,rank=rank,world_size=world,workers=workers,batch=batch,fetch_step=.01,
            private_seed=_stream_seed(101,split,0,rank),file_groups=rank_file_dict(split,inventory,rank,world),
            worker_seed='native_torch_initial_seed_python_numpy_uint32')
    return dict(train=[entry('train',rank,2,1,256) for rank in (0,1)],val=entry('val',0,1,2,512))
