"""Actual engine/checkpoint transactions on explicitly synthetic clock fixtures."""
from copy import deepcopy
import torch
import pytest
from part_ev_reciprocal_refinement import engine as E,runtime as R,restart as S,protocol as P
from part_ev_reciprocal_refinement.fixtures import batch
from part_ev_reciprocal_refinement.retention import CheckpointStore
from part_ev_screen.data import batch_fingerprint

torch.set_num_threads(2)

def test_actual_validation_loop_consumes_2500_complete_batches_and_honors_stop(monkeypatch):
    raw=batch(512,1,seed=719101,counts=[1]*512)
    class Source:
        consumed=0
        def __next__(self):self.consumed+=1;return raw
    class Model(torch.nn.Module):
        use_amp=False
        def forward(self,*args):return torch.zeros(512,10)
    def metrics(a,y):
        assert a.shape==(1280000,10) and y.shape==(1280000,)
        return dict(events=len(y),accuracy=float((a.argmax(-1)==y).mean()))
    monkeypatch.setattr(E,'classification_metrics',metrics)
    monkeypatch.setattr(R,'STOP',False);monkeypatch.setattr(R,'DEADLINE',float('inf'))
    source=Source();model=Model().train();result=E.validate(model,source,torch.device('cpu'),1280000)
    assert source.consumed==2500 and result['events']==1280000 and not model.training
    interrupted=Source();monkeypatch.setattr(R,'stopped',lambda:interrupted.consumed==3)
    assert E.validate(model,interrupted,torch.device('cpu'),1280000) is None
    assert interrupted.consumed==3


@pytest.fixture(scope='module')
def boundary_payload():
    """Populated real tensors with a synthetic clock; never production evidence."""
    m,o,s=R.fresh('candidate',torch.device('cpu'),trim=False)
    state=E.initial_state()
    for i in range(7):
        x,y=R.tensors(batch(2,3,seed=817+i),torch.device('cpu'))
        row=R.step(m,o,s,x,y,i,amp=False,audit=i==0)
        if row['diagnostics']:state['last_health']=row['diagnostics']
    spec=dict(content_hash='a'*64,source_sha256='b'*64,inventory={'synthetic':True},
              runtime={'gpu':{'cuda_rng_state_bytes':None}})
    state.update(step=20000,successful_updates=20000,train_batches_consumed=20000,
                 phase='validation_pending',skip_window_start=20000)
    payload=S.snapshot(m,o,s,state,E.authority(spec))
    payload['optimizer']['step_counter']=20000%6
    for moment in payload['optimizer']['inner']['state'].values():moment['step']=20000
    for name in payload['model']:
        if name.endswith('num_batches_tracked'):payload['model'][name].fill_(20000)
    return payload,spec


@pytest.mark.parametrize('point',['before_payload','after_payload','before_pointer','after_pointer','after_reclaim'])
def test_training_engine_pending_validation_commit_and_first_tie_selection(boundary_payload,tmp_path,monkeypatch,point):
    payload,spec=deepcopy(boundary_payload);raw=batch(512,3,seed=719101,counts=[3]*512)
    fingerprint=batch_fingerprint(raw);description={k:{'synthetic_clock_fixture':True} for k in ('train','val')}
    class Loader:
        def __init__(self,split):self.generator=torch.Generator().manual_seed(101 if split=='train' else 202)
        def __iter__(self):
            torch.empty((),dtype=torch.int64).random_(generator=self.generator)
            while True:yield raw
    state=payload['state'];state['stream_descriptors']=description
    state['streams']={k:dict(consumed=20000 if k=='train' else 0,last_batch_sha256=fingerprint if k=='train' else None,
                            next_batch_sha256=fingerprint) for k in ('train','val')}
    payload['loader_generators']={}
    for split in ('train','val'):
        loader=Loader(split);next(iter(loader));payload['loader_generators'][split]=loader.generator.get_state()
    run=P.run_directory(tmp_path);store=CheckpointStore(run,spec['content_hash']);store.publish(payload)
    # Enforce that this is complete real Ranger/model/RNG serialization even
    # though its reporting clock is synthetic and grants no scientific credit.
    S.validate_payload(payload,R.fresh('candidate',torch.device('cpu'))[0],E.authority(spec))
    seen=[]
    def metric(model,iterator,device,events):
        assert events==1280000
        for _ in range(2500):next(iterator)
        model.eval();seen.append(2500)
        return dict(events=events,accuracy=.5,seconds=.01,metric_seconds=.001)
    class FaultingStore(CheckpointStore):
        def publish(self,row):
            def inject(event):
                if row['state']['validated_checks']==1 and event==point:raise RuntimeError('engine transaction crash '+point)
            self.event=inject
            return super().publish(row)
    monkeypatch.setattr(E,'CheckpointStore',FaultingStore)
    monkeypatch.setattr(E,'build_loader',lambda split,*a,**kw:(Loader(split),None))
    monkeypatch.setattr(E,'shutdown_loader',lambda _:None);monkeypatch.setattr(E,'descriptors',lambda _:description)
    monkeypatch.setattr(E,'validate',metric)
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:{'fixture':True})
    monkeypatch.setattr(R,'STOP',False);monkeypatch.setattr(R,'DEADLINE',float('inf'));monkeypatch.setattr(R,'ATTEMPT_LIMIT',20000)
    with pytest.raises(RuntimeError,match='engine transaction crash'):E.train(tmp_path,spec,torch.device('cpu'))
    committed=store.load();after_pointer=point in ('after_pointer','after_reclaim')
    assert seen==[2500] and committed['state']['validated_checks']==int(after_pointer)
    assert committed['state']['validation_batches_consumed']==2500*int(after_pointer)
    store.reclaim()
    assert (run/'selected/check_01.pt').exists()==after_pointer
    assert (run/'validation/check_01.json').exists()==after_pointer
    if after_pointer:
        assert committed['state']['best_check']==1
        # Exercise first-tie selection through the engine, without any new
        # optimizer exposure: move only the clearly tagged synthetic clock.
        row=deepcopy(committed);state=row['state'];state.update(step=40000,successful_updates=40000,train_batches_consumed=40000,
            phase='validation_pending',skip_window_start=40000)
        state['streams']['train']['consumed']=40000;row['optimizer']['step_counter']=40000%6
        for moment in row['optimizer']['inner']['state'].values():moment['step']=40000
        for name in row['model']:
            if name.endswith('num_batches_tracked'):row['model'][name].fill_(40000)
        store.publish(row);monkeypatch.setattr(E,'CheckpointStore',CheckpointStore);monkeypatch.setattr(R,'ATTEMPT_LIMIT',40000)
        with pytest.raises(SystemExit) as stopped:E.train(tmp_path,spec,torch.device('cpu'))
        assert stopped.value.code==75
        final=store.load();assert final['state']['validated_checks']==2 and final['state']['best_check']==1
        assert final['state']['validation_batches_consumed']==5000
        assert not (run/'selected/check_02.pt').exists()
