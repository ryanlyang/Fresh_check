from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from part_ev_reciprocal_refinement import runtime as R,restart as S,engine as E,protocol as P
from part_ev_reciprocal_refinement.fixtures import batch
from part_ev_reciprocal_refinement.model import build_model
from part_ev_reciprocal_refinement.streams import TrackedIterator

torch.set_num_threads(2)

@pytest.fixture
def populated():
    m,o,s=R.fresh('candidate',torch.device('cpu'),trim=False)
    state=E.initial_state()
    for i in range(7):
        v,y=R.tensors(batch(2,3,seed=817+i),torch.device('cpu'))
        result=R.step(m,o,s,v,y,i,amp=False,audit=i==0)
        state.update(step=i+1,successful_updates=i+1,train_batches_consumed=i+1)
        if result['diagnostics']:state['last_health']=result['diagnostics']
    return m,o,s,state,S.snapshot(m,o,s,state,{'probe':'local_complete_state'})

def test_populated_exact_restore_and_mutable_bn(populated):
    m,o,s,state,row=populated
    # Running statistics differ from construction; they are restored, not constants.
    n=build_model(trim=False);assert any(not torch.equal(v,dict(n.named_buffers())[k]) for k,v in m.named_buffers() if k.endswith('running_mean'))
    for p in m.parameters():p.data.add_(.1)
    S.restore(row,m,o,s,row['authority'])
    S.compare(row,S.snapshot(m,o,s,state,row['authority']),exact=True)
    assert o.step_counter==1
    assert len(row['optimizer']['inner']['param_groups'][0]['buffer'])==10

@pytest.mark.parametrize('kind',['dictionary_shape','threshold','step_missing','bn_count','rng','numpy','modes','slow','cache','groups','lr','cursor'])
def test_reject_corrupted_complete_state(populated,kind):
    m,o,s,state,original=populated;row=deepcopy(original)
    if kind=='dictionary_shape':row['model']['mod.macros.0.P']=torch.zeros(3,4)
    elif kind=='threshold':row['model']['mod.macros.0.t_raw'].fill_(float('nan'))
    elif kind=='step_missing':row['model'].pop('mod.macros.0.t_raw')
    elif kind=='bn_count':row['model']['mod.embed.input_bn.num_batches_tracked']+=1
    elif kind=='rng':row['rng']['torch']=torch.zeros(4,dtype=torch.uint8)
    elif kind=='numpy':row['rng']['numpy']=('MT19937',np.zeros(2,dtype=np.uint32),0,0,0.)
    elif kind=='modes':row['modes']['training'].pop(next(iter(row['modes']['training'])))
    elif kind=='slow':row['optimizer']['slow'].pop()
    elif kind=='cache':row['optimizer']['inner']['param_groups'][0].pop('buffer')
    elif kind=='groups':row['optimizer']['inner']['param_groups'].append(deepcopy(row['optimizer']['inner']['param_groups'][0]))
    elif kind=='lr':row['optimizer']['inner']['param_groups'][0]['lr']=.1
    else:row['state']['train_batches_consumed']-=1
    with pytest.raises((ValueError,RuntimeError,KeyError)):S.validate_payload(row,m,row['authority'])

def test_exact_serialization_distinct_from_bounded_trajectory(populated,tmp_path):
    from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
    m,o,s,state,row=populated;path=tmp_path/'state.pt';atomic_torch_save(row,path)
    S.compare(trusted_load(path),row,exact=True)
    changed=deepcopy(row);name=next(iter(changed['model']));changed['model'][name].flatten()[0]+=1e-6
    S.compare(changed['model'],row['model'])
    with pytest.raises(ValueError):S.compare(changed['model'],row['model'],exact=True)
    changed['state']['step']+=1
    with pytest.raises(ValueError):S.compare(changed['state'],row['state'])


@pytest.mark.parametrize('failure',['ENOSPC','EDQUOT'])
def test_partial_checkpoint_write_failure_preserves_last_generation(populated,tmp_path,monkeypatch,failure):
    import errno
    from part_ev_reciprocal_refinement.retention import CheckpointStore
    store=CheckpointStore(tmp_path,'fixture');payload=populated[-1]
    store.publish(payload);before=P.sha(store.pointer)
    note=tmp_path/'preserve.txt';note.write_text('unrelated')
    def partial_write(row,handle):
        handle.write(b'partial checkpoint bytes')
        raise OSError(getattr(errno,failure),failure)
    monkeypatch.setattr(torch,'save',partial_write)
    with pytest.raises(OSError) as error:store.publish(payload)
    assert error.value.errno==getattr(errno,failure)
    assert P.sha(store.pointer)==before and note.read_text()=='unrelated'
    S.compare(store.load(),payload,exact=True)
    assert len(list((tmp_path/'restart').glob('*.pt')))==1
    assert not list(tmp_path.rglob('*.tmp'))

def test_next_batch_and_private_cursor():
    source=lambda:iter(batch(2,3,seed=100+i) for i in range(5))
    a=TrackedIterator(source());next(a);next(a);w=a.witness()
    b=TrackedIterator(source());R.replay(b,2);b.verify(w)
    assert a.consumed==b.consumed==2
    assert a.witness()==b.witness()
    bad=dict(w,next_batch_sha256='f'*64)
    with pytest.raises(ValueError):b.verify(bad)
    assert a.witness()==w  # Peeking never counts another optimization exposure.


def test_independent_stop_marker_and_submission_environment(tmp_path,monkeypatch):
    from part_ev_reciprocal_refinement.submission import environment
    marker=tmp_path/'stop';marker.write_text('stop')
    monkeypatch.setattr(R,'STOP',False);monkeypatch.setattr(R,'DEADLINE',float('inf'))
    monkeypatch.delenv('EVRECIPROCALREFINEMENT_STOP_FILE',raising=False)
    monkeypatch.setenv('EVMEASUREMENTAXIAL_STOP_FILE',str(marker))
    assert R.stopped() is False
    monkeypatch.setenv('EVRECIPROCALREFINEMENT_STOP_FILE',str(marker))
    assert R.stopped() is True
    assert 'EVRECIPROCALREFINEMENT_STOP_FILE' not in environment(Path(__import__('sys').executable))

def test_native_lr_boundaries_and_rng_validation(populated):
    from part_ev_fullscale.protocol import learning_rate
    recipe=R.recipe()
    assert learning_rate(699999,recipe)==.001
    assert learning_rate(700000,recipe)==pytest.approx(.001*.01**(1/15))
    assert learning_rate(980000,recipe)==pytest.approx(1e-5)
    m,o,s,state,row=populated
    for attempts in (699999,700000,979999,980000,1000000):
        clone=deepcopy(row);clone['state'].update(step=attempts,train_batches_consumed=attempts,
            successful_updates=attempts,amp_skipped_steps=0,validated_checks=attempts//20000,
            validation_batches_consumed=(attempts//20000)*2500)
        clone['optimizer']['step_counter']=attempts%6
        group=clone['optimizer']['inner']['param_groups'][0];group['lr']=learning_rate(attempts-1,recipe)
        for value in clone['optimizer']['inner']['state'].values():value['step']=attempts
        for name in clone['model']:
            if name.endswith('num_batches_tracked'):clone['model'][name].fill_(attempts)
        S.validate_payload(clone,m,clone['authority'])
        if attempts==1000000:
            with pytest.raises(ValueError):learning_rate(attempts,recipe)
            continue
        group['lr']=learning_rate(attempts,recipe)
        if group['lr']!=learning_rate(attempts-1,recipe):
            with pytest.raises(ValueError,match='LR'):S.validate_payload(clone,m,clone['authority'])

def test_real_candidate_production_loop_stop_and_resume(monkeypatch,tmp_path):
    """Full model/Ranger/checkpoints, synthetic loaders, six real CPU updates."""
    output=tmp_path/'run';device=torch.device('cpu')
    native=R.fresh('candidate',device)[0]
    spec=dict(content_hash='a'*64,source_sha256='b'*64,runtime={'gpu':{'cuda_rng_state_bytes':None}},
              inventory={'synthetic':True},initial_parameter_sha256={'candidate':R.parameter_digest(native)})
    class Loader:
        def __init__(self,split):self.split=split;self.generator=torch.Generator().manual_seed(101 if split=='train' else 202)
        def __iter__(self):
            torch.empty((),dtype=torch.int64).random_(generator=self.generator)
            for i in range(100):
                raw=batch(512,3,seed=719101+i,counts=[3]*512)
                yield raw
    monkeypatch.setattr(E,'build_loader',lambda split,*a,**kw:(Loader(split),None))
    monkeypatch.setattr(E,'shutdown_loader',lambda _:None)
    monkeypatch.setattr(E,'descriptors',lambda inv:{'train':{'synthetic':True},'val':{'synthetic':True}})
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:{'fixture':True})
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(R,'STOP',False);monkeypatch.setattr(R,'DEADLINE',float('inf'))
    original_step=R.step
    def observed_step(*args,**kwargs):
        kwargs['audit']=True
        return original_step(*args,**kwargs)
    monkeypatch.setattr(R,'step',observed_step)
    monkeypatch.setattr(R,'ATTEMPT_LIMIT',3)
    with pytest.raises(SystemExit) as exit:E.train(output,spec,device)
    assert exit.value.code==75
    from part_ev_reciprocal_refinement.retention import CheckpointStore
    store=CheckpointStore(P.run_directory(output),spec['content_hash']);first=store.load()
    assert first['state']['step']==3
    assert len(first['loader_generators'])==2
    assert first['state']['streams']['train']['consumed']==3
    monkeypatch.setattr(R,'ATTEMPT_LIMIT',6)
    with pytest.raises(SystemExit) as exit:E.train(output,spec,device)
    assert exit.value.code==75
    result=store.load();assert result['state']['step']==result['state']['successful_updates']==6
    assert result['optimizer']['step_counter']==0
    assert result['state']['last_health']['blocks']
    assert int(result['model']['mod.embed.input_bn.num_batches_tracked'])==6
    assert len(list((store.root/'restart').glob('*.pt')))==2
    with pytest.raises(ValueError):E.audit_training(output,spec)

def test_populated_raw_health_checkpoint_has_bound_json_summary(populated,tmp_path):
    from part_ev_reciprocal_refinement.retention import CheckpointStore,state_summary
    m,o,s,state,payload=populated;store=CheckpointStore(tmp_path,'fixture')
    store.publish(payload);loaded=store.load();S.compare(loaded,payload,exact=True)
    index=P.checked(store.pointer);summary=index['latest']['state']['last_health']
    assert summary['schema']=='reciprocal_refinement_health_ref_v1' and summary['sha256']==health_identity(payload['state']['last_health'])
    assert index['latest']['state']==state_summary(payload['state'])
    index['latest']['state']['last_health']['sha256']='0'*64
    P.write(store.pointer,P.hashed({k:v for k,v in index.items() if k!='content_hash'}))
    with pytest.raises(ValueError,match='summary'):store.load()

def health_identity(row):
    from part_ev_reciprocal_refinement.health import identity
    return identity(row)

def test_fixed_ce_learning_and_four_complete_twelve_success_trajectories(tmp_path):
    from part_ev_reciprocal_refinement import verification as V,restart_probe,evidence
    model,opt,scaler,learning=V.learning(torch.device('cpu'),packet_root=tmp_path)
    assert learning['successful_updates']==16 and learning['final_loss']<=.99*learning['initial_loss']
    row=restart_probe.run(model,opt,scaler,torch.device('cpu'),tmp_path/'probes/restart',learning)
    evidence.validate_restart(row,{},tmp_path,None,{},actual=False)
    assert [r['trial'] for r in row['trials']]==['uninterrupted','repeat','disk','resumed']
    assert all(r['successes']==12 for r in row['trials'])
    assert len(list((tmp_path/'probes/states').glob('*.pt')))<=96
    assert not row['overflow_executed']  # Native CUDA overflow remains remote-only.

def test_populated_io_trials_retain_canonical_raw_proof_and_owned_storage(populated,tmp_path,monkeypatch):
    from part_ev_reciprocal_refinement.benchmark import checkpoint_trials
    from part_ev_reciprocal_refinement import packets
    model,opt,scaler,state,payload=populated
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:{})
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    directory=tmp_path/'probes/io';directory.mkdir(parents=True)
    note=directory/'preserve_user_note.txt';note.write_text('unrelated owned note')
    class Loader:generator=torch.Generator().manual_seed(101)
    ref=packets.save(tmp_path,'probes/math/io_health.pt',payload['state']['last_health'],limit=8*2**20)
    row=checkpoint_trials(model,opt,scaler,{'warmup_history':[],
        'attempts':[{'skipped':0} for _ in range(7)],'last_health_packet':ref},{'train':Loader(),'val':Loader()},tmp_path,torch.device('cpu'))
    assert len(row['samples'])==3 and note.read_text()=='unrelated owned note'
    for sample in row['samples']:
        raw=packets.load(tmp_path,sample['raw_state'])
        S.validate_payload(raw,build_model(trim=False),{'probe':'disposable_io'})
        assert raw['state']['step']==7
        assert raw['state']['last_health']['blocks']
    assert not (directory/'restart_index.json').exists() and not (directory/'weights.pt').exists()
    assert not list((directory/'restart').glob('*.pt'))
    assert P.proof_storage(tmp_path)['states']['files']==1
    from part_ev_reciprocal_refinement.evidence import validate_io
    training=dict(warmup_history=[],attempts=[{}]*7,last_health_packet=ref)
    validate_io(row,training,tmp_path)
    forged=deepcopy(row);raw=packets.load(tmp_path,row['samples'][0]['raw_state'])
    raw['state']['last_health']=None
    forged['samples'][0]['raw_state']=packets.save(tmp_path,'probes/missing_io_health.pt',raw,limit=64*2**20)
    with pytest.raises(ValueError,match='actual bounded health'):validate_io(forged,training,tmp_path)
    with pytest.raises(ValueError,match='all measured'):validate_io(row,dict(training,attempts=[{}]*8),tmp_path)
