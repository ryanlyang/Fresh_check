import copy
import pytest
import torch
from part_ev_latent_forest import runtime as R,restart as S,protocol as P
from part_ev_latent_forest.engine import initial_state
from part_ev_latent_forest.retention import CheckpointStore
from part_ev_latent_forest.verification import learning

torch.set_num_threads(2)

@pytest.mark.parametrize('name',['identity','diagonal','joint_indices','joint_weights'])
def test_fixed_forest_buffers_cannot_be_replaced_in_restart_or_selected_weights(name):
    from part_ev_latent_forest.engine import load_selected
    model,opt,scaler=R.fresh('forest',torch.device('cpu'),trim=False)
    row=S.snapshot(model,opt,scaler,initial_state(),{'probe':'fixed_buffers'})
    key='mod.latent_forest.'+name;bad=copy.deepcopy(row)
    value=bad['model'][key]
    if value.dtype==torch.bool:value.view(-1)[0]=~value.view(-1)[0]
    else:value.view(-1)[0]+=1
    with pytest.raises(ValueError,match='Fixed forest'):S.restore(bad,model,opt,scaler,{'probe':'fixed_buffers'})
    with pytest.raises(ValueError,match='fixed forest'):load_selected(model,bad['model'])
    model.mod.latent_forest.validate_buffers()

def test_populated_complete_ranger_roundtrip_and_seven_update_trajectory(tmp_path):
    model,opt,scaler,evidence=learning(torch.device('cpu'))
    assert evidence['successful_updates']==16
    result=S.probe(model,opt,scaler,torch.device('cpu'),tmp_path)
    assert result['passed'] and result['health_compared'] and len(result['trials'])==4 and result['updates']==7
    assert all(len(t['health']['gradients'])==308 for t in result['trials'])


def test_populated_restart_retains_real_skipped_learning_attempts(tmp_path):
    model,opt,_=R.fresh('forest',torch.device('cpu'),trim=False)
    scaler=torch.amp.GradScaler('cpu',enabled=True);xs,y=R.tensors(R.fixed_batch(10,3),torch.device('cpu'))
    history=[R.step(model,opt,scaler,xs,y,i,amp=False,inject_overflow=i==1) for i in range(17)]
    assert sum(row['skipped'] for row in history)==1
    learned=dict(attempts=17,successful_updates=16,history=history)
    row=S.probe(model,opt,scaler,torch.device('cpu'),tmp_path,learning=learned)
    assert (row['initial_attempt'],row['initial_successful_updates'],row['initial_skipped'])==(17,16,1)
    for trial in row['trials']:
        assert [r['attempt'] for r in trial['updates']]==list(range(18,25))
        assert [r['lookahead'] for r in trial['updates']]==[(17+i)%6 for i in range(7)]

def test_missing_optimizer_modes_and_inventory_fail_closed():
    model,opt,scaler=R.fresh('forest',torch.device('cpu'),trim=False)
    state=initial_state();authority={'probe':'unit'}
    row=S.snapshot(model,opt,scaler,state,authority)
    for alter in ('slow','inventory','modes','cursor'):
        bad=copy.deepcopy(row)
        if alter=='slow':bad['optimizer']['slow'].pop()
        if alter=='inventory':bad['inventory'].pop()
        if alter=='modes':bad['modes']['training'].pop(next(iter(bad['modes']['training'])))
        if alter=='cursor':bad['state']['train_batches_consumed']=1
        with pytest.raises(ValueError):S.restore(bad,model,opt,scaler,authority)


def test_cuda_scaler_shape_authority_requires_all_growth_state_without_claiming_gpu_execution():
    model,opt,scaler=R.fresh('forest',torch.device('cpu'),trim=False)
    row=S.snapshot(model,opt,scaler,initial_state(),{'probe':'metadata'})
    row['rng']['cuda']=[torch.zeros(16,dtype=torch.uint8)]
    row['scaler']=torch.amp.GradScaler('cpu',enabled=True).state_dict()
    assert S.validate_payload(row,model,{'probe':'metadata'},cuda_bytes=16)
    del row['scaler']['_growth_tracker']
    with pytest.raises(ValueError,match='GradScaler'):S.validate_payload(row,model,{'probe':'metadata'},cuda_bytes=16)

def fake_payload(step=0,checks=0):
    state=initial_state();state.update(step=step,validated_checks=checks)
    return dict(model={'value':torch.tensor(float(step))},state=state)

def test_two_generations_and_orphan_validation_reconciliation(tmp_path):
    store=CheckpointStore(tmp_path,'campaign')
    store.publish(fake_payload(1));store.publish(fake_payload(2));store.publish(fake_payload(3))
    assert len(list((tmp_path/'restart').glob('*.pt')))==2
    P.write(tmp_path/'validation/check_01.json',{'uncommitted':True})
    (tmp_path/'selected').mkdir()
    torch.save({},tmp_path/'selected/check_01.pt')
    store.reclaim()
    assert not (tmp_path/'validation/check_01.json').exists()
    assert not (tmp_path/'selected/check_01.pt').exists()
    assert store.load()['state']['step']==3

@pytest.mark.parametrize('point',['before_payload','after_payload','before_pointer','after_pointer','after_reclaim'])
def test_crash_publication_keeps_authoritative_generation(tmp_path,point):
    store=CheckpointStore(tmp_path,'campaign');store.publish(fake_payload(1))
    def fault(label):
        if label==point:raise RuntimeError('power loss')
    store.event=fault
    with pytest.raises(RuntimeError,match='power loss'):store.publish(fake_payload(2))
    store.event=lambda _:None
    expected=2 if point in ('after_pointer','after_reclaim') else 1
    assert store.load()['state']['step']==expected
    store.reclaim();store.publish(fake_payload(3))
    assert store.load()['state']['step']==3
    assert len(list((tmp_path/'restart').glob('*.pt')))<=2

def test_selected_references_are_retained_for_both_generations(tmp_path):
    store=CheckpointStore(tmp_path,'campaign')
    def selected(step,check):
        (tmp_path/'selected').mkdir(exist_ok=True);(tmp_path/'validation').mkdir(exist_ok=True)
        file=f'selected/check_{check:02d}.pt';torch.save({'value':step},tmp_path/file)
        for i in range(1,check+1):
            path=tmp_path/f'validation/check_{i:02d}.json'
            if not path.exists():P.write(path,{'check':i})
        payload=fake_payload(step,check);payload['state'].update(best_file=file,best_checkpoint_sha256=P.sha(tmp_path/file),
            checks=[dict(file=f'validation/check_{i:02d}.json',sha256=P.sha(tmp_path/f'validation/check_{i:02d}.json')) for i in range(1,check+1)])
        return payload
    store.publish(selected(1,1));store.publish(selected(2,2))
    assert (tmp_path/'selected/check_01.pt').exists()
    store.publish(selected(3,3));assert not (tmp_path/'selected/check_01.pt').exists()
    assert (tmp_path/'selected/check_02.pt').exists()
    assert (tmp_path/'selected/check_03.pt').exists()

def test_corrupt_latest_requires_explicit_previous_fallback(tmp_path):
    store=CheckpointStore(tmp_path,'campaign');store.publish(fake_payload(1));store.publish(fake_payload(2))
    latest=tmp_path/store.index()['latest']['file'];latest.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='explicit audited'):store.load()
    with pytest.raises(ValueError,match='Reviewed'):store.select_previous()
    assert store.select_previous(reviewed=True)['state']['step']==1
    assert store.load()['state']['step']==1


def test_missing_latest_selection_does_not_hide_explicit_valid_previous(tmp_path):
    store=CheckpointStore(tmp_path,'campaign');store.publish(fake_payload(1))
    (tmp_path/'selected').mkdir();selected=tmp_path/'selected/check_01.pt';torch.save({},selected)
    row=fake_payload(2);row['state'].update(best_file='selected/check_01.pt',best_checkpoint_sha256=P.sha(selected))
    store.publish(row);selected.unlink()
    with pytest.raises(FileNotFoundError):store.load()
    assert store.select_previous(reviewed=True)['state']['step']==1


def test_hard_kill_temporaries_reclaimed_only_in_known_writer_namespace(tmp_path):
    store=CheckpointStore(tmp_path,'campaign');store.publish(fake_payload(1))
    paths=['restart/state_00000002.pt.abcdefgh.tmp','selected/check_01.pt.abcdefgh.tmp',
           'validation/check_01.json.abcdefgh.tmp','restart_index.json.abcdefgh.tmp']
    for name in paths:
        path=tmp_path/name;path.parent.mkdir(exist_ok=True);path.write_bytes(b'incomplete owned write')
    notes=tmp_path/'restart/user-notes.tmp';notes.write_bytes(b'user owned')
    future=tmp_path/'restart/state_99999999.pt.abcdefgh.tmp';future.write_bytes(b'unknown generation')
    store.reclaim()
    assert not any((tmp_path/name).exists() for name in paths)
    assert notes.read_bytes()==b'user owned' and future.exists()
    assert store.load()['state']['step']==1


@pytest.mark.parametrize('failure',['payload_disk_full','pointer_permission'])
def test_io_failure_preserves_authoritative_generation_and_unrelated_files(tmp_path,monkeypatch,failure):
    import part_ev_fullscale.checkpoint as checkpoint
    store=CheckpointStore(tmp_path,'campaign');store.publish(fake_payload(1))
    notes=tmp_path/'user-notes.txt';notes.write_text('preserve')
    with monkeypatch.context() as patch:
        if failure=='payload_disk_full':
            def fail(*a,**kw):raise OSError('disk full fixture')
            patch.setattr(checkpoint,'atomic_torch_save',fail)
        else:
            original=P.write
            def fail(path,row):
                if path==store.pointer:raise PermissionError('pointer permission fixture')
                return original(path,row)
            patch.setattr(P,'write',fail)
        with pytest.raises(OSError):store.publish(fake_payload(2))
    assert store.load()['state']['step']==1 and notes.read_text()=='preserve'
    store.reclaim();store.publish(fake_payload(2))
    assert store.load()['state']['step']==2


@pytest.mark.parametrize('relative',['../escape','/absolute','restart/../../escape','restart\\bad.pt'])
def test_noncanonical_output_paths_are_rejected(tmp_path,relative):
    with pytest.raises(ValueError):P.owned(tmp_path,relative)
