"""CPU/controller and temporary synthetic ROOT tests; GH200 gates stay pending."""
from copy import deepcopy
import numpy as np
import awkward as ak
import pytest
import torch
import uproot
from part_ev_latent_forest import benchmark as B,protocol as P,runtime as R,evidence as E
from part_ev_latent_forest.model import build_model
from part_ev_latent_forest.config import recipe
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_fullscale.data import build_loader,shutdown_loader,CLASSES
from part_ev_screen.data import batch_fingerprint

torch.set_num_threads(2)


def test_actual_transaction_and_controller_probes_are_substantive(tmp_path,monkeypatch):
    transactions=B.transaction_probe(tmp_path)
    assert len(transactions['completion_rejections'])==6 and len(transactions['evaluation_rejections'])==3
    assert len(transactions['validation_crash_points'])==5
    monkeypatch.setattr(P,'verify_snapshot',lambda *a:'a'*64)
    controller=B.submission_probe(tmp_path)
    assert set(controller['cases'])=={'initial_dispatch_dependency','duplicate_rejected','unknown_intent_no_retry'}
    assert 'not_hardware' in controller['fixture']


def test_io_aggregation_uses_actual_worst_trials(monkeypatch):
    rows=[dict(passed=True,restart_seconds=x,load_seconds=4-x,weights_seconds=x/2,
               weights_load_seconds=4-x/2,restart_bytes=x*100,weights_bytes=400-x*10) for x in (1,2,3)]
    iterator=iter(deepcopy(rows));monkeypatch.setattr(B,'checkpoint_probe',lambda *a:next(iterator))
    result=B.checkpoint_trials()
    assert result['samples']==rows
    for key in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds','restart_bytes','weights_bytes'):
        assert result[key]==max(r[key] for r in rows)


def test_stress_inputs_are_full_shape_and_cover_extreme_multiplicities():
    raw=B.stress_batch('mixed_multiplicity')
    assert set(raw[0]['pf_mask'].sum(-1).flatten().tolist())=={1,2,17,65,97,128}
    assert raw[0]['pf_vectors'].shape==(512,4,128)
    seam=B.stress_batch('duplicate_geometry')[0]
    assert torch.isfinite(seam['pf_vectors']).all() and (seam['pf_vectors'][:,3]>=0).all()
    assert (seam['pf_features'][:,15:17]==seam['pf_features'][:,15:17,:1]).all()


@pytest.fixture(scope='module')
def synthetic_root(tmp_path_factory):
    root=tmp_path_factory.mktemp('latent_forest_generated_root');records=[];events=10000
    fields=('part_px','part_py','part_pz','part_energy','part_deta','part_dphi','part_charge',
        'part_isChargedHadron','part_isNeutralHadron','part_isPhoton','part_isElectron','part_isMuon',
        'part_d0val','part_dzval','part_d0err','part_dzerr')
    class_names=('QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl')
    for i,label in enumerate(CLASSES):
        for shard in range(2):
            values={n:ak.from_regular(ak.Array(np.ones((events,3),dtype=np.float32)),axis=1) for n in fields}
            values['part_energy']=values['part_energy']*4
            values['part_deta']=ak.from_regular(ak.Array(np.broadcast_to(
                np.linspace(-.3,.3,events,dtype=np.float32)[:,None],(events,3)).copy()),axis=1)
            values['part_dphi']=values['part_dphi']*.2
            for name in ('part_isNeutralHadron','part_isPhoton','part_isElectron','part_isMuon'):values[name]=values[name]*0
            values.update(jet_pt=np.full(events,8.,np.float32),jet_energy=np.full(events,16.,np.float32))
            values.update({'label_'+name:np.full(events,int(i==j),np.int32) for j,name in enumerate(class_names)})
            path=root/f'{label}_{shard:03d}.root'
            schema={n:str(ak.type(v).content) if isinstance(v,ak.Array) else v.dtype for n,v in values.items()}
            with uproot.recreate(path) as dest:dest.mktree('tree',schema).extend(values)
            st=path.stat();records.append(dict(name=path.name,path=str(path),num_entries=events,size_bytes=st.st_size,mtime_ns=st.st_mtime_ns))
    return dict(splits={'train':dict(files=records),'val':dict(files=records[:2])})


def test_actual_generated_root_private_loader_replay_and_input_quality(synthetic_root):
    from part_ev_latent_forest.quality import audit
    row=audit(synthetic_root);assert row['events']==10240 and len(row['feature_min'])==17
    for split in ('train','val'):
        loader,_=build_loader(split,synthetic_root,512,workers=2,seed=101)
        try:
            stream=iter(loader);hashes=[batch_fingerprint(next(stream)) for _ in range(3)]
            generator=loader.generator.get_state().clone()
        finally:shutdown_loader(loader)
        assert len(set(hashes))==3
        loader,_=build_loader(split,synthetic_root,512,workers=2,seed=101)
        try:
            stream=iter(loader);R.replay(stream,2)
            assert batch_fingerprint(next(stream))==hashes[-1]
            assert torch.equal(loader.generator.get_state(),generator)
        finally:shutdown_loader(loader)


def test_generated_root_model_continuation_across_actual_two_worker_streams(synthetic_root,tmp_path,monkeypatch):
    # Bounded CPU protocol fixture: real ROOT/private-generator replay plus
    # complete Ranger/RNG continuation, not a full-model/GH200 numerical proof.
    from weaver.nn.model.ParticleTransformer import SequenceTrimmer
    class ProtocolFixture(torch.nn.Module):
        def __init__(self):
            super().__init__();self.mod=torch.nn.Module();self.mod.use_amp=False
            self.mod.trimmer=SequenceTrimmer(enabled=True);self.mod.map=torch.nn.Linear(17,10);self.mod.dropout=torch.nn.Dropout(.1)
        def forward(self,points,features,vectors,mask):
            features,vectors,mask,_=self.mod.trimmer(features,vectors,mask,None)
            pooled=(features*mask).sum(-1)/mask.sum(-1)
            return self.mod.map(self.mod.dropout(pooled))
    def reduced(arm,device,**kw):
        R.seed_everything(101);model=ProtocolFixture().to(device)
        return model,build_optimizer(model,recipe()),torch.amp.GradScaler('cpu',enabled=False)
    monkeypatch.setattr(R,'fresh',reduced)
    row=B.stream_model_probe(dict(inventory=synthetic_root),torch.device('cpu'),tmp_path,audit_health=False)
    assert row['validation_boundary'] and row['validation_batches']==1 and row['exact_restore']
    assert row['first_input_sha256']==row['reference_input_sha256']
    assert row.get('max_tolerance_ratio',0)<=1
    assert row['health_compared'] is False  # This CPU probe does not claim a GH200 health proof.


def test_full_five_million_synthetic_metric_stress_in_fresh_cpu_process():
    row=B.metric_probe()
    assert row['events']==5000000 and row['isolated_cpu_process'] and row['seconds']>0
    assert row['fixture']=='synthetic_logits_only_no_independent_test_access'
