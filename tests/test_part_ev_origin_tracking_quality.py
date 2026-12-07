"""Native preprocessing/repair instrumentation; synthetic inputs, no real data."""
from copy import deepcopy
import numpy as np
import awkward as ak
import pytest
from weaver.utils.data.config import DataConfig
from weaver.utils.data.preprocess import _build_new_variables
from part_ev_fullscale.data import DATA_CONFIG
from part_ev_origin_tracking import quality as Q,audit,protocol as P
from tests._origin_tracking_fixture import input_fixture,prepared_fixture


def table(events=2,particles=4):
    values={n:ak.from_regular(ak.Array(np.ones((events,particles),dtype=np.float32)),axis=1) for n in Q.RAW_FIELDS
            if n not in ('part_d0','part_dz')}
    for n in ('part_d0val','part_dzval'):values[n]=values[n]*.1
    for n in ('part_d0err','part_dzerr'):values[n]=values[n]*.1
    values['part_energy']=values['part_energy']*4
    for n in ('part_isNeutralHadron','part_isPhoton','part_isElectron','part_isMuon'):
        values[n]=values[n]*0
    values.update(jet_pt=np.ones(events,dtype=np.float32)*8,jet_energy=np.ones(events,dtype=np.float32)*16,
                  _label_=np.zeros(events,dtype=np.int64))
    return ak.Array(values)


def config():return DataConfig.load(str(DATA_CONFIG),load_observers=False)


def transformed(values):
    c=config()
    return _build_new_variables(values,{k:v for k,v in c.var_funcs.items() if k in Q.EXPRESSIONS})


def test_resolved_native_preprocessing_exactly_matches_declared_channels():
    assert Q.resolved_preprocessing(config())==Q.expected_preprocessing()


def test_observation_counts_real_rows_not_wrapped_padding_and_changes_nothing():
    from weaver.utils.dataset import _finalize_inputs
    t=transformed(table());copy=ak.copy(t)
    before=Q.before_repair(t)
    observed=_finalize_inputs(t,config());reference=_finalize_inputs(copy,config())
    stats=Q.after_finalize(observed)
    assert all(v==dict(values=8,nan=0,nonfinite=0) for v in before.values())
    assert stats['particles']==stats['eligible']==8 and stats['insufficient_support_jets']==0
    for k in observed:np.testing.assert_array_equal(observed[k],reference[k])


@pytest.mark.parametrize('name',['part_d0val','part_dzval','part_d0err','part_px','part_deta'])
def test_upstream_nan_is_visible_even_when_native_finalizer_repairs_it(name):
    from weaver.utils.dataset import _finalize_inputs
    raw=table();values=ak.to_numpy(raw[name]);values[0,0]=float('nan')
    raw=ak.with_field(raw,ak.from_regular(ak.Array(values),axis=1),name)
    t=transformed(raw);before=Q.before_repair(t);after=Q.after_finalize(_finalize_inputs(t,config()))
    assert before[name]['nan']==1 and before[name]['nonfinite']==1
    assert after['nonfinite_inputs']==0  # A final-tensor-only audit would miss this.


def test_saturation_and_error_endpoints_are_reported_not_recovered():
    from weaver.utils.dataset import _finalize_inputs
    raw=table()
    raw=ak.with_field(raw,raw['part_d0val']*1000,'part_d0val')
    raw=ak.with_field(raw,raw['part_d0err']*20,'part_d0err')
    raw=ak.with_field(raw,raw['part_dzerr']*0,'part_dzerr')
    row=Q.after_finalize(_finalize_inputs(transformed(raw),config()))
    assert row['one_errors']==row['zero_errors']==row['saturated_coordinates']==8
    assert row['eligible']==0 and row['insufficient_support_jets']==2


def test_complete_quality_and_math_can_pass_with_uncertified_producer():
    spec=prepared_fixture();row=audit.validate_prepared(spec['measurement_audit'],spec)
    assert row['passed'] and row['input_contract_passed'] and row['declared_model_oracles_passed']
    assert row['historical_delphes_tag'] is None and not row['dataset_geometry_certified']
    assert row['physical_provenance_unknowns'] and not row['authorizes_training']


@pytest.mark.parametrize('fault',['repair','direction','missing_fetch','missing_field','missing_count',
    'counter_lie','wrong_split','wrong_file','wrong_preprocessing','unrestored','unknowns_erased',
    'invented_tag','math_missing','math_failed','math_gradient'])
def test_saved_pass_flags_do_not_override_required_evidence(fault):
    spec=prepared_fixture();row=spec['measurement_audit'];q=row['input_quality']
    if fault=='repair':q['fetches'][0]['before_repair']['part_d0']['nan']=1
    if fault=='direction':q['fetches'][0]['before_repair']['part_px']['nonfinite']=1
    if fault=='missing_fetch':q['fetches'].pop()
    if fault=='missing_field':q['fetches'][0]['before_repair'].pop('part_px')
    if fault=='missing_count':q['fetches'][0]['processed'].pop('eligible')
    if fault=='counter_lie':q['fetches'][0]['processed']['eligible']=30001
    if fault=='wrong_split':q['split']='test'
    if fault=='wrong_file':q['files'][0]['sha256']='0'*64
    if fault=='wrong_preprocessing':q['preprocessing']['inputs']['pf_features'].reverse()
    if fault=='unrestored':q['observer_restored']=False
    if fault=='unknowns_erased':row['physical_provenance_unknowns']=[]
    if fault=='invented_tag':row['historical_delphes_tag']='3.4.3pre12'
    if fault=='math_missing':spec.pop('cpu_math')
    if fault=='math_failed':spec['cpu_math']['independent_helix_roots']=False
    if fault=='math_gradient':spec['cpu_math']['maximum_gradient_error']=float('nan')
    with pytest.raises((ValueError,KeyError)):audit.validate_prepared(row,spec)


def test_native_loader_observer_is_bounded_restored_and_does_not_append_inputs(monkeypatch):
    import weaver.utils.dataset as native
    from part_ev_fullscale import data
    original=native._finalize_inputs;q,inventory,contents,yaml=input_fixture()
    cfg=config();seen=[]
    class Loader:
        def __iter__(self):
            for _ in range(2):
                t=transformed(table(10000,3))
                seen.append(native._finalize_inputs(t,cfg))
            yield ({},{},{})
    def loader(split,selected,batch,**kwargs):
        assert split=='train' and set(selected['splits'])=={'train'} and batch==512 and kwargs['workers']==0
        return Loader(),cfg
    monkeypatch.setattr(data,'build_loader',loader)
    monkeypatch.setattr(data,'shutdown_loader',lambda *a:None)
    row=Q.run(inventory,contents,yaml);Q.validate(row,inventory,contents,yaml)
    assert native._finalize_inputs is original and len(seen)==2
    assert all({k for k in out if k.startswith('_pf_')}=={'_pf_points','_pf_features','_pf_vectors','_pf_mask'} for out in seen)
    assert sum(f['processed']['events'] for f in row['fetches'])==20000


def test_observer_restored_on_loader_failure(monkeypatch):
    import weaver.utils.dataset as native
    from part_ev_fullscale import data
    original=native._finalize_inputs
    q,inventory,contents,yaml=input_fixture()
    monkeypatch.setattr(data,'build_loader',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('read failure')))
    with pytest.raises(RuntimeError,match='read failure'):Q.run(inventory,contents,yaml)
    assert native._finalize_inputs is original


def test_caller_cannot_pass_empty_quality_using_an_edited_boolean():
    spec=prepared_fixture();spec['measurement_audit']['input_quality']={'passed':True}
    with pytest.raises(ValueError):audit.validate_prepared(spec['measurement_audit'],spec)


@pytest.fixture
def native_root_fixture(tmp_path):
    """Temporary synthetic ROOT fixtures, not JetClass data or GPU evidence."""
    import uproot
    from tests._origin_tracking_fixture import LABELS
    source=table(100000,3);rows=[]
    for i,name in enumerate(LABELS):
        path=tmp_path/(name+'_000.root')
        columns={n:source[n] for n in source.fields if not n.startswith('_')}
        for j,label in enumerate(('QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl')):
            columns['label_'+label]=np.full(100000,int(i==j),dtype=np.int32)
        schema={n:str(ak.type(v).content) if isinstance(v,ak.Array) else v.dtype for n,v in columns.items()}
        with uproot.recreate(path) as output:output.mktree('tree',schema).extend(columns)
        st=path.stat();rows.append(dict(name=path.name,path=str(path),size_bytes=st.st_size,
                                       mtime_ns=st.st_mtime_ns,num_entries=100000))
    inventory=dict(splits={'train':dict(files=rows),'val':dict(files=[])})
    contents={r['path']:P.sha(r['path']) for r in rows};yaml=P.sha(DATA_CONFIG)
    return inventory,contents,yaml


def test_actual_native_root_loader_fetches_exact_bounded_sample(native_root_fixture):
    import weaver.utils.dataset as native
    original=native._finalize_inputs;inventory,contents,yaml=native_root_fixture
    result=Q.run(inventory,contents,yaml);Q.validate(result,inventory,contents,yaml)
    assert native._finalize_inputs is original
    assert [f['processed']['events'] for f in result['fetches']]==[10000,10000]
    assert all(f['processed']['eligible']==30000 for f in result['fetches'])


def test_actual_cpu_prepare_publishes_and_reloads_hashed_audit(native_root_fixture,monkeypatch,tmp_path):
    """Real model/math/native-ROOT preparation; host/CUDA ENVIRONMENT is unit-only."""
    from part_ev_fullscale import data
    from part_ev_origin_tracking.config import PLATFORM
    inventory,contents,yaml=native_root_fixture
    environment=dict(torch_cuda='UNIT_ENVIRONMENT_NOT_GPU_EVIDENCE')
    launch=dict(content_hash='a'*64,source_sha256='b'*64,measurement_contract_sha256=audit.CONTRACT_SHA256,
                environment=environment,data='unit_fixture_only',resources=PLATFORM)
    root=tmp_path/'prepared';root.mkdir()
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'runtime_environment',lambda:environment)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(data,'inspect_dataset',lambda *a,**kw:deepcopy(inventory))
    prepared=P.prepare(root)
    assert P.load(root)==prepared  # Actual file stats/YAML/hash/counter/math checks, not mocked.
    assert prepared['measurement_audit']['passed'] and not prepared['authorizes_training']
    assert prepared['measurement_audit']['historical_delphes_tag'] is None
    assert prepared['measurement_audit']['dataset_geometry_certified'] is False
    assert P.sha(root/'measurement_audit.json')==prepared['measurement_audit_sha256']
    assert prepared['parameters']['tracking']==2365872
    assert prepared['initial_parameter_sha256']['tracking']
