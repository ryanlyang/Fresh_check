"""Native vector audit uses temporary synthetic fixtures, not real JetClass."""
from copy import deepcopy
import numpy as np
import awkward as ak
import pytest
from weaver.utils.data.config import DataConfig
from weaver.utils.data.preprocess import _build_new_variables
from part_ev_fullscale.data import DATA_CONFIG
from part_ev_covariance import quality as Q,protocol as P

LABELS=('HToBB','HToCC','HToGG','HToWW2Q1L','HToWW4Q','TTBar','TTBarLep','WToQQ','ZToQQ','ZJetsToNuNu')


def raw(events=2,particles=3):
    names=['part_px','part_py','part_pz','part_energy','part_deta','part_dphi','part_charge',
           'part_isChargedHadron','part_isNeutralHadron','part_isPhoton','part_isElectron','part_isMuon',
           'part_d0val','part_dzval','part_d0err','part_dzerr']
    result={n:ak.from_regular(ak.Array(np.ones((events,particles),dtype=np.float32)),axis=1) for n in names}
    result['part_energy']=result['part_energy']*4
    for n in ('part_isNeutralHadron','part_isPhoton','part_isElectron','part_isMuon'):result[n]=result[n]*0
    result.update(jet_pt=np.full(events,8.,dtype=np.float32),jet_energy=np.full(events,16.,dtype=np.float32),
                  _label_=np.zeros(events,dtype=np.int64))
    return ak.Array(result)


def config():return DataConfig.load(str(DATA_CONFIG),load_observers=False)


def transformed(table):
    c=config();return _build_new_variables(table,{k:v for k,v in c.var_funcs.items() if k in Q.EXPRESSIONS})


def test_native_preprocessing_and_observation_do_not_change_inputs():
    from weaver.utils.dataset import _finalize_inputs
    assert Q.resolved_preprocessing(config())==Q.expected_preprocessing()
    table=transformed(raw());reference=ak.copy(table);before=Q.before_repair(table)
    out=_finalize_inputs(table,config());expected=_finalize_inputs(reference,config())
    stats=Q.after_finalize(out)
    assert stats['events']==2 and stats['particles']==6 and stats['wrapped_padding_rows']==250
    assert all(v==dict(values=6,nan=0,nonfinite=0) for v in before.values())
    for k in out:np.testing.assert_array_equal(out[k],expected[k])


@pytest.mark.parametrize('name',Q.RAW_FIELDS)
def test_upstream_vector_nans_are_seen_before_native_repair(name):
    from weaver.utils.dataset import _finalize_inputs
    table=raw();a=ak.to_numpy(table[name]);a[0,0]=float('nan')
    table=ak.with_field(table,ak.from_regular(ak.Array(a),axis=1),name)
    table=transformed(table);before=Q.before_repair(table)
    stats=Q.after_finalize(_finalize_inputs(table,config()))
    assert before[name]['nan']==1 and stats['nonfinite_inputs']==0


def test_observer_is_restored_on_failure(monkeypatch):
    import weaver.utils.dataset as native
    from part_ev_fullscale import data
    from tests._covariance_fixture import input_fixture
    q,inv,contents,yaml=input_fixture();old=native._finalize_inputs
    monkeypatch.setattr(data,'build_loader',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('read failure')))
    with pytest.raises(RuntimeError):Q.run(inv,contents,yaml)
    assert native._finalize_inputs is old


@pytest.fixture
def root_data(tmp_path):
    import uproot
    source=raw(100000);rows=[]
    for i,label in enumerate(LABELS):
        path=tmp_path/(label+'_000.root')
        values={n:source[n] for n in source.fields if not n.startswith('_')}
        for j,name in enumerate(('QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl')):
            values['label_'+name]=np.full(100000,int(i==j),dtype=np.int32)
        schema={n:str(ak.type(v).content) if isinstance(v,ak.Array) else v.dtype for n,v in values.items()}
        with uproot.recreate(path) as out:out.mktree('tree',schema).extend(values)
        st=path.stat();rows.append(dict(path=str(path),name=path.name,num_entries=100000,size_bytes=st.st_size,mtime_ns=st.st_mtime_ns))
    inv=dict(splits={'train':dict(files=rows),'val':dict(files=[])})
    return inv,{r['path']:P.sha(r['path']) for r in rows},P.sha(DATA_CONFIG)


def test_actual_native_root_audit_is_bounded_and_unchanged(root_data):
    import weaver.utils.dataset as native
    inv,contents,yaml=root_data;old=native._finalize_inputs
    q=Q.run(inv,contents,yaml);Q.validate(q,inv,contents,yaml)
    assert native._finalize_inputs is old
    assert [r['processed']['events'] for r in q['fetches']]==[10000,10000]


def test_real_cpu_preparation_model_oracles_and_hashed_reload(root_data,monkeypatch,tmp_path):
    from part_ev_fullscale import data
    inv,contents,yaml=root_data;env=dict(torch_cuda='UNIT_ENVIRONMENT_NOT_GPU_EVIDENCE')
    launch=dict(content_hash='a'*64,source_sha256='b'*64,environment=env,data='synthetic_only')
    out=tmp_path/'prepared';out.mkdir()
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'runtime_environment',lambda:env)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(data,'inspect_dataset',lambda *a,**kw:deepcopy(inv))
    spec=P.prepare(out)
    assert P.load(out)==spec and not spec['authorizes_training']
    assert spec['parameters']['covariance']==2450769 and spec['cpu_math']['passed']
