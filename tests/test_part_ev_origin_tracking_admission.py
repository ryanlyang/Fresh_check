"""Real controller validation/dispatch over explicitly synthetic unit records.

No GPU, real JetClass, Slurm or learned performance is claimed by these tests.
Only Slurm, host and external file checks are replaced; admission arithmetic,
prepared audits, payload hashes and the production controller execute for real.
"""
from copy import deepcopy
from types import SimpleNamespace
import sys
import pytest
from part_ev_origin_tracking import audit,protocol as P,evidence as E,submission as S
from scripts import run_part_ev_origin_tracking as DRIVER
from tests._origin_tracking_fixture import complete_admission_fixture


@pytest.fixture(scope='module')
def base():return complete_admission_fixture()


def seal(row):return P.hashed({k:v for k,v in row.items() if k!='content_hash'})


def test_complete_raw_evidence_admits_with_unknown_producer_without_waiver(base):
    row,spec,launch=deepcopy(base);result=E.summarize(row,spec,launch)
    assert result['passed'],result['failures']
    assert not result['authorizes_training']  # Authority is issued by the dispatch controller.
    assert result['historical_delphes_tag'] is None and not result['dataset_geometry_certified']
    assert result['physical_provenance_unknowns'] and result['recommendation']['train_hours']>0


@pytest.mark.parametrize('missing',sorted(E.CHECKS))
def test_every_missing_benchmark_family_still_blocks(base,missing):
    row,spec,launch=deepcopy(base);row['checks'].pop(missing)
    result=E.summarize(seal(row),spec,launch)
    assert not result['passed'] and result['failures'] and result['recommendation'] is None


@pytest.mark.parametrize('fault',['input_repair','unverified_input','unknowns_erased','math_error',
    'contract_changed','audit_unbound','raw_hash','wrong_gpu','backward_missing','restart_inexact',
    'cursor_wrong','memory_growth','runtime_over_budget','host_oom','missing_amp_precision',
    'serialization_oversize','timing_incomplete','wrong_success_schedule','claimed_geometry'])
def test_no_substantive_admission_gate_removed_by_provenance_revision(base,fault):
    row,spec,launch=deepcopy(base)
    if fault=='input_repair':spec['measurement_audit']['input_quality']['fetches'][0]['before_repair']['part_d0']['nan']=1
    if fault=='unverified_input':spec['measurement_audit']={'passed':True}
    if fault=='unknowns_erased':spec['measurement_audit']['physical_provenance_unknowns']=[]
    if fault=='math_error':spec['cpu_math']['maximum_gradient_error']=1.
    if fault=='contract_changed':launch['measurement_contract_sha256']='0'*64
    if fault=='audit_unbound':row['measurement_audit_sha256']='0'*64
    if fault=='raw_hash':row['content_hash']='0'*64
    if fault=='wrong_gpu':row['runtime']['gpu']['name']='A100'
    if fault=='backward_missing':row['checks']['active_amp']['active_parameters'].pop()
    if fault=='restart_inexact':row['checks']['restart']['trials'][2]['exact_restore']=False
    if fault=='cursor_wrong':row['checks']['stream_replay']['model_continuation']['first_input_sha256']='0'*64
    if fault=='memory_growth':row['models']['tracking']['memory']['settled_live_allocated'][-1]+=128*2**20
    if fault=='runtime_over_budget':launch['max_train_hours']=1
    if fault=='host_oom':row['models']['tracking']['memory']['host']['memory.events']={'oom_kill':1}
    if fault=='missing_amp_precision':row['models']['tracking']['training']['precision']['sensitive'].pop('fits')
    if fault=='serialization_oversize':row['models']['tracking']['io']['restart_bytes']=10**12
    if fault=='timing_incomplete':row['models']['tracking']['training']['attempts'].pop()
    if fault=='wrong_success_schedule':row['models']['tracking']['training']['attempts'][0]['lookahead']=5
    if fault=='claimed_geometry':row['measurement_contract']['dataset_geometry_certified']=True
    result=E.summarize(row if fault=='raw_hash' else seal(row),spec,launch)
    assert not result['passed'] and result['failures'] and not result['authorizes_training']


@pytest.fixture
def saved(base,monkeypatch,tmp_path):
    raw,spec,launch=deepcopy(base)
    P.write(tmp_path/'input_quality.json',P.hashed(spec['measurement_audit']['input_quality']))
    P.write(tmp_path/'measurement_audit.json',P.hashed(spec['measurement_audit']))
    spec['measurement_audit_sha256']=P.sha(tmp_path/'measurement_audit.json');spec=seal(spec)
    raw.update(campaign_sha256=spec['content_hash'],measurement_audit_sha256=spec['measurement_audit_sha256'])
    P.write(tmp_path/'campaign.json',spec);P.write(tmp_path/'benchmark.json',seal(raw))
    launch.update(output=str(tmp_path),auto_production=True,resources=raw['runtime']['resources'],
                  python=sys.executable,account='unit_account')
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'runtime_environment',lambda:spec['environment'])
    monkeypatch.setattr(P,'verify_data',lambda *a,**kw:None)  # Synthetic manifest, not real JetClass.
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    calls=[]
    def sbatch(argv,**kw):
        assert argv[0]=='sbatch';calls.append(argv);return str(501+len(calls))
    monkeypatch.setattr(S,'command',sbatch)
    return tmp_path,spec,launch,calls


def test_real_prepared_load_summary_and_automatic_dispatch_accept_unknown_provenance(saved):
    root,spec,launch,calls=saved
    assert P.load(root)==spec
    assert DRIVER.main(SimpleNamespace(phase='summary',output=root))==0
    assert P.checked(root/'summary.json')['passed']
    result=S.dispatch(root)
    assert set(result['jobs'])=={'train','evaluate','report'} and len(calls)==3
    assert '--dependency=afterok:502' in calls[1] and '--dependency=afterok:503' in calls[2]
    production=P.checked(root/'production.json')
    assert production['measurement_audit']['historical_delphes_tag'] is None
    assert production['measurement_contract_sha256']==audit.CONTRACT_SHA256
    assert P.load_production(root)==production
    assert S.dispatch(root)['status']=='already_submitted' and len(calls)==3


@pytest.mark.parametrize('payload',['measurement_audit.json','input_quality.json'])
def test_changed_preparation_payload_blocks_even_with_green_summary(saved,payload):
    root,spec,launch,calls=saved
    P.write(root/'summary.json',P.hashed(dict(passed=True,authorizes_training=True)))
    row=P.checked(root/payload);row['arbitrary_edit']=True;P.write(root/payload,seal(row))
    with pytest.raises(ValueError):S.dispatch(root)
    assert not calls and not (root/'production.json').exists()


def test_dispatch_rechecks_raw_failure_instead_of_trusting_summary(saved):
    root,spec,launch,calls=saved
    assert DRIVER.main(SimpleNamespace(phase='summary',output=root))==0
    raw=P.checked(root/'benchmark.json');raw['checks'].pop('restart');P.write(root/'benchmark.json',seal(raw))
    with pytest.raises(ValueError,match='not admitted'):S.dispatch(root)
    assert not calls and not (root/'production.json').exists()


def test_missing_preparation_evidence_is_explained_not_provenance_blocked(saved):
    root,spec,launch,calls=saved
    (root/'measurement_audit.json').unlink()
    result=P.review(root)
    assert not result['passed'] and 'measurement_audit.json' in result['failures'][0]
    assert DRIVER.main(SimpleNamespace(phase='summary',output=root))==1 and not calls
