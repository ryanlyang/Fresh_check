"""Standalone geometry diagnostic: no ROOT, Slurm submission or GPU required."""
import copy
from importlib import import_module
import math
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
import torch
from part_ev_geometry_diagnostic import compute as C,protocol as P
from part_ev_geometry_diagnostic.policy import METHODS,ROLES,WARMUP_CALLS,case_names,RESOURCES
from scripts.prepare_part_ev_geometry_diagnostic import prepare

ROOT=Path(__file__).resolve().parents[1]


def test_scalar_oracle_hand_values_wrap_duplicates_and_padding():
    from part_ev_sparse_code import fixtures
    rows=C.cases(fixtures);v=rows['hand_values']['vectors'];ref=C.scalar_reference(v)
    pair=(ref['i']==1)&(ref['j']==0)
    actual=ref['features'][0,:,pair].flatten()
    expected=torch.tensor([math.log(3*math.pi/2),math.log(3/7),math.log(math.pi/2),math.log(75.)],dtype=torch.float64)
    torch.testing.assert_close(actual,expected,rtol=1e-14,atol=1e-14)
    for name in ('duplicates','signed_pi_boundary'):
        result=C.scalar_reference(rows[name]['vectors'])['features']
        torch.testing.assert_close(result[:,2],torch.full_like(result[:,2],math.log(1e-8)),rtol=0,atol=0)
    wrap=C.scalar_reference(rows['wrap_boundary']['vectors'])['features'][:,2,pair]
    assert bool((wrap<-9).all())
    for name in case_names():
        row=rows[name];C.validate_inputs(row['vectors'],row['mask'])
        # Independent literal tensor equations agree with stable scalar math
        # in FP64 on these cases. No FP32 admission bound is inferred here.
        actual=C.expanded(row['vectors'].double())['output'];expected=C.scalar_reference(row['vectors'])['features']
        torch.testing.assert_close(actual,expected,rtol=2e-9,atol=2e-9)
    assert len(rows)==27 and sum(r['kind']=='original_fixture' for r in rows.values())==19
    assert rows['wrapped_padding']['mask'].sum()==rows['permuted_padding']['mask'].sum()==4


def test_source_fixtures_same_and_no_global_rng_consumption():
    from part_ev_sparse_code import fixtures as A
    from part_ev_mixed_orthogonal import fixtures as B
    before=torch.get_rng_state().clone();a,b=C.cases(A),C.cases(B)
    assert torch.equal(before,torch.get_rng_state())
    for name in case_names():
        assert torch.equal(a[name]['vectors'],b[name]['vectors']) and torch.equal(a[name]['mask'],b[name]['mask'])
    v=a['gradient_n128_s4291']['vectors']
    assert v[1,:,87].tolist()==[22.63812255859375,-1.6109306812286377,2.65242075920105,22.871707916259766]


@pytest.mark.parametrize('method',METHODS)
def test_original_gate_and_reported_failure_are_not_relaxed(method):
    source=import_module('part_ev_'+method+'.evidence');fixtures=import_module('part_ev_'+method+'.fixtures')
    for row in C.cases(fixtures).values():
        value=C.expanded(row['vectors'])['output'];actual=C.original_gate(row['vectors'],value)
        try:source.validate_geometry(row['vectors'],value);passed=True
        except ValueError:passed=False
        assert actual['passed']==passed
    v=fixtures.batch(2,128,seed=4291)[0]['pf_vectors'];value=C.expanded(v)['output']
    i,j=torch.tril_indices(128,128);pair=int(torch.where((i==87)&(j==49))[0][0]);value[1,0,pair]=-.002665791427716613
    report=C.original_gate(v,value)
    assert not report['passed'] and report['features']['log_kt']['maximum_tolerance_ratio']==pytest.approx(2.0083754820863184)
    with pytest.raises(ValueError):source.validate_geometry(v,value)
    # Wrong wrapping and mass values also remain detectable.
    bad=C.expanded(v)['output'];bad[:,2]+=1
    assert not C.original_gate(v,bad)['passed']
    bad=C.expanded(v)['output'];bad[:,3]=100
    assert not C.original_gate(v,bad)['passed']


def test_invalid_synthetic_domain_and_fp32_ulp_reporting():
    v=torch.ones(2,4,3);mask=torch.ones(2,1,3,dtype=torch.bool)
    for bad,m in [(v.half(),mask),(v[:,:,:0],mask[:,:,:0]),(v,mask.float()),(v,mask&False),(v*float('nan'),mask)]:
        with pytest.raises(ValueError):C.validate_inputs(bad,m)
    a=torch.tensor([-1.,-0.,0.,1.]);b=torch.nextafter(a,torch.full_like(a,float('inf')))
    assert C.compare(a,b)['maximum_fp32_ulp_distance']==1
    assert C.compare(torch.tensor([-0.]),torch.tensor([0.]))['maximum_fp32_ulp_distance']==0
    assert not C.bit_equal(torch.tensor([-0.]),torch.tensor([0.]))


def test_authorized_interpreter_alias_does_not_relax_artifact_links(tmp_path,monkeypatch):
    binary=tmp_path/'python3.10';binary.write_bytes(b'identity only')
    other=tmp_path/'different';other.write_bytes(b'different identity');alias=tmp_path/'python'
    resolve=Path.resolve;is_link=Path.is_symlink;calls=[]
    def resolved(path,strict=False):
        if path==alias:calls.append(strict);return resolve(binary,strict=strict)
        return resolve(path,strict=strict)
    monkeypatch.setattr(Path,'resolve',resolved);monkeypatch.setattr(Path,'is_symlink',lambda p:p==alias or is_link(p))
    assert P.same_interpreter(alias,binary) and calls==[True]
    assert not P.same_interpreter(other,binary)
    with pytest.raises(ValueError,match='Artifact symlink'):P.plain(alias)


def archived_campaigns(tmp_path):
    roots={}
    for method in METHODS:
        ctx=import_module('part_ev_'+method+'_sporc.context').context();old=ctx.protocol
        root=tmp_path/method;source=root/'source';source.mkdir(parents=True)
        names={p.relative_to(ROOT).as_posix() for package in old.SOURCE_PACKAGES for p in (ROOT/package).rglob('*.py')}|set(old.SOURCE_FILES)
        for name in names:
            target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
        # A frozen fixture trap proves that the diagnostic does not instantiate
        # a candidate. Real repository and campaign model files are untouched.
        model=source/('part_ev_'+method)/'model.py'
        with model.open('a',encoding='utf-8') as f:f.write("\ndef build_model(*a,**k):raise RuntimeError('Diagnostic must never construct a classifier')\n")
        manifest=P.inventory(source);P.write(root/'source_manifest.json',manifest)
        schema='part_ev_'+method+'_sporc_v1';identity=P.digest(manifest)
        launch=P.sealed(dict(schema=schema,output=str(root.resolve()),python=sys.executable,source_sha256=identity,science_sha256='fixture_'+method))
        spec=P.sealed(dict(schema=schema,source_sha256=identity,science_sha256=launch['science_sha256'],launch_sha256=launch['content_hash'],
            authorizes_training=False,environment={'fixture':'CPU software verification only'}))
        P.write(root/'launch.json',launch);P.write(root/'campaign.json',spec)
        fixtures=ctx.source('fixtures');all_cases=C.cases(fixtures);independent=[]
        def save(name,value):
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True);torch.save(value,path)
            return dict(file=name,sha256=P.sha(path),bytes=path.stat().st_size)
        for rank in (0,1):
            prefix=f'probes/local_rank{rank}';refs=[];geometries={}
            for name,row in all_cases.items():
                if row['kind']!='original_fixture':continue
                geometry=C.expanded(row['vectors'])['output']
                if row['n']==128 and row['seed']==4291:
                    i,j=torch.tril_indices(128,128);pair=int(torch.where((i==87)&(j==49))[0][0]);geometry[1,0,pair]=-.002665791427716613
                if name.startswith('gradient'):
                    values=fixtures.batch(2,row['n'],seed=row['seed'])[0]
                    value=dict(n=row['n'],seed=row['seed'],inputs=[values[k] for k in ('pf_points','pf_features','pf_vectors','pf_mask')],geometry=geometry)
                    ref=save(prefix+'/probes/'+name+'.pt',value);refs.append(dict(ref,file=ref['file'][len(prefix)+1:]))
                else:geometries[f"n{row['n']}_s{row['seed']}"]=geometry
            shared=save(prefix+'/probes/numerical_state_complete.pt',dict(geometries=geometries));shared['file']=shared['file'][len(prefix)+1:]
            independent.append(dict(rank=rank,world_size=2,job_id='123',source_package='part_ev_'+method,root=prefix,
                checks={'active_amp':dict(amp=True,cases=refs,shared_state=shared,forward_cases=[{}]*16)}))
        benchmark=P.sealed(dict(schema=schema,job_id='123',complete=False,source_sha256=identity,science_sha256=launch['science_sha256'],
            launch_sha256=launch['content_hash'],campaign_sha256=spec['content_hash'],checks=dict(independent=independent)))
        P.write(root/'benchmark.json',benchmark);roots[method]=root
    return roots


def test_preparation_complete_separate_and_rejects_overwrite_corruption(tmp_path,monkeypatch):
    roots=archived_campaigns(tmp_path/'original');before={m:P.inventory(r/'source') for m,r in roots.items()}
    output=tmp_path/'diagnostic';disk_usage=shutil.disk_usage
    monkeypatch.setattr(shutil,'disk_usage',lambda _:SimpleNamespace(free=0))
    with pytest.raises(OSError,match='full diagnostic raw allowance'):prepare(roots,output)
    assert not output.exists()
    monkeypatch.setattr(shutil,'disk_usage',disk_usage)
    prepared=prepare(roots,output);request=P.load(output)
    assert prepared['copied_metadata_bytes']==sum((r/name).stat().st_size for r in roots.values()
        for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'))
    assert request['scope']['authorizes_training'] is False and request['resources']==RESOURCES
    assert all(P.inventory(r/'source')==before[m] for m,r in roots.items())
    with pytest.raises(FileExistsError):prepare(roots,output)
    with pytest.raises(ValueError):prepare(roots,roots['sparse_code']/'nested')
    copied=next((output/'inputs/sparse_code').rglob('*.pt'));copied.write_bytes(b'bad')
    with pytest.raises(ValueError,match='Changed raw evidence'):P.load(output)


def test_preparation_rejects_wrong_interpreter_without_creating_output(tmp_path):
    roots=archived_campaigns(tmp_path/'original');other=tmp_path/'other_python';other.write_bytes(b'not executed')
    root=roots['sparse_code'];launch=P.checked(root/'launch.json');launch.pop('content_hash');launch['python']=str(other)
    (root/'launch.json').unlink();P.write(root/'launch.json',P.sealed(launch))
    spec=P.checked(root/'campaign.json');spec.pop('content_hash');spec['launch_sha256']=P.checked(root/'launch.json')['content_hash']
    (root/'campaign.json').unlink();P.write(root/'campaign.json',P.sealed(spec))
    raw=P.checked(root/'benchmark.json');raw.pop('content_hash');raw.update(launch_sha256=P.checked(root/'launch.json')['content_hash'],campaign_sha256=P.checked(root/'campaign.json')['content_hash'])
    (root/'benchmark.json').unlink();P.write(root/'benchmark.json',P.sealed(raw))
    with pytest.raises(ValueError,match='original existing interpreter'):prepare(roots,tmp_path/'never_created')
    assert not (tmp_path/'never_created').exists()


@pytest.mark.parametrize('module',['compute','worker','runner'])
def test_resealed_missing_diagnostic_dependency_rejects(tmp_path,module):
    roots=archived_campaigns(tmp_path/'original');out=tmp_path/'d';prepare(roots,out)
    manifest=P.read(out/'source_manifest.json');request=P.checked(out/'request.json');name='part_ev_geometry_diagnostic/'+module+'.py'
    (out/'source'/name).unlink();manifest.pop(name);request.pop('content_hash');request['source_sha256']=P.digest(manifest)
    (out/'source_manifest.json').unlink();P.write(out/'source_manifest.json',manifest)
    (out/'request.json').unlink();P.write(out/'request.json',P.sealed(request))
    with pytest.raises(ValueError,match='Complete unchanged diagnostic source'):P.load(out)


@pytest.fixture(scope='module')
def full_cpu_collection(tmp_path_factory):
    tmp=tmp_path_factory.mktemp('geometry_full_frozen');roots=archived_campaigns(tmp/'original');out=tmp/'d';prepare(roots,out)
    # Workers must be self-contained after both original locations disappear.
    for root in roots.values():root.rename(root.with_name(root.name+'_offline'))
    result=subprocess.run([sys.executable,'-B',str(out/'source/scripts/run_part_ev_geometry_diagnostic.py'),
        '--output',str(out),'--device','cpu'],cwd=tmp,capture_output=True,text=True,timeout=300)
    assert result.returncode==0,result.stdout+result.stderr
    return out


def test_complete_frozen_cpu_collection_never_admits_and_retains_failed_gate(full_cpu_collection):
    out=full_cpu_collection;report=P.checked(out/'results/report.json')
    assert report['complete'] and report['device']=='cpu' and report['method_inputs_identical']
    assert report['scope']['authorizes_training'] is False and report['admission_policy_revision'] is None
    assert report['arithmetic_cause_established'] is False
    for method in METHODS:
        row=report['methods'][method];assert len(row['cases'])==27
        assert row['hardware']['device']=='CPU_ONLY_NOT_A100_ADMISSION'
        bad=row['cases']['gradient_n128_s4291']['original_gate']
        assert set(bad)=={'0','1'} and not any(r['passed'] for r in bad.values())
        raw=P.tensor_load(out/'results',row['cases']['gradient_n128_s4291']['raw'])
        assert set(raw['roles'])==set(ROLES[:2]) and all(len(x['native_calls'])==WARMUP_CALLS for x in raw['roles'].values())
        assert 'coordinate_substitutions' not in raw
        assert row['cases']['gradient_n128_s4291']['raw']['bytes']<128*2**20
    again=subprocess.run([sys.executable,'-B',str(out/'source/scripts/run_part_ev_geometry_diagnostic.py'),
        '--output',str(out),'--device','cpu'],capture_output=True,text=True,timeout=60)
    assert again.returncode!=0


def test_summary_rejects_live_checkout_even_for_authentic_complete_raw_output(full_cpu_collection):
    from part_ev_geometry_diagnostic.runner import summarize
    with pytest.raises(ValueError,match='frozen standalone diagnostic summary'):summarize(full_cpu_collection)


def test_new_coordinate_review_is_read_only_and_never_calls_cpu_collection_a100(full_cpu_collection,tmp_path):
    out=full_cpu_collection;before=P.inventory(out)
    # The public command demands retained actual-A100 evidence. CPU metadata
    # cannot silently turn into a successful historical A100 qualification.
    command=[sys.executable,'-B',str(ROOT/'scripts/review_part_ev_native_geometry.py'),
        '--diagnostic',str(out),'--report',str(tmp_path/'must_not_exist.json')]
    rejected=subprocess.run(command,cwd=tmp_path,capture_output=True,text=True,timeout=90)
    assert rejected.returncode!=0 and 'original CUDA diagnostic required' in rejected.stderr
    assert not (tmp_path/'must_not_exist.json').exists()
    code="""
import sys,json,torch
torch.set_num_threads(2);sys.path.insert(0,sys.argv[1])
from part_ev_native_geometry.review import review
r=review(sys.argv[2],_cpu_fixture=True)
assert r['complete'] and not r['qualification_passed'] and not r['authorizes_training']
assert r['device']=='CPU_SOFTWARE_FIXTURE_NOT_A100_QUALIFICATION'
for m,x in r['methods'].items():
 assert x['cases']==27 and x['comparisons']==65 and x['history_comparisons']==567
 assert x['failures'] and all('replay failed' in f[2] for f in x['failures'])
print('All54 CPU fixture packets reviewed; injected archived failures retained; no training authority')
"""
    result=subprocess.run([sys.executable,'-B','-c',code,str(ROOT),str(out)],cwd=tmp_path,
        capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    assert P.inventory(out)==before


def test_resealed_cpu_report_cannot_claim_a100_authority(full_cpu_collection,tmp_path):
    out=full_cpu_collection;path=out/'results/sparse_code/report.json';original=path.read_bytes()
    report=P.checked(path);report.pop('content_hash');report['hardware']=dict(device='actual_single_A100',environment_verified=True)
    path.unlink();P.write(path,P.sealed(report))
    try:
        result=subprocess.run([sys.executable,'-B',str(out/'source/scripts/run_part_ev_geometry_diagnostic.py'),
            '--output',str(out),'--phase','summary'],cwd=tmp_path,capture_output=True,text=True,timeout=60)
        assert result.returncode!=0 and 'CPU collection cannot claim A100' in result.stderr
    finally:path.write_bytes(original)


def test_actual_gpu_preflight_failure_is_recorded_and_cannot_complete(tmp_path):
    if torch.cuda.is_available():pytest.skip('This local check exercises rejection without an A100')
    roots=archived_campaigns(tmp_path/'original');out=tmp_path/'gpu_attempt';prepare(roots,out)
    result=subprocess.run([sys.executable,'-B',str(out/'source/scripts/run_part_ev_geometry_diagnostic.py'),
        '--output',str(out)],cwd=tmp_path,capture_output=True,text=True,timeout=120)
    assert result.returncode!=0
    record=P.read(out/'results/sparse_code/error.json')
    assert record['stage']=='remote_preflight' and record['complete'] is False and record['authorizes_training'] is False
    assert 'A100' in record['error'] and not (out/'results/report.json').exists()


@pytest.mark.parametrize('damage',['missing_role','truncated_calls','wrong_pair_order','missing_stage','bad_scalar','bad_cpu_stage'])
def test_raw_corruption_is_detected_beyond_a_green_report(full_cpu_collection,damage):
    out=full_cpu_collection;report=P.checked(out/'results/report.json');ref=report['methods']['sparse_code']['cases']['hand_values']['raw']
    raw=copy.deepcopy(P.tensor_load(out/'results',ref));expected={k:raw[k] for k in ('vectors','mask','kind','n','seed')}
    if damage=='missing_role':raw['roles'].pop('cpu_fp64')
    elif damage=='truncated_calls':raw['roles']['cpu_fp32']['native_calls'].pop()
    elif damage=='wrong_pair_order':raw['roles']['cpu_fp32']['expanded']['i'][0]=1
    elif damage=='missing_stage':raw['roles']['cpu_fp32']['expanded']['stages'].pop('wrapped_phi')
    elif damage=='bad_scalar':raw['scalar']['features'][0,0,0]+=1
    else:raw['roles']['cpu_fp32']['expanded']['stages']['wrapped_phi']+=.1
    with pytest.raises(ValueError):C.validate_packet(raw,'hand_values',expected,roles=ROLES[:2])
