"""Metadata/scheduler fixtures only: no measured GH200 or numerical evidence."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from scripts import submit_part_ev_particle_field_tigris_stem_replay as L
from scripts import part_ev_particle_field_stem_replay_policy as P
from part_ev_particle_field_stem.precision_policy import PROFILE


def campaign(tmp_path,monkeypatch,*,files=False):
    live=L.ROOT;root=tmp_path/'repo';old=root/'checkpoints/part_ev_particle_field_stem/old'
    source=old/'source';source.mkdir(parents=True)
    (source/'metadata_fixture.py').write_text('# Not executable model or GPU evidence\n')
    manifest=L.P.inventory(source);L.P.write(old/'source_manifest.json',manifest)
    launch=L.P.hashed(dict(schema='part_ev_particle_field_stem_v1',python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python',
        account='reu-aisocial',source_sha256=P.digest(manifest),science_sha256='a'*64,platform='tigris',
        resources=dict(machine='aarch64',gpu='gh200',gpus=1),training_precision_profile=deepcopy(PROFILE)))
    spec=L.P.hashed(dict(schema=launch['schema'],source_sha256=launch['source_sha256'],launch_sha256=launch['content_hash'],
        science_sha256=launch['science_sha256'],training_precision_profile=deepcopy(PROFILE),environment={'fixture':'metadata only, not runtime'}))
    benchmark=L.P.hashed(dict(schema=launch['schema'],job_id='123',source_sha256=launch['source_sha256'],
        launch_sha256=launch['content_hash'],science_sha256=launch['science_sha256'],campaign_sha256=spec['content_hash'],
        environment_sha256=P.digest(spec['environment']),runtime=dict(platform='tigris',gpu={'name':'GH200_METADATA_FIXTURE_NOT_MEASURED'}),
        complete=False,error='Metadata fixture, never a real benchmark'))
    for name,row in (('launch',launch),('campaign',spec),('benchmark',benchmark)):L.P.write(old/(name+'.json'),row)
    directory=old/'probes/forward_qualification/tigris_rank_0';directory.mkdir(parents=True)
    cases=[]
    for n,seed in P.CASES:
        path=directory/f'n{n}_seed{seed}.npz'
        # Intentionally not NPZ; metadata transport cannot pass the raw driver.
        path.write_bytes(b'METADATA_ONLY_NOT_NUMERICAL_EVIDENCE')
        cases.append(dict(fixture=dict(n=n,seed=seed),packet=dict(file=path.relative_to(old).as_posix(),bytes=path.stat().st_size,sha256=P.sha(path))))
    L.P.write(directory/'summary.json',dict(execution='gh200',jets=32,oracle_jets=16,cases=cases))
    if files:
        (root/'scripts').mkdir()
        for name in L.FILES:shutil.copyfile(live/'scripts'/name,root/'scripts'/name)
        (root/L.NOTE).parent.mkdir(parents=True)
        shutil.copyfile(live/L.NOTE,root/L.NOTE)
    monkeypatch.setattr(L,'ROOT',root)
    return root,old,launch


def test_preview_authenticates_complete_population_without_writes_or_scheduler(tmp_path,monkeypatch,capsys):
    root,old,launch=campaign(tmp_path,monkeypatch);output=root/'diagnostics/new'
    monkeypatch.setattr(L.S,'command',lambda *a,**kw:pytest.fail('No scheduler in preview'))
    assert L.main(['--campaign',str(old),'--output',str(output)])==0 and not output.exists()
    row=json.loads(capsys.readouterr().out)
    assert row['preview_only'] and not row['authorizes_training']
    assert row['declaration']==P.DECLARATION and row['declaration']['approved_diagnostic_profile']=='stem_fp32'
    bundle=P.evidence(old)
    assert len(bundle['evidence_files_sha256'])==21 and bundle['evidence_sha256']==row['evidence_sha256']
    request=L.request(output,launch)
    assert all(v in request for v in ('--partition=tigris','--gres=gpu:gh200:1','--time=30','--mem=128G','--cpus-per-task=12'))
    assert not any('dependency' in v or 'production' in v or 'train' in v for v in request)


@pytest.mark.parametrize('response',['1435001;tigris','ambiguous','1435001\n1435002'])
def test_one_submission_with_frozen_suite_and_durable_unknown_intent(tmp_path,monkeypatch,response):
    root,old,launch=campaign(tmp_path,monkeypatch,files=True);output=root/'diagnostics/new';calls=[]
    before=L.P.inventory(old)
    monkeypatch.setattr(L.platform,'system',lambda:'Linux');monkeypatch.setattr(L.platform,'machine',lambda:'aarch64')
    def preflight(directory,saved,requests):
        assert directory==output and saved==launch and requests==[L.request(output,launch)]
        assert not (output/'submission_intent.json').exists();calls.append('preflight')
    def submit(argv,**kw):
        assert L.P.read(output/'submission_intent.json')['status']=='unknown'
        assert kw['env']['PYTHONPATH']==str(old/'source')
        assert not any(k.startswith(('SBATCH_','SLURM_')) for k in kw['env'])
        calls.append(argv);return response
    monkeypatch.setattr(L.S,'preflight',preflight);monkeypatch.setattr(L.S,'command',submit)
    args=['--campaign',str(old),'--output',str(output),'--submit']
    if response=='1435001;tigris':
        assert L.main(args)==0 and L.P.read(output/'submission.json')['job_id']=='1435001'
    else:
        with pytest.raises(ValueError,match='Unknown sbatch'):L.main(args)
        assert not (output/'submission.json').exists()
    with pytest.raises(FileExistsError):L.main(args)
    assert len(calls)==2 and calls[0]=='preflight'
    identity=L.P.read(output/'request.json')
    assert identity['evidence_sha256']==P.evidence(old)['evidence_sha256']
    assert identity['declaration']==P.DECLARATION and identity['declaration_sha256']==P.digest(P.DECLARATION)
    assert identity['optimizer_updates']==identity['backward_calls']==0 and not identity['authorizes_training']
    assert not identity['root_event_payloads_opened']
    for line in (output/'diagnostic.sha256').read_text().splitlines():
        digest,name=line.split('  ');assert P.sha(output/name)==digest
    worker=(output/'worker.sh').read_bytes()
    assert b'--expected-evidence-sha256' in worker and b'--device cuda' in worker
    assert b'\r\n' not in worker and b'sha256sum --quiet -c diagnostic.sha256' in worker
    assert before==L.P.inventory(old)


def test_preflight_failure_cannot_submit_or_record_unknown_intent(tmp_path,monkeypatch):
    root,old,_=campaign(tmp_path,monkeypatch,files=True);output=root/'diagnostics/new'
    monkeypatch.setattr(L.platform,'system',lambda:'Linux');monkeypatch.setattr(L.platform,'machine',lambda:'aarch64')
    def fail(*a,**kw):raise RuntimeError('initial request rejected')
    monkeypatch.setattr(L.S,'preflight',fail)
    monkeypatch.setattr(L.S,'command',lambda *a,**kw:pytest.fail('No sbatch after rejected preflight'))
    with pytest.raises(RuntimeError,match='rejected'):L.main(['--campaign',str(old),'--output',str(output),'--submit'])
    assert not (output/'submission_intent.json').exists() and not (output/'submission.json').exists()


@pytest.mark.parametrize('fault',['source','manifest','launch','campaign','benchmark','missing_case','case_order','packet','packet_path','packet_size','execution'])
def test_changed_evidence_rejected_before_output_creation(tmp_path,monkeypatch,fault):
    root,old,_=campaign(tmp_path,monkeypatch);output=root/'diagnostics/new'
    summary=old/'probes/forward_qualification/tigris_rank_0/summary.json';row=L.P.read(summary)
    if fault=='source':(old/'source/metadata_fixture.py').write_text('# Changed\n')
    elif fault=='manifest':L.P.write(old/'source_manifest.json',{'wrong':'a'*64})
    elif fault in ('launch','campaign','benchmark'):
        path=old/(fault+'.json');r=L.P.read(path);r['science_sha256']='changed';L.P.write(path,r)
    elif fault=='packet':(old/row['cases'][0]['packet']['file']).write_bytes(b'changed')
    else:
        if fault=='missing_case':row['cases'].pop()
        elif fault=='case_order':row['cases'].reverse()
        elif fault=='packet_path':row['cases'][0]['packet']['file']='../other.npz'
        elif fault=='packet_size':row['cases'][0]['packet']['bytes']=129*2**10
        else:row['execution']='cpu_fp16_emulation'
        L.P.write(summary,row)
    with pytest.raises(ValueError):L.main(['--campaign',str(old),'--output',str(output)])
    assert not output.exists()


def test_changed_bindings_even_with_resealed_metadata_are_rejected(tmp_path,monkeypatch):
    root,old,_=campaign(tmp_path,monkeypatch);output=root/'diagnostics/new'
    row=L.P.read(old/'benchmark.json');row.pop('content_hash');row['campaign_sha256']='c'*64
    L.P.write(old/'benchmark.json',L.P.hashed(row))
    with pytest.raises(ValueError,match='identity changed'):L.main(['--campaign',str(old),'--output',str(output)])
    assert not output.exists()


def test_wrong_platform_or_output_boundary_creates_no_files(tmp_path,monkeypatch):
    root,old,_=campaign(tmp_path,monkeypatch);output=root/'diagnostics/new'
    monkeypatch.setattr(L.platform,'system',lambda:'Windows')
    with pytest.raises(ValueError,match='Linux'):L.main(['--campaign',str(old),'--output',str(output),'--submit'])
    assert not output.exists()
    with pytest.raises(ValueError,match='fresh owned'):L.main(['--campaign',str(old),'--output',str(old/'diagnostic')])
    assert not (old/'diagnostic').exists()


def test_real_worker_shell_and_torch_free_login_launcher(tmp_path,monkeypatch):
    root,old,_=campaign(tmp_path,monkeypatch,files=True);output=root/'diagnostics/new'
    L.freeze(P.evidence(old),output)
    bash=Path('C:/Program Files/Git/bin/bash.exe');executable=str(bash) if bash.is_file() else shutil.which('bash')
    assert executable,'Bash required to verify generated worker syntax'
    proc=subprocess.run([executable,'-n',str(output/'worker.sh')],text=True,capture_output=True,timeout=30)
    assert proc.returncode==0,proc.stderr
    proc=subprocess.run([sys.executable,'-B','-S',str(Path(L.__file__).resolve()),'--help'],text=True,capture_output=True,timeout=30)
    assert proc.returncode==0,proc.stdout+proc.stderr
    assert '--submit' in proc.stdout
