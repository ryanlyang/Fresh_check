"""Host compiler identity/early failure gates; no native GCC/GH200 claims."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import part_ev_relational_compiler_toolchain as K
from scripts import submit_part_ev_relational_solver_efficiency as S
from scripts import diagnose_part_ev_relational_solver_efficiency as D
from scripts import submit_part_ev_relational_gh_scaling_diagnostic as L
from tests.test_part_ev_relational_gh_scaling_diagnostic import archived


@pytest.fixture
def compiler_fixture(tmp_path,monkeypatch):
    prefix=tmp_path/'native_spack_gcc';binary=prefix/'bin';binary.mkdir(parents=True)
    policy=dict(K.POLICY,prefix=prefix.as_posix())
    for key,name in (('cc_sha256','gcc'),('cxx_sha256','g++')):
        p=binary/name;p.write_bytes(('labelled CPU compiler fixture '+name).encode());p.chmod(0o755)
        policy[key]=hashlib.sha256(p.read_bytes()).hexdigest()
    calls=[]
    def run(argv,**kwargs):
        calls.append((argv,kwargs))
        assert kwargs['timeout']==10 and kwargs['capture_output'] and kwargs['check'] is False
        out=('gcc (Spack GCC) 13.2.0\nCPU fixture only\n' if argv[-1]=='--version' else 'aarch64-unknown-linux-gnu\n')
        return subprocess.CompletedProcess(argv,0,stdout=out,stderr='')
    monkeypatch.setattr(K.subprocess,'run',run)
    env=K.environment(dict(PATH='unchanged path',LD_LIBRARY_PATH='unchanged libraries'),policy)
    return policy,env,calls,run


def test_fixed_policy_matches_supplied_native_spack_evidence():
    assert 'linux-rhel9-neoverse_v2' in K.POLICY['prefix']
    assert K.POLICY['compiler_version']=='13.2.0' and K.POLICY['target']=='aarch64-unknown-linux-gnu'
    assert len(K.POLICY['cc_sha256'])==len(K.POLICY['cxx_sha256'])==64
    assert D.DECLARATION['host_compiler']==K.POLICY
    assert 'part_ev_relational_compiler_toolchain.py' in S.FILES


def test_only_CC_and_CXX_are_changed_and_all_reporting_commands_checked(compiler_fixture):
    policy,env,calls,_=compiler_fixture
    original=dict(PATH='unchanged path',LD_LIBRARY_PATH='unchanged libraries',CC='blindfold',CXX='old')
    configured=K.environment(original,policy)
    assert original['CC']=='blindfold' and configured['PATH']==original['PATH']
    assert configured['LD_LIBRARY_PATH']==original['LD_LIBRARY_PATH']
    result=K.probe(configured,policy)
    assert result['passed'] and not result['authorizes_training']
    assert len(calls)==4 and all(c[0][0] in K.paths(policy).values() for c in calls)
    assert set(result['compilers'])=={'CC','CXX'}
    assert all(v['target']=='aarch64-unknown-linux-gnu' for v in result['compilers'].values())


def test_changed_compiler_binary_blocks_execution(compiler_fixture):
    policy,env,calls,_=compiler_fixture
    (Path(policy['prefix'])/'bin/gcc').write_bytes(b'changed executable')
    with pytest.raises(K.ToolchainError,match='checksum mismatch') as failed:K.probe(env,policy)
    assert failed.value.report['phase']=='CC.fingerprint' and not calls


def test_compiler_environment_cannot_fall_back_to_blindfold(compiler_fixture):
    policy,env,calls,_=compiler_fixture;env['CC']='/tools/bin/blindfold/gcc'
    with pytest.raises(K.ToolchainError,match='CC/CXX') as failed:K.probe(env,policy)
    assert failed.value.report['phase']=='selection' and not calls


@pytest.mark.parametrize('fault',('wrong_version','wrong_arch','nonzero','timeout'))
def test_reporting_failures_preserve_reason_and_never_pass(compiler_fixture,monkeypatch,fault):
    policy,env,calls,original=compiler_fixture
    def broken(argv,**kwargs):
        if fault=='timeout':raise subprocess.TimeoutExpired(argv,10,output=b'compiler stdout',stderr=b'compiler stderr')
        if fault=='nonzero':return subprocess.CompletedProcess(argv,1,stdout='The system install has been hidden from view.',stderr='compiler sentinel')
        value=original(argv,**kwargs)
        if fault=='wrong_version' and argv[-1]=='--version':value.stdout='gcc 12.3.1\n'
        if fault=='wrong_arch' and argv[-1]=='-dumpmachine':value.stdout='x86_64-unknown-linux-gnu\n'
        return value
    monkeypatch.setattr(K.subprocess,'run',broken)
    with pytest.raises(K.ToolchainError) as failed:K.probe(env,policy)
    report=failed.value.report
    assert not report['passed'] and not report['authorizes_training'] and 'error' in report
    if fault=='nonzero':
        assert 'hidden from view' in report['commands'][0]['stdout'] and 'sentinel' in report['commands'][0]['stderr']
    if fault=='timeout':assert report['timeout']['stdout']=='compiler stdout' and report['timeout']['stderr']=='compiler stderr'


def test_version_commands_cannot_replace_binary_during_qualification(compiler_fixture,monkeypatch):
    policy,env,_,original=compiler_fixture
    def replacing(argv,**kwargs):
        value=original(argv,**kwargs)
        if argv[-1]=='-dumpmachine':Path(argv[0]).write_bytes(b'replaced while probing')
        return value
    monkeypatch.setattr(K.subprocess,'run',replacing)
    with pytest.raises(K.ToolchainError,match='checksum mismatch'):K.probe(env,policy)


def test_preflight_host_failure_preserves_both_streams_before_scheduler(archived,monkeypatch):
    _,identity,out=archived;S.freeze(identity,out)
    source=S.local
    monkeypatch.setattr(S,'local',lambda name:L if name=='submit_part_ev_relational_gh_scaling_diagnostic' else K if name=='part_ev_relational_compiler_toolchain' else source(name))
    monkeypatch.setattr(S.platform,'system',lambda:'Linux');monkeypatch.setattr(S.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(S.shutil,'disk_usage',lambda _:type('Disk',(),{'free':10*2**30})())
    def fail(env):
        raise K.ToolchainError('blindfold placeholder',dict(passed=False,phase='CC.--version',
            authorizes_training=False,commands=[dict(stdout='system compiler hidden',stderr='fixture failure')]))
    monkeypatch.setattr(K,'probe',fail)
    monkeypatch.setattr(L,'command',lambda *a,**kw:pytest.fail('Host compiler failure reached scheduler/runtime'))
    with pytest.raises(ValueError,match='before any scheduler'):S.preflight(identity,out)
    row=json.loads((out/'preflight_compiler_failure.json').read_text())
    assert row['before_submission'] and not row['passed'] and not row['authorizes_training']
    assert row['commands'][0]['stdout']=='system compiler hidden'
    assert not (out/'submission_intent.json').exists()


def test_allocated_compiler_failure_blocks_CUDA_setup_and_every_later_stage(archived,monkeypatch):
    from part_ev_relational_template import protocol as original
    campaign,identity,out=archived;S.freeze(identity,out)
    monkeypatch.setattr(D,'__file__',str(out/'diagnose_part_ev_relational_solver_efficiency.py'))
    monkeypatch.setattr(original,'load_launch',lambda *a,**kw:identity['launch'])
    monkeypatch.setattr(original,'runtime_environment',lambda:identity['spec']['environment'])
    def fail():raise D.K.ToolchainError('native compiler sentinel',dict(passed=False,authorizes_training=False,phase='CC.fingerprint'))
    monkeypatch.setattr(D,'host_compiler_check',fail)
    monkeypatch.setattr(D.D,'setup',lambda *a:pytest.fail('Failed host compiler reached CUDA setup'))
    for key in ('compiler_imports','sweep_qualification','full_model_qualification','run_case'):
        monkeypatch.setattr(D,key,lambda *a,**kw:pytest.fail('Failed host compiler reached numerical/timing stage'))
    before=list(sys.path)
    try:
        with pytest.raises(D.K.ToolchainError,match='native compiler sentinel'):D.main(['--campaign',str(campaign),'--output',str(out)])
    finally:sys.path[:]=before
    row=json.loads((out/'solver_efficiency.json').read_text())
    assert row['phase']=='host_compiler' and not row['host_compiler']['passed']
    assert not row['diagnostic_complete'] and not row['cases'] and not row['authorizes_training']


def test_source_and_request_bind_native_compiler_policy(archived):
    campaign,identity,out=archived;S.freeze(identity,out)
    request=json.loads((out/'request.json').read_text())
    assert request['declaration']['host_compiler']==K.POLICY
    assert request['schema']=='relational_solver_execution_diagnostic_v2'
    lines=(out/'diagnostic.sha256').read_text().splitlines()
    assert any(line.endswith('  part_ev_relational_compiler_toolchain.py') for line in lines)
    text=(out/'worker.sh').read_text()
    for key,value in K.paths().items():assert 'export '+key+'='+value in text
    assert 'spack load' not in text and 'module unload' not in text and '--time=30' in request['request']
