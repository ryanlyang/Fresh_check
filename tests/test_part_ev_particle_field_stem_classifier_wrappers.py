"""Inherited substantive baseline checks, applied to the independent stem variant."""
"""Local fake-worker shell tests; no actual scheduler, GPU or environment proof."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]
GIT_BASH=Path('C:/Program Files/Git/bin/bash.exe')
BASH=str(GIT_BASH) if GIT_BASH.exists() else shutil.which('bash')
pytestmark=pytest.mark.skipif(not BASH,reason='Bash unavailable for local wrapper logic tests')

def unix(path):
    if os.name=='nt':return subprocess.check_output([BASH,'-c','cygpath -u "$1"','fixture',str(path)],text=True).strip()
    return str(path)

def script(path,body):
    path.write_text('#!/usr/bin/env bash\n'+body+'\n',encoding='utf-8',newline='\n')
    path.chmod(0o755)

def test_shell_syntax_and_invalid_argument_exit():
    for name in ('run','submit'):
        result=subprocess.run([BASH,'-n',unix(ROOT/f'sbatch/{name}_part_ev_particle_field_stem_classifier.sh')],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
    for args in ([],['relative','prepare']):
        result=subprocess.run([BASH,unix(ROOT/'sbatch/run_part_ev_particle_field_stem_classifier.sh'),*args],capture_output=True,text=True)
        assert result.returncode==2,result.stderr

@pytest.mark.parametrize('mode',['failure','safe_stop'])
def test_wrapper_propagates_worker_exit_and_signal_safe_stop(tmp_path,mode):
    bindir=tmp_path/'bin';bindir.mkdir();output=tmp_path/'output';output.mkdir();(output/'logs').mkdir()
    worker=bindir/'fakeworker';worker_path=unix(worker);output_path=unix(output)
    payload=output/'fixture.txt';payload.write_bytes(b'local shell logic only')
    (output/'snapshot.sha256').write_text(hashlib.sha256(payload.read_bytes()).hexdigest()+'  fixture.txt\n',encoding='utf-8',newline='\n')
    script(bindir/'uname',"printf 'aarch64\\n'")
    script(bindir/'python3',"printf '%s\\naarch64\\n' '"+worker_path+"'")
    body='''[[ -z "${RANK:-}" && -z "${NCCL_DEBUG:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 44
[[ "$PYTHONPATH" == "'''+output_path+'''/source" ]] || exit 45
'''
    if mode=='failure':body+='exit 42\n'
    else:body+='''kill -TERM "$PPID"
for ((i=0;i<50;i++)); do
  [[ -f "$EVPARTICLEFIELDSC_STOP_FILE" ]] && exit 75
  sleep .02
done
exit 46
'''
    script(worker,body)
    env=dict(os.environ,PATH=str(bindir)+os.pathsep+os.environ['PATH'],RANK='stale',NCCL_DEBUG='stale',CUDA_VISIBLE_DEVICES='stale')
    result=subprocess.run([BASH,'-c','export PATH="$1:$PATH"; exec bash "$2" "$3" prepare','fixture',
        unix(bindir),unix(ROOT/'sbatch/run_part_ev_particle_field_stem_classifier.sh'),output_path],
        env=env,text=True,capture_output=True,timeout=20)
    assert result.returncode==(42 if mode=='failure' else 75),result.stderr
