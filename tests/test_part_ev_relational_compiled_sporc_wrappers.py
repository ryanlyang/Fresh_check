"""Real local Bash with fake platform/workers; never scheduler/A100 evidence."""
import hashlib
import os
from pathlib import Path
import subprocess
import pytest
from tests.test_part_ev_particle_field_wrappers import BASH,unix,script,ROOT

pytestmark=pytest.mark.skipif(not BASH,reason='Bash unavailable for local wrapper verification')

@pytest.mark.parametrize('phase',['benchmark','train','train_000','evaluate','prepare','dispatch'])
def test_shell_uses_two_rank_torchrun_only_for_benchmark_and_training(tmp_path,phase):
    bindir=tmp_path/'bin';bindir.mkdir();output=tmp_path/'output';output.mkdir();(output/'logs').mkdir()
    worker=bindir/'worker';output_path=unix(output);log=output/'worker_args.txt'
    payload=output/'fixture.txt';payload.write_bytes(b'local shell logic')
    (output/'snapshot.sha256').write_text(hashlib.sha256(payload.read_bytes()).hexdigest()+'  fixture.txt\n',encoding='utf-8',newline='\n')
    script(bindir/'uname',"printf 'x86_64\\n'")
    script(bindir/'python3',"printf '%s\\n' '"+unix(worker)+"'")
    script(worker,"printf '%s\\n' \"$*\" >> '"+unix(log)+"'\nexit 0")
    env=dict(os.environ,RANK='stale',NCCL_DEBUG='stale')
    result=subprocess.run([BASH,'-c','export PATH="$1:$PATH"; exec bash "$2" "$3" "$4"','fixture',
        unix(bindir),unix(ROOT/'sbatch/run_part_ev_relational_compiled_sporc.sh'),output_path,phase],env=env,text=True,capture_output=True,timeout=20)
    assert result.returncode==0,result.stderr
    args=log.read_text().strip()
    assert ('--nproc_per_node=2' in args)==(phase in ('benchmark','train','train_000'))
    assert ('--max_restarts=0' in args)==(phase in ('benchmark','train','train_000'))
    assert 'source/scripts/run_part_ev_relational_compiled_sporc.py' in args and '--phase '+phase in args

def test_wrappers_have_valid_shell_syntax():
    for name in ('run','submit'):
        result=subprocess.run([BASH,'-n',unix(ROOT/f'sbatch/{name}_part_ev_relational_compiled_sporc.sh')],text=True,capture_output=True)
        assert result.returncode==0,result.stderr
