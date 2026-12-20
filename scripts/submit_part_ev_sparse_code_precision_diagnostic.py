#!/usr/bin/env python3
"""Plan or explicitly submit one isolated Tigris diagnostic. No production path."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/'scripts/diagnose_part_ev_sparse_code_precision.py'
_spec=importlib.util.spec_from_file_location('_sparse_precision_diagnostic_tool',WORKER)
D=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(D)
NAMESPACE='diagnostics/part_ev_sparse_code_precision'


def output_path(path,campaign,*,root=ROOT):
    path=D.no_links(path)
    if path.parent!=D.no_links(Path(root)/NAMESPACE) or path.is_relative_to(D.no_links(campaign)):
        raise ValueError('Use a new directory directly under '+NAMESPACE)
    if path.exists():raise FileExistsError('Diagnostic directory already exists; no automatic retry')
    return path


def request(output,launch):
    for key in ('account','qos'):
        if not isinstance(launch.get(key),str) or not re.fullmatch(r'[A-Za-z0-9_.-]+',launch[key]):raise ValueError('Frozen account/QoS required')
    return ['sbatch','--parsable','--job-name=evsparsecode_precision_diag','--partition=tigris',
        '--account='+launch['account'],'--qos='+launch['qos'],'--nodes=1','--ntasks=1',
        '--gres=gpu:gh200:1','--cpus-per-task=4','--mem=32G','--time=00:30:00',
        '--signal=B:TERM@60','--no-requeue','--export=ALL','--chdir='+str(output),
        '--output='+str(output/'diagnostic_%j.out'),'--error='+str(output/'diagnostic_%j.err'),str(output/'worker.sh')]


def environment():
    env=dict(os.environ)
    for key in tuple(env):
        if key.startswith(('SBATCH_','SLURM_','NCCL_','TORCH_NCCL_')) or key in (
            'CUDA_VISIBLE_DEVICES','PYTHONHOME','PYTHONPATH','RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT',
            'PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','CUBLAS_WORKSPACE_CONFIG','NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
            env.pop(key,None)
    return env


def worker_text(output,python,manifest_sha):
    q=shlex.quote
    return f'''#!/usr/bin/env bash
set -euo pipefail
cd -- {q(str(output))}
sha256sum --quiet --check diagnostic.sha256
[[ "$(uname -m)" == aarch64 ]]
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH={q(str(output/'source'))}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH={q(str(python.parent.parent/'lib'))}"${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
unset PYTHONHOME RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for sp_diag_name in ${{!NCCL_@}} ${{!TORCH_NCCL_@}}; do unset "$sp_diag_name"; done
sp_diag_stop() {{ if [[ -n "${{sp_diag_child:-}}" ]]; then kill -s "$1" "$sp_diag_child" 2>/dev/null || true; fi; }}
trap 'sp_diag_stop TERM' TERM
trap 'sp_diag_stop USR1' USR1
{q(str(python))} -B -s -u {q(str(output/'diagnose.py'))} --mode run \\
  --source {q(str(output/'source'))} --output {q(str(output))} --device cuda \\
  --expected-manifest-sha256 {q(manifest_sha)} &
sp_diag_child=$!
set +e
while true; do
  wait "$sp_diag_child"
  sp_diag_code=$?
  kill -0 "$sp_diag_child" 2>/dev/null || break
done
exit "$sp_diag_code"
'''


def freeze(output,auth):
    """Copy source and the one synthetic failure; never modify/read training state."""
    source=Path(auth['campaign'])/'source';manifest=auth['source_manifest']
    output=D.no_links(output)
    if output.is_relative_to(D.no_links(auth['campaign'])) or any(p.casefold() in ('source','checkpoints') for p in output.parts):
        raise ValueError('Diagnostic cannot write inside any campaign/source')
    size=sum(D.owned(source,name).stat().st_size for name in manifest)
    if size>256*2**20:raise ValueError('Original source exceeds256MiB')
    existing=next(p for p in output.parents if p.is_dir())
    if shutil.disk_usage(existing).free < D.RAW_LIMIT+size+auth['failed_ref']['bytes']+128*2**20:
        raise ValueError('Insufficient independent diagnostic storage headroom')
    output.mkdir(parents=True,exist_ok=False)
    for name,expected in manifest.items():
        src=D.owned(source,name);dst=D.owned(output/'source',name);dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
        if D.sha(dst)!=expected:raise ValueError('Source changed during diagnostic copy')
    campaign=Path(auth['campaign'])
    for old,new in (('source_manifest.json','source_manifest.json'),('launch.json','original_launch.json'),('campaign.json','original_campaign.json')):
        shutil.copyfile(campaign/old,output/new)
        expected={'source_manifest.json':auth['manifest_sha256'],'launch.json':auth['launch_sha256'],'campaign.json':auth['prepared_sha256']}[old]
        if D.sha(output/new)!=expected:raise ValueError('Original authority changed during diagnostic copy')
    shutil.copyfile(D.verify_ref(campaign,auth['failed_ref']),output/'original_failed_fixture.pt')
    if D.sha(output/'original_failed_fixture.pt')!=auth['failed_ref']['sha256']:raise ValueError('Failed fixture changed during copy')
    if D.source_inventory(output/'source')!=manifest:raise ValueError('Incomplete diagnostic source closure')
    shutil.copyfile(WORKER,output/'diagnose.py')
    python=Path(auth['launch']['python'])
    (output/'worker.sh').write_text(worker_text(output,python,D.sha(output/'source_manifest.json')),encoding='utf-8',newline='\n')
    provenance=dict(schema=D.SCHEMA,diagnostic_only=True,authorizes_training=False,admission_eligible=False,
        original_campaign=auth['campaign'],original_launch_sha256=auth['launch_sha256'],original_prepared_sha256=auth['prepared_sha256'],
        original_manifest_sha256=auth['manifest_sha256'],original_failure=auth['failed_ref'],
        science_sha256=auth['prepared']['science_sha256'],source_sha256=D.digest(manifest),
        launcher_sha256=D.sha(__file__),worker_sha256=D.sha(WORKER),request=request(output,auth['launch']),
        cases=[list(c) for c in D.CASES],arms=list(D.ARMS),roles=list(D.ROLES),raw_limit_bytes=D.RAW_LIMIT)
    D.write_json(output/'request.json',dict(provenance,content_hash=D.digest(provenance)))
    names=('diagnose.py','worker.sh','request.json','source_manifest.json','original_launch.json','original_campaign.json','original_failed_fixture.pt')
    (output/'diagnostic.sha256').write_text(''.join(D.sha(output/name)+'  '+name+'\n' for name in names),encoding='utf-8',newline='\n')
    if os.name!='nt':
        for file in output.rglob('*'):
            if file.is_file():
                with file.open('rb') as stream:os.fsync(stream.fileno())
        for directory in sorted((p for p in output.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):D.sync_directory(directory)
        D.sync_directory(output);D.sync_directory(output.parent)
    return provenance


def submit(output,auth,*,runner=subprocess.run):
    # Existing output is a durable duplicate/unknown barrier even after a crash.
    provenance=freeze(output,auth);argv=provenance['request'];env=environment()
    preflight=runner([argv[0],'--test-only',*argv[1:]],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    D.write_json(output/'preflight.json',dict(exit_code=preflight.returncode,output=preflight.stdout))
    preflight.check_returncode()
    intent=dict(status='unknown',diagnostic_only=True,authorizes_training=False,request=argv,request_sha256=D.digest(provenance))
    D.write_json(output/'submission_intent.json',intent)
    answer=runner(argv,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    D.write_json(output/'sbatch_response.json',dict(exit_code=answer.returncode,stdout=answer.stdout,stderr=answer.stderr))
    answer.check_returncode();response=answer.stdout.strip()
    if not re.fullmatch(r'[1-9][0-9]*(?:;[A-Za-z0-9_.-]+)?',response):raise ValueError('Unknown sbatch acknowledgement: inspect saved intent; never retry blindly')
    if ';' in response and response.split(';',1)[1]!=auth['launch'].get('qos_preflight',{}).get('cluster'):
        raise ValueError('Unknown/foreign cluster acknowledgement')
    job=response.split(';',1)[0]
    D.write_json(output/'submission_receipt.json',dict(status='recorded',job=job,request=argv,authorizes_training=False))
    return job


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('plan','submit','review','status'),default='plan')
    p.add_argument('--campaign',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reviewed',action='store_true')
    a=p.parse_args(argv)
    if a.mode in ('review','status'):
        output=D.no_links(a.output)
        if output.parent!=D.no_links(ROOT/NAMESPACE):raise ValueError('Diagnostic namespace required')
        if a.mode=='status':
            print(json.dumps(dict(diagnostic_only=True,authorizes_training=False,
                receipt=D.read(output/'submission_receipt.json') if (output/'submission_receipt.json').exists() else None,
                unresolved_intent=(output/'submission_intent.json').exists() and not (output/'submission_receipt.json').exists(),
                report_present=(output/'report.json').exists()),indent=2));return 0
        # Invoke only the frozen diagnostic, using its recorded original interpreter.
        D.verify_diagnostic_files(output)
        env=environment();env['CUDA_VISIBLE_DEVICES']='';original=D.checked(output/'original_launch.json')
        subprocess.run([original['python'],'-B',str(output/'diagnose.py'),'--mode','review','--output',str(output)],env=env,check=True)
        return 0
    if a.campaign is None:p.error('--campaign required for plan/submit')
    auth=D.authenticate(a.campaign);output=output_path(a.output,Path(auth['campaign']))
    print(json.dumps(dict(preview_only=a.mode=='plan',diagnostic_only=True,authorizes_training=False,
        original_campaign=auth['campaign'],output=str(output),cases=D.CASES,arms=D.ARMS,
        request=request(output,auth['launch'])),indent=2),flush=True)
    if a.mode=='plan':return 0
    if not a.reviewed:p.error('Submission requires explicit --reviewed')
    if sys.platform!='linux' or not shutil.which('sbatch') or not shutil.which('sha256sum') or not Path(auth['launch']['python']).is_file():
        raise ValueError('Submit on Tigris using its original environment')
    changed=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--untracked-files=all','--',
        'scripts/diagnose_part_ev_sparse_code_precision.py','scripts/submit_part_ev_sparse_code_precision_diagnostic.py'],text=True)
    if changed.strip():raise ValueError('Commit/review the two diagnostic scripts before freezing; candidate/campaign sources stay unchanged')
    job=submit(output,auth)
    print(f'Diagnostic job: {job}\nReport: {output / "report.json"}\nNo production submission.');return 0


if __name__=='__main__':raise SystemExit(main())
