"""Cold-subprocess audit of the ORIGINAL frozen worker; no scientific rebinding."""
import json
import os
from pathlib import Path
import subprocess
from part_ev_fullscale.protocol import digest,file_sha256 as sha,read_json as read,write_json as write,file_lock

SCHEMA='evrts_support_evaluation_recovery_v1'
PYTHON='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python'


def hashed(row):return dict(row,content_hash=digest(row))
def checked(path):
    row=read(path)
    if row!=hashed({k:v for k,v in row.items() if k!='content_hash'}):raise ValueError('Recovery checksum changed')
    return row


def environment(python,*,source=None):
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','NCCL_','TORCH_NCCL_'))}
    for k in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE',
        'MASTER_ADDR','MASTER_PORT','CUDA_VISIBLE_DEVICES','PYTHONPATH','EVRTS_STOP_FILE'):
        env.pop(k,None)
    binary=Path(python).parent
    env.update(PATH=str(binary)+os.pathsep+env.get('PATH',''),LD_LIBRARY_PATH=str(binary.parent/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH',''),
        PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    if source:env['PYTHONPATH']=str(source)
    return env


# A NEW process is essential: the original donor forbids scientific imports
# from a live checkout. No recovery module is imported into that interpreter.
INSPECTOR=r'''
import json,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve(strict=True)
sys.path.insert(0,str(root/'source'))
from part_ev_rts_tigris import protocol as P,submission as S
if any(Path(module.__file__).resolve()!=root/'source/part_ev_rts_tigris'/name for module,name in ((P,'protocol.py'),(S,'submission.py'))):
    raise ValueError('Original frozen protocol/submission required')
launch=P.launch_config(root)
if launch['model_kind']!='support':raise ValueError('Support evaluation recovery only')
plan=P.load_production(root)
from part_ev_rts_tigris import production as E
if Path(E.__file__).resolve()!=root/'source/part_ev_rts_tigris/production.py':raise ValueError('Original frozen production engine required')
trained=E.audit_training(root/'production',plan)
P.check_storage(launch,production=True)  # Preserve original admission/storage gates.
owner=root.parent/(P.digest(dict(model='support',donor=launch['admission']['donor']['content_hash']))+'.production-owner.json')
if P.read(owner)!=dict(output=str(root),campaign_sha256=plan['content_hash']):raise ValueError('Original production owner changed')
jobs=S.ledger(root,'production');intent=P.read(root/'production_intent.json')
if (set(jobs)!={'train','evaluate','report'} or intent.get('status')!='recorded'
    or intent.get('phase')!='report' or intent.get('job')!=jobs['report']):raise ValueError('Original chain uncertain')
run=P.run_directory(root/'production',plan);directory=run/'full_validation'
selection=root/'production/selection/locked_checkpoints.json'
expected=dict(campaign_sha256=plan['content_hash'],checkpoints=[dict(task=plan['task'],
    checkpoint=str((run/'best_model_val.pt').resolve()),sha256=trained['checkpoint_sha256'])])
if P.read(selection)!=expected:raise ValueError('Accuracy-selected checkpoint lock changed')
records=sorted(plan['inventory']['splits']['val']['files'],key=lambda r:r['name'])
if len(records)!=50 or sum(r['num_entries'] for r in records)!=5000000:raise ValueError('Full 5M validation required')
import numpy as np
cache={};committed=0;counts=np.zeros(10,dtype=np.int64)
allowed={f'file_{i:03d}'+suffix for i in range(50) for suffix in ('.json','.npz')}
if any(p.name not in allowed for p in directory.glob('file_*')):raise ValueError('Unexpected evaluation chunks')
for i,record in enumerate(records):
    data=directory/f'file_{i:03d}.npz';sidecar=data.with_suffix('.json')
    if not sidecar.exists():continue  # Uncommitted output is recomputed by the original engine.
    saved=P.read(sidecar)
    contract=dict(campaign_sha256=plan['content_hash'],checkpoint_sha256=trained['checkpoint_sha256'],
        file=record,entry_start=0,entry_stop=record['num_entries'])
    if saved.get('contract')!=contract or not data.is_file() or saved.get('sha256')!=P.sha(data):raise ValueError('Committed chunk identity/hash changed')
    with np.load(data,allow_pickle=False) as row:
        y,x=row['labels'],row['logits']
        if (y.shape!=(record['num_entries'],) or x.shape!=(record['num_entries'],10)
            or not np.issubdtype(y.dtype,np.integer) or not np.isfinite(x).all()
            or np.any(y<0) or np.any(y>=10)):raise ValueError('Malformed cached predictions')
        counts+=np.bincount(y,minlength=10)
    committed+=1
    for p in (data,sidecar):cache[str(p.relative_to(root))]=P.sha(p)
metrics=directory/'metrics.json'
if metrics.exists():
    m=P.read(metrics)
    if (committed!=50 or m.get('campaign_sha256')!=plan['content_hash'] or m.get('checkpoint_sha256')!=trained['checkpoint_sha256']
        or m.get('task')!=plan['task'] or m['metrics']['events']!=5000000 or not np.array_equal(counts,np.full(10,500000))):
        raise ValueError('Incomplete/corrupt evaluation marker')
paths=['launch.json','campaign.json','benchmark.json','summary.json','production.json','production/campaign.json',
    'production_job_ids.tsv','production_intent.json',str(selection.relative_to(root)),
    str((run/'training_complete.json').relative_to(root)),str((run/'best_model_val.pt').relative_to(root)),str((run/'optimizer.json').relative_to(root))]
fixed=dict(campaign=str(root),repo=launch['repo'],python=launch['python'],account=launch['account'],
    production_sha256=plan['content_hash'],checkpoint_sha256=trained['checkpoint_sha256'],
    source_sha256=P.digest(launch['source']),files={n:P.sha(root/n) for n in paths},jobs=jobs,
    max_evaluate_hours=launch['max_evaluate_hours'])
print(json.dumps(dict(fixed=fixed,cache=cache,completed_files=committed,total_files=50,
    evaluation_complete=metrics.exists(),report_complete=any((root/'production/reports').glob('*.json')))))
'''


def inspect(campaign):
    campaign=Path(campaign);row=checked(campaign/'launch.json');python=row['python']
    if Path(python).resolve()!=Path(PYTHON).resolve():raise ValueError('Original pinned Tigris interpreter required')
    text=subprocess.check_output([python,'-B','-c',INSPECTOR,str(campaign)],text=True,env=environment(python,source=campaign/'source'))
    return json.loads(text)


def verify_evidence(launch,current):
    saved=launch['evidence']
    if saved['fixed']!=current['fixed']:raise ValueError('Frozen production, selected checkpoint or original chain changed')
    if any(current['cache'].get(n)!=h for n,h in saved['cache'].items()):raise ValueError('Previously committed evaluation chunks changed')
    if current['completed_files']<saved['completed_files']:raise ValueError('Evaluation progress moved backwards')


def load(output):
    output=Path(output).resolve(strict=True);row=checked(output/'launch.json')
    campaign=Path(row['campaign']);repo=Path(row['repo'])
    if (row.get('schema')!=SCHEMA or row.get('output')!=str(output) or output.parent!=repo/'checkpoints/part_ev_rts_eval_recovery'
        or campaign.parent!=repo/'checkpoints/part_ev_rts_tigris' or campaign!=campaign.resolve()
        or row.get('phases')!=(['report'] if row['evidence']['evaluation_complete'] else ['evaluate','report'])
        or row.get('python')!=row['evidence']['fixed']['python'] or row['evidence']['fixed']['repo']!=str(repo)
        or row['evidence']['fixed']['campaign']!=str(campaign) or row.get('reviewed') is not True
        or type(row.get('hours')) is not int or not 1<=row['hours']<=min(24,row['evidence']['fixed']['max_evaluate_hours'])):
        raise ValueError('Evaluation/report-only recovery contract changed')
    manifest=read(output/'source_manifest.json')
    actual={p.relative_to(output/'source').as_posix():sha(p) for p in (output/'source').rglob('*') if p.is_file()}
    if any(p.is_symlink() for p in (output/'source').rglob('*')) or actual!=manifest or digest(manifest)!=row['source_sha256']:
        raise ValueError('Frozen recovery controller changed')
    return row
