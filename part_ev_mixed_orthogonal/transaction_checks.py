"""Independently inspect retained raw software-fault witnesses, never green flags."""
from pathlib import Path
import torch
from . import protocol as P
from .retention import CheckpointStore,state_summary
from .config import TASK

def validate_retention(row,output):
    root=P.owned(output,'probes/transactions')
    latest=CheckpointStore(root,'probe').load()
    if latest['state']['step']!=3 or float(latest['model']['x'])!=3 or len(list((root/'restart').glob('*.pt')))!=2:
        raise ValueError('Raw restart retention/uncommitted-generation witness')
    points=('before_payload','after_payload','before_pointer','after_pointer','after_reclaim')
    if set(row['validation_crash_points'])!=set(points):raise ValueError('Transaction fault coverage')
    for point in points:
        location=P.owned(root,point);store=CheckpointStore(location,'transaction');payload=store.load()
        count=int(point in ('after_pointer','after_reclaim'));state=payload['state']
        if state['validated_checks']!=count or state['step']!=20000 or state['phase']!=('train' if count else 'validation_pending'):
            raise ValueError('Raw validation commit-point witness')
        for relative in ('selected/check_01.pt','validation/check_01.json'):
            if P.owned(location,relative).exists()!=bool(count):raise ValueError('Raw orphan/referenced selection witness')
        if len(list((location/'restart').glob('*.pt')))!=1+count:raise ValueError('Raw fault generation retention')
    location=root/'completion';store=CheckpointStore(location,'a'*64);payload=store.load();done=P.checked(location/'training_complete.json')
    from .engine import verify_history
    checks=verify_history(location,payload['state'],{'content_hash':'a'*64},complete=True)
    if (len(checks)!=50 or done['task']!=TASK or done['state']!=state_summary(payload['state'])
            or done['restart_index_sha256']!=P.sha(store.pointer)
            or done['best_checkpoint_sha256']!=P.sha(location/'best_model_val.pt')
            or P.sha(location/'selected/check_50.pt')!=P.sha(location/'best_model_val.pt')):
        raise ValueError('Raw synthetic full-completion/finalizer witness')
    # This is explicitly a synthetic gate test; the candidate's actual S4
    # requires full production authority, model/Ranger state and allocations.
    if row['fixture']!='synthetic_transaction_metadata_not_training_results':raise ValueError('Probe cannot claim training exposure')

def validate_submission(row,output,spec):
    from .submission import journal
    if row['source_sha256']!=spec['source_sha256']:raise ValueError('Submission proof source changed')
    root=P.owned(output,'probes/controller');rows=journal(root,'pipeline')
    phases=['prepare','benchmark','summary','dispatch']
    if len(rows)!=4 or [r['phase'] for r in rows]!=phases or any(r['status']!='recorded' for r in rows):raise ValueError('Raw prequeued-dispatch journal')
    if len({r['job'] for r in rows})!=4:raise ValueError('Raw duplicate allocation witness')
    for i,entry in enumerate(rows):
        deps=[v for v in entry['request'] if v.startswith('--dependency=')]
        expected=[] if i==0 else ['--dependency='+('afterany:' if i==2 else 'afterok:')+rows[i-1]['job']]
        if deps!=expected:raise ValueError('Raw initial dependency witness')
    uncertain=P.read(P.owned(root,'unknown/pipeline_submissions.json'))
    if len(uncertain)!=1 or uncertain[0]['phase']!='prepare' or uncertain[0]['status']!='unknown':raise ValueError('Raw durable unknown/no-retry witness')
    intent=uncertain[0]
    if intent.get('intent_sha256')!=P.digest({k:intent[k] for k in ('phase','request','cluster','launch_sha256')}):raise ValueError('Raw unknown intent integrity')
    if row['fixture']!='fake_slurm_controller_only_not_hardware_or_scheduler_proof':raise ValueError('Fake scheduler cannot claim actual admission')
