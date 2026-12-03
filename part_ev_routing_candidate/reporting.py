"""Routing-only audited report and read-only sidecar/log status."""
import json
from pathlib import Path
import re
import subprocess
from . import protocol as P


def report(output,spec,engine,backend):
    from part_ev_message_study.controls import validate_evaluation
    output=Path(output);trained=engine.audit_training(output,spec,'routing')
    metrics=backend.E.classification_metrics
    result,_=validate_evaluation(output/'production',spec,P.TASK,trained,recompute=metrics)
    row=P.hashed(dict(complete=True,campaign_sha256=spec['content_hash'],benchmark=spec['benchmark'],
        benchmark_sha256=spec['benchmark_sha256'],source_sha256=spec['source_sha256'],
        controller_source_sha256=spec['controller_source_sha256'],model=result,
        production_arms=['routing'],new_control_trained=False,independent_test=False,
        resources=spec['resources'],costs=spec['models'][0],
        note='Routing only; no new control was trained. Single seed; 5M validation overlaps checkpoint selection. No paired-control or independent-test claim.'))
    directory=output/'production/reports';directory.mkdir(parents=True,exist_ok=True)
    m=result['metrics'];lines=['# Routing-only full-schedule results','',row['note'],'',
        f"Accuracy: {100*m['accuracy']:.4f}%; macro OVO AUC: {m['macro_auc_ovo']:.6f}; selected check: {result['best_check']}.",'',
        '| Check | Updates | Accuracy (%) |','|---:|---:|---:|']
    for check in result['validation_checks']:lines.append(f"| {check['check']} | {check['step']:,} | {100*check['accuracy']:.4f} |")
    lines+=['','## QCD rejection','','ZB means zero accepted QCD jets; counts and intervals remain in JSON.','',
        '| Signal | Efficiency | Rejection |','|---|---:|---:|']
    for signal,targets in m['qcd_rejection'].items():
        for target,entry in targets.items():
            value='ZB' if entry['rejection'] is None else f"{entry['rejection']:.2f}"
            lines.append(f'| {signal} | {100*float(target):g}% | {value} |')
    (directory/'routing_candidate_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    P.write(directory/'routing_candidate_report.json',row)
    return row


def status(output):
    output=Path(output);run=output/'production/runs'/P.TASK['run_id']/'seed_101'
    checks=[P.read(p) for p in sorted((run/'validation').glob('check_*.json'))]
    step=max((r['step'] for r in checks),default=0)
    for path in (output/'logs').glob('evdrc_train_*.out'):
        for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
            if not line.startswith('{'):continue
            try:row=json.loads(line)
            except json.JSONDecodeError:continue
            if row.get('stage')=='training' and row.get('task')==P.TASK:step=max(step,row['step'])
    jobs=[]
    for path in sorted(output.glob('*_submissions.json')):jobs.extend(P.read(path))
    ids={r['job'] for r in jobs if r.get('status')=='recorded' and re.fullmatch(r'\d+',r.get('job',''))}
    scheduler='No recorded jobs'
    if ids:
        try:scheduler=subprocess.check_output(['squeue','--jobs='+','.join(sorted(ids)),'--noheader',
            '--format=%i|%T|%j|%M|%l|%R'],text=True,stderr=subprocess.STDOUT,timeout=30).strip()
        except (OSError,subprocess.SubprocessError) as exc:scheduler='Unavailable: '+str(exc)
    complete=(run/'training_complete.json').exists();target=min(len(checks)+1,50)*20000
    awaiting_validation=not complete and len(checks)<50
    return dict(checks=checks,last_logged_or_validated_update=step,training_complete_marker=complete,
        evaluation_complete_marker=(run/'full_validation/metrics.json').exists(),
        next_check=len(checks)+1 if awaiting_validation else None,
        percent_to_next_validation_boundary=100*max(0,min(1,(step-target+20000)/20000)) if awaiting_validation else None,
        validation_pending=awaiting_validation and step>=target,jobs=jobs,scheduler=scheduler,
        note='Read-only sidecars/logs, not a checkpoint/hash audit. Validation itself has no live percentage.')
