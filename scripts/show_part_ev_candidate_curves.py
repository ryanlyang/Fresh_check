"""Stdlib-only read-only validation curves for recorded SPORC training jobs.

Reads journals, production metadata, restart-index metadata and validation JSON
only. Never imports trainers or opens checkpoint, prediction or dataset payloads.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

FAMILIES={'part_ev_scalar_vector_sporc':'Scalar/vector',
          'part_ev_particle_field_sporc':'Particle-field',
          'part_ev_latent_forest_sporc':'Latent-forest',
          'part_ev_sparse_code_sporc':'Sparse-code',
          'part_ev_mixed_orthogonal_sporc':'Mixed-ortho',
          'part_ev_measurement_axial_half_sporc':'Axial-half',
          'part_ev_relational_compiled_sporc':'Rel-compiled'}
REFERENCE='part_ev_layerwise_ddp/layerwise_2g_20261029T162243Z'
RECIPE={'global_batch_size':512,'total_steps':1000000,'steps_per_epoch':20000,
        'validation_events_per_epoch':1280000}


def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read(path,*,sealed=False):
    if path.suffix!='.json' or path.stat().st_size>32*2**20:raise ValueError('Not bounded JSON metadata: '+str(path))
    raw=path.read_bytes();row=json.loads(raw)
    if sealed or isinstance(row,dict) and 'content_hash' in row:
        if not isinstance(row,dict) or row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):
            raise ValueError('Metadata checksum mismatch: '+str(path))
    return row,hashlib.sha256(raw).hexdigest()


def task_recipe(spec):
    tasks=[spec['task']] if 'task' in spec else spec['tasks']
    if len(tasks)!=1 or tasks[0]['seed']!=101:raise ValueError('Need exactly one seed-101 task')
    task=tasks[0];recipe=spec['recipes'][task['recipe']]
    if task['recipe']!='ranger_full_v1' or any(recipe.get(k)!=v for k,v in RECIPE.items()):
        raise ValueError('Different optimizer/batch/exposure/validation recipe')
    return task


def checked_row(path,check):
    row,sha=read(path)
    a=row.get('accuracy')
    if (not 1<=check<=50 or row.get('check')!=check or row.get('step')!=20000*check
        or row.get('events')!=1280000 or type(a) not in (float,int) or not math.isfinite(a) or not 0<=a<=1):
        raise ValueError('Invalid full-check accuracy/population: '+str(path))
    return row,sha


def reference_curve(campaign):
    spec,_=read(campaign/'campaign.json');task=task_recipe(spec)
    if task['architecture']!='state_layerwise' or spec['parameters'].get('state_layerwise')!=2327462:
        raise ValueError('Reference must be the full all-eight noncompact layerwise State-EV')
    run=campaign/'runs'/task['run_id']/'seed_101';rows={}
    for path in sorted((run/'validation').glob('check_*.json')):
        check=int(path.stem.split('_')[-1]);rows[check]=checked_row(path,check)[0]
    if not rows or set(rows)!=set(range(1,len(rows)+1)):raise ValueError('Reference history missing or not contiguous')
    return rows,run


def candidate_curve(campaign):
    spec,_=read(campaign/'production.json',sealed=True);task=task_recipe(spec)
    run=campaign/'production/runs'/task['run_id']/'seed_101';pointer=run/'restart_index.json'
    if not pointer.exists():return {},run
    index,_=read(pointer,sealed=True)
    if index.get('campaign')!=spec['content_hash']:raise ValueError('Restart metadata belongs to a different production')
    state=index['latest']['state'];refs=state['checks'];rows={}
    if len(refs)!=state['validated_checks']:raise ValueError('Committed validation count mismatch')
    for check,ref in enumerate(refs,1):
        if ref['file']!=f'validation/check_{check:02d}.json':raise ValueError('Noncanonical committed validation path')
        path=run/ref['file'];path.resolve().relative_to(run.resolve())
        row,sha=checked_row(path,check)
        if sha!=ref['sha256'] or row.get('production_sha256')!=spec['content_hash'] or row.get('task')!=task:
            raise ValueError('Committed validation identity/hash mismatch: '+str(path))
        rows[check]=row
    return rows,run


def locate(checkpoints,jobs):
    matches={job:{} for job in jobs}
    for family,label in FAMILIES.items():
        for path in sorted((checkpoints/family).glob('*/*_submissions.json')):
            journal,_=read(path)
            if not isinstance(journal,list):raise ValueError('Malformed submission journal: '+str(path))
            for row in journal:
                job=str(row.get('job',''));phase=row.get('phase','')
                if job in matches and row.get('status')=='recorded' and (phase=='train' or phase.startswith('train_')):
                    matches[job][path.parent]=(label,path.parent)
    result=[]
    for job,found in matches.items():
        if len(found)!=1:raise ValueError(f'Need one recorded SPORC campaign for job {job}; found {len(found)}')
        label,campaign=next(iter(found.values()));result.append((job,label,campaign))
    return result


def report(checkpoints,jobs,reference):
    baseline,source=reference_curve(reference);models=[]
    lines=[f'State-LW-EV reference: {source}']
    for job,label,campaign in locate(checkpoints,jobs):
        rows,run=candidate_curve(campaign);models.append((label,rows))
        lines.append(f'{label}: job {job}, {len(rows)}/50 committed checks; {run}')
    lines+=['',f'{"Check":>5} {"Update":>10} {"State-LW-EV %":>14}'+''.join(f'{label+" %":>17}{"dLW pp":>11}' for label,_ in models)]
    end=max((len(rows) for _,rows in models),default=0)
    for check in range(1,end+1):
        b=baseline.get(check)
        line=f'{check:5} {check*20000:10,}'+(f'{100*b["accuracy"]:14.4f}' if b else f'{"--":>14}')
        for _,rows in models:
            r=rows.get(check)
            line+=(f'{100*r["accuracy"]:17.4f}' if r else f'{"--":>17}')
            line+=(f'{100*(r["accuracy"]-b["accuracy"]):+11.4f}' if r and b else f'{"--":>11}')
        lines.append(line)
    if not end:lines.append('No committed candidate validation checks yet.')
    cutoff=min([len(baseline)]+[len(rows) for _,rows in models])
    if cutoff:
        best=lambda rows:max(rows[i]['accuracy'] for i in range(1,cutoff+1))
        base=best(baseline);lines+=['',f'Best through common completed check {cutoff}:',f'State-LW-EV: {100*base:.4f}%']
        lines += [f'{label}: {100*best(rows):.4f}% ({100*(best(rows)-base):+.4f} pp)' for label,rows in models]
    lines+=['','Positive dLW favors the candidate; -- means not recorded.',
        'Each check = 20,000 attempted updates, not a full dataset epoch.',
        'Seed 101, training-time 1.28M-jet validation; not full-5M or independent test results.',
        'Historical two-A100/SyncBN reference; displayed metadata does not establish complete runtime equivalence.',
        'Read-only committed metadata display, not a checkpoint/prediction audit. No jobs or payloads changed.']
    return '\n'.join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',nargs='+',required=True)
    parser.add_argument('--checkpoints',type=Path,default=Path(__file__).resolve().parents[1]/'checkpoints')
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args(argv)
    if len(set(args.jobs))!=len(args.jobs) or any(not j.isdigit() or int(j)<=0 for j in args.jobs):parser.error('Distinct positive job IDs required')
    try:print(report(args.checkpoints,args.jobs,args.reference or args.checkpoints/REFERENCE))
    except (OSError,ValueError,KeyError,TypeError) as error:parser.exit(1,f'Could not display curves: {error}\nNo files or jobs changed.\n')


if __name__=='__main__':main()
