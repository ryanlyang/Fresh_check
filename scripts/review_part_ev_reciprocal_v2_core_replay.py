#!/usr/bin/env python3
"""CPU-only analysis of the entire saved reciprocal-v2 core bank, no admission.

The candidate, frozen verifier and failed campaign are never modified. This
sidecar regenerates the existing CPU scalar reference with exactly its adopted
scale and tolerances, collecting failures instead of stopping at the first one.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

SCHEMA='reciprocal_v2_saved_core_replay_review_v1'
PACKAGE='part_ev_reciprocal_refinement_v2_sporc'


def failures(row,prefix=''):
    if isinstance(row,dict):
        if 'passed' in row:return [] if row['passed'] is True else [prefix]
        return sum((failures(v,prefix+'/'+str(k)) for k,v in row.items()),[])
    if isinstance(row,list):return sum((failures(v,prefix+'/'+str(k)) for k,v in enumerate(row)),[])
    return [prefix]


def bank_identity(core,bank):
    expected=core.cases()
    if (bank.get('policy')!=core.POLICY or bank.get('qualification_policy')!=core.QUALIFICATION
        or type(bank.get('loss_scale')) is not float or bank['loss_scale']!=core.LOSS_SCALE
        or bank.get('case_count')!=len(expected) or bank.get('dtype')!='torch.float16' or bank.get('device')!='cuda'
        or bank.get('replaces_original_gate') is not True or bank.get('authorizes_training') is not False
        or [tuple(r['case']) for r in bank.get('cases',[])]!=expected):
        raise ValueError('Complete ordered adopted-policy CUDA core bank required')
    return expected


def compare_case(core,raw,reference):
    import torch
    checks=core.comparisons(raw);observed=raw['roles']['scalar_amp']
    b=core.QUALIFICATION['scalar_force_output_outer']
    pairs=[(k,observed[k],reference[k]) for k in ('force','output')]
    pairs+=list(zip(core.NAMES,observed['gradients'],reference['gradients']))
    replay={name:core.compare(a,e,rtol=b['rtol'],atol=b['atol'],norm=True) for name,a,e in pairs}
    detail={}
    # Extra error localization never replaces or changes a whole-tensor gate.
    for name,a,e in pairs:
        if replay[name]['passed'] or a.shape!=e.shape or not bool(a.isfinite().all()&e.isfinite().all()):continue
        error=(a.double()-e.double()).abs().flatten();count=min(5,error.numel())
        indices=error.topk(count).indices
        detail[name]=[dict(flat_index=int(i),actual=float(a.flatten()[i]),reference=float(e.flatten()[i]),
            abs_error=float(error[i])) for i in indices]
    return dict(case=raw['case'],same_device_failures=failures(checks),cpu_replay_failures=failures(replay),
        same_device_checks=checks,cpu_replay=replay,largest_errors=detail)


def analyze(core,banks,load,reference):
    """Replays identical operands once per case, then checks both saved ranks."""
    expected=[bank_identity(core,b) for b in banks]
    if len(banks)!=2 or expected[0]!=expected[1]:raise ValueError('Both complete original rank banks required')
    records=[[],[]]
    for index,case in enumerate(expected[0]):
        cpu=reference(case)
        for rank,bank in enumerate(banks):
            ref=bank['cases'][index]['raw'];raw=load(rank,ref)
            if tuple(raw.get('case',()))!=case:raise ValueError('Core packet case identity changed')
            result=compare_case(core,raw,cpu);result.update(rank=rank,packet=ref)
            records[rank].append(result)
    return [dict(rank=i,case_count=len(rows),cases=rows) for i,rows in enumerate(records)]


def bind(run):
    import torch
    root=run/'source';sys.path.insert(0,str(root))
    context=importlib.import_module(PACKAGE+'.context').context();P=context.protocol
    core=importlib.import_module('part_ev_reciprocal_refinement_v2.core_probe')
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None):
            if not Path(module.__file__).resolve().is_relative_to(root):raise ValueError('Project import escaped frozen source: '+name)
    identity=P.verify_snapshot(run);launch=P.checked(run/'launch.json');spec=P.checked(run/'campaign.json');b=P.checked(run/'benchmark.json')
    if (launch.get('schema')!=PACKAGE+'_v1' or launch.get('output')!=str(run)
        or Path(sys.executable).resolve()!=Path(launch['python']).resolve()
        or launch.get('source_sha256')!=identity or spec.get('source_sha256')!=identity or b.get('source_sha256')!=identity
        or spec.get('launch_sha256')!=launch['content_hash'] or b.get('launch_sha256')!=launch['content_hash']
        or b.get('campaign_sha256')!=spec['content_hash'] or spec.get('science_sha256')!=launch.get('science_sha256')
        or b.get('science_sha256')!=spec.get('science_sha256')):
        raise ValueError('Original interpreter/source/launch/preparation/benchmark binding required')
    if importlib.metadata.version('torch')!=spec.get('environment',{}).get('packages',{}).get('torch'):
        raise ValueError('Installed Torch version differs from original preparation')
    proofs=b['checks']['independent']
    if [p.get('rank') for p in proofs]!=[0,1]:raise ValueError('Both original ordered rank proofs required')
    for rank,p in enumerate(proofs):
        if (p.get('world_size')!=2 or p.get('job_id')!=b.get('job_id') or p.get('gpu')!=b['runtime']['gpu']
            or p.get('root')!=f'probes/local_rank{rank}' or p.get('source_package')!=context.C.SOURCE_PACKAGE):
            raise ValueError('Original rank/job/GPU/source binding required')
    metadata={n:hashlib.sha256((run/n).read_bytes()).hexdigest() for n in ('launch.json','campaign.json','benchmark.json')}
    return torch,context,core,launch,spec,b,proofs,metadata


def summary(report):
    result=[]
    for rank in report['ranks']:
        rows=rank['cases'];worst={}
        for row in rows:
            for name,check in row['cpu_replay'].items():
                ratio=check.get('maximum_tolerance_ratio')
                if ratio is not None and (name not in worst or ratio>worst[name]['ratio']):
                    worst[name]=dict(case=row['case'],ratio=ratio)
        result.append(dict(rank=rank['rank'],cases=len(rows),
            same_device_failed_cases=[dict(case=r['case'],failures=r['same_device_failures']) for r in rows if r['same_device_failures']],
            cpu_replay_failed_cases=[dict(case=r['case'],failures=r['cpu_replay_failures'],
                comparisons={name:r['cpu_replay'][name] for name in r['cpu_replay'] if '/'+name in r['cpu_replay_failures']})
                for r in rows if r['cpu_replay_failures']],worst_cpu_replay=worst))
    return {k:report[k] for k in ('schema','complete','authorizes_training','changes_admission','job_id','torch','source_sha256')}|dict(ranks=result)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv);sys.dont_write_bytecode=True
    run=args.run.absolute();out=args.output.absolute()
    if run.resolve(strict=True)!=run or out.parent.resolve(strict=True)!=out.parent or out.is_symlink():
        raise ValueError('Canonical ordinary paths required')
    out.relative_to(run.parents[2]/'diagnostics')
    if out.exists():raise FileExistsError('Use a new sidecar report; no report or campaign is overwritten')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    print('[core replay] Importing/authenticating frozen source; cold imports may take time.',file=sys.stderr,flush=True)
    torch,context,core,launch,spec,b,proofs,before=bind(run);torch.set_num_threads(2)
    banks=[p['checks']['active_amp']['force_bank'] for p in proofs]
    rows=analyze(core,banks,lambda rank,ref:context.source('packets').load(run/proofs[rank]['root'],ref),
        lambda case:core.role(case,torch.device('cpu'),scalar=True,amp=True))
    if before!={n:hashlib.sha256((run/n).read_bytes()).hexdigest() for n in before} or context.protocol.verify_snapshot(run)!=launch['source_sha256']:
        raise ValueError('Original evidence/source changed during read-only review')
    report=dict(schema=SCHEMA,complete=True,authorizes_training=False,changes_admission=False,job_id=b['job_id'],
        run=str(run),source_sha256=launch['source_sha256'],torch=torch.__version__,python=sys.version,device='CPU_only_saved_CUDA_packet_review',
        qualification=core.QUALIFICATION,metadata_sha256=before,ranks=rows,
        prepared_environment=spec['environment'],
        note='Exact adopted CPU scalar program and bounds, no new acceptance rule. All cases collected despite numerical failures. '
             'No classifier, optimizer, JetClass event, new CUDA work or Slurm operation. Failed benchmark remains failed.')
    with out.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(dict(summary(report),report=str(out)),indent=2,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
