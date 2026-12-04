#!/usr/bin/env python3
"""Plan/queue support evaluation continuation, never retraining or benchmarking."""
import argparse
import json
from pathlib import Path
import platform
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_rts_eval_recovery import protocol as P,submission as S
ROOT=Path(__file__).resolve().parents[1]


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('plan','submit','review','dispatch'),required=True)
    p.add_argument('--campaign',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--evaluate-hours',type=int,default=4);p.add_argument('--reviewed',action='store_true')
    a=p.parse_args(argv)
    if a.mode in ('submit','dispatch') and not a.reviewed:p.error('Explicit --reviewed required')
    if (a.mode in ('plan','submit'))!=(a.campaign is not None):p.error('Fresh plan/submission requires --campaign; later modes use frozen output')
    if not 1<=a.evaluate_hours<=24:p.error('Evaluation hours must be 1..24')
    if a.output!=a.output.resolve() or a.output.parent!=ROOT/'checkpoints/part_ev_rts_eval_recovery':p.error('Use a canonical new recovery registry output')
    if a.campaign and (a.campaign!=a.campaign.resolve() or a.campaign.parent!=ROOT/'checkpoints/part_ev_rts_tigris'):p.error('Use the original canonical Tigris support campaign')
    return a


def launch(a):
    if platform.system()!='Linux' or platform.machine()!='aarch64':raise ValueError('Run on Tigris ARM')
    if a.mode in ('review','dispatch'):
        saved=P.load(a.output)
        print(S.command([saved['python'],'-B',a.output/'source/scripts/run_part_ev_rts_eval_recovery.py',
            '--phase',a.mode,'--output',a.output],env=P.environment(saved['python'])));return
    evidence=P.inspect(a.campaign);fixed=evidence['fixed']
    if fixed['repo']!=str(ROOT) or a.evaluate_hours>fixed['max_evaluate_hours']:raise ValueError('Foreign repository or evaluation ceiling exceeded')
    if evidence['report_complete']:raise ValueError('Original report already exists')
    phases=['report'] if evidence['evaluation_complete'] else ['evaluate','report']
    print(json.dumps(dict(campaign=str(a.campaign),completed_files=evidence['completed_files'],total_files=50,
        phases=phases,evaluation_hours=a.evaluate_hours,report_hours=1,training_jobs=0,benchmark_jobs=0),indent=2),flush=True)
    if a.mode=='plan':print('Read-only hashes/sidecars checked. Nothing queued or changed.');return
    proposal=dict(schema=P.SCHEMA,repo=str(ROOT),campaign=str(a.campaign),output=str(a.output),python=fixed['python'],
        hours=a.evaluate_hours,reviewed=True,phases=phases,evidence=evidence)
    S.freeze(ROOT,a.output,proposal)
    print(S.command([fixed['python'],'-B',a.output/'source/scripts/run_part_ev_rts_eval_recovery.py',
        '--phase','dispatch','--output',a.output],env=P.environment(fixed['python'])))


if __name__=='__main__':launch(parse())
