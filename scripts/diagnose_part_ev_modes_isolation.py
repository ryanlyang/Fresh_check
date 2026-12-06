#!/usr/bin/env python3
"""Separately frozen isolation worker; original scientific code stays read-only."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_modes_isolation import protocol as P


def diagnostic(output):
    output=P.canonical(output);started=time.monotonic();plan=P.load_plan(output)
    campaign=Path(plan['campaign'])
    if Path(P.__file__).resolve()!=output/'source/part_ev_modes_isolation/protocol.py':
        raise ValueError('Use the frozen isolation worker')
    # No scientific packages may be imported before this authenticated path.
    if any(n in sys.modules for n in ('torch','part_ev_modes','part_ev_fullscale','part_ev_state_compare')):
        raise ValueError('Scientific imports occurred before frozen donor selection')
    sys.path.insert(0,str(campaign/'source'))
    from part_ev_modes import runtime as R,verification as V,restart as S,protocol as donor,config as C,oracles,head
    from part_ev_fullscale import checkpoint
    from part_ev_screen import precision
    from part_ev_state_compare import model as state_model
    from part_ev_modes_isolation import engine as E
    import torch
    import torch.distributed as dist
    for module in (R,V,S,donor,C,oracles,head,checkpoint,precision,state_model):
        if not Path(module.__file__).resolve().is_relative_to(campaign/'source'):
            raise ValueError('Isolation imported live/foreign scientific source')
    if not Path(E.__file__).resolve().is_relative_to(output/'source'):
        raise ValueError('Isolation engine did not come from its own snapshot')
    spec,_,_=P.donor(campaign);launch=donor.load_launch(campaign,worker=True)
    if (donor.runtime_environment()!=launch['environment'] or donor.torch_source_identity()!=spec['torch_sources']
            or C.science_hash()!=spec['science_sha256'] or C.PARITY!=spec['parity']):
        raise ValueError('Donor environment/source/numerical contract changed')
    rank,world,device,gpu=R.setup(launch,training=True)
    R.DEADLINE=min(R.DEADLINE,started+P.POLICY['walltime_seconds']-P.POLICY['shutdown_margin_seconds'])
    if 'SLURM_JOB_END_TIME' in os.environ:
        R.DEADLINE=min(R.DEADLINE,time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-300))
    def stop():
        if R.stopping(device,world):raise TimeoutError('Isolation stopped/deadline; no admission')
    def save(path,row):
        encoded=json.dumps(row,allow_nan=False)
        used=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        if used+len(encoded.encode('utf-8'))*2>P.POLICY['output_budget_bytes']:
            raise OSError('Isolation output budget reached; no donor files removed')
        P.write_new(path,row)
    try:
        phases=[]
        for traced in (False,True):
            fixtures=P.POLICY['fixtures'][:1] if traced else P.POLICY['fixtures']
            for fixture in fixtures:
                for amp in (False,True):
                    stop();print(json.dumps(dict(stage='modes_isolation',rank=rank,amp=amp,fixture=fixture,traced=traced)),flush=True)
                    row=E.experiment(R,V,S,device,rank,world,capture=checkpoint.capture_rank_state,
                        restore=checkpoint.restore_rank_state,precision=precision.model_precision,
                        particles=fixture['particles'],amp=amp,traced=traced,stop=stop)
                    R.all_call(lambda:save(output/f'phase_{len(phases)}_rank_{rank}.json',row),world)
                    phases.append(E.concise(row));gc.collect();torch.cuda.empty_cache()
        P.load_plan(output)
        result=dict(complete=True,rank=rank,world_size=world,gpu=gpu,phases=phases,
            elapsed_seconds=time.monotonic()-started,torch=torch.__version__,cuda=torch.version.cuda,
            original_parity=C.PARITY,optimizer_steps=0,root_data_opened=False,
            authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False)
        R.all_call(lambda:save(output/f'rank_{rank}.json',result),world)
        ranks=R.gather(result,world)
        report=dict(complete=True,campaign=str(campaign),campaign_sha256=plan['campaign_sha256'],policy=P.POLICY,
            ranks=ranks,authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,
            note='Complete means evidence collected, not parity approval. Synthetic fixed fixtures only; '
            'no optimizer updates or ROOT reads. All four variants restore weights/buffers/rank RNG/trimmers. '
            'Forward-stage hooks retain activations and can affect allocator/kernel scheduling. '
            'This does not reconstruct the failed benchmark warmup history or waive any production gate.')
        R.root_call(lambda:save(output/'report.json',report),rank,world)
        if rank==0:print(json.dumps(report,indent=2),flush=True)
    except Exception as exc:
        row=dict(complete=False,rank=rank,error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),
            authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False)
        if not (output/f'error_rank_{rank}.json').exists():P.write_new(output/f'error_rank_{rank}.json',row)
        raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    diagnostic(parser.parse_args().output)
