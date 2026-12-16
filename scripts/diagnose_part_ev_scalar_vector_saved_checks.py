#!/usr/bin/env python3
"""Read-only CPU reconstruction of saved SV correctness checks; never admission.

Reads JSON, frozen source bytes and pickle-free disposable numerical packets.
Does not open ROOT/event data, run models, update optimizers or contact Slurm.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def records(campaign,*,repo=ROOT):
    from part_ev_scalar_vector import protocol as P,config as C
    output=Path(campaign).resolve(strict=True)
    expected=P.owned(repo,'checkpoints/part_ev_scalar_vector/'+output.name)
    if output!=expected.resolve():raise ValueError('Use an owned scalar/vector Tigris campaign')
    for name in ('launch.json','source_manifest.json','source','campaign.json','benchmark.json'):
        P.owned(output,name)
    launch=P.load_launch(output)  # Snapshot/checksum/location only; no data or live environment reads.
    spec=P.checked(P.owned(output,'campaign.json'))
    row=P.checked(P.owned(output,'benchmark.json'))
    fixed=dict(schema=C.SCHEMA,launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science=C.SCIENCE,science_sha256=C.science_hash(),parameters=C.COUNTS,tasks=[C.TASK],
        recipes={'ranger_full_v1':C.recipe()},policy=C.POLICY,parity=C.PARITY,resources=C.PLATFORM,
        amp_gradient_policy=C.AMP_GRADIENT_POLICY,restart_probe_policy=C.RESTART_PROBE_POLICY,
        authorizes_training=False)
    if any(spec.get(k)!=v for k,v in fixed.items()):raise ValueError('Prepared correctness authority changed')
    identities=dict(schema=C.SCHEMA,campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],
        source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256'],
        data_contents_sha256=spec['data_contents_sha256'],environment_sha256=P.digest(spec['environment']))
    if any(row.get(k)!=v for k,v in identities.items()):raise ValueError('Saved benchmark identity changed')
    runtime=row['runtime'];gpu=runtime['gpu']
    if (runtime['platform']!='tigris' or runtime['resources']!=C.PLATFORM or runtime['global_batch']!=512
            or runtime['tf32'] is not False or runtime['cudnn_benchmark'] is not False
            or 'GH200' not in gpu['name']):raise ValueError('Saved one-GH200 runtime identity changed')
    # These are archived hardware identities, not a claim to inspect a live GPU.
    return output,spec,row,dict(frozen_source_sha256=launch['source_sha256'],
        frozen_validator_sha256=P.sha(P.owned(output,'source/part_ev_scalar_vector/evidence.py')),
        current_validator_sha256=P.sha(ROOT/'part_ev_scalar_vector/evidence.py'))


def diagnose(campaign,*,threads=2):
    if type(threads) is not int or not 1<=threads<=4:raise ValueError('Use 1 to 4 CPU threads')
    report=dict(schema='scalar_vector_saved_checks_diagnostic_v1',diagnostic_only=True,
        authorizes_training=False,execution='cpu_saved_numerical_evidence_only',
        scope='correctness_records_only',correctness_revalidation_passed=False,
        root_event_payloads_opened=False,independent_test_opened=False,optimizer_updates=0,
        excluded=['timing_arms','memory','runtime_recommendation','live_environment',
                  'Slurm_authentication','complete_benchmark_admission'],errors=[])
    old_visible=os.environ.get('CUDA_VISIBLE_DEVICES');old_threads=None
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        import torch
        from part_ev_scalar_vector import evidence as E
        old_threads=torch.get_num_threads();torch.set_num_threads(threads)
        output,spec,row,identity=records(campaign)
        report.update(identity,campaign=str(output),original_job_id=row['job_id'],
            saved_benchmark_complete=row.get('complete'),original_error=row.get('error'))
        # Do not set complete=True, invoke summarize, or publish any authority.
        E.validate_checks(row['checks'],spec,packet_root=output,job_id=str(row['job_id']),gpu=row['runtime']['gpu'])
        report.update(correctness_revalidation_passed=True,revalidated_checks=sorted(row['checks']))
    except Exception as error:
        report['errors'].append(type(error).__name__+': '+str(error))
    finally:
        if old_threads is not None:torch.set_num_threads(old_threads)
        if old_visible is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        else:os.environ['CUDA_VISIBLE_DEVICES']=old_visible
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args(argv)
    report=diagnose(args.campaign,threads=args.threads)
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0 if report['correctness_revalidation_passed'] else 1


if __name__=='__main__':raise SystemExit(main())
