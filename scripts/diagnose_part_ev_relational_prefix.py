#!/usr/bin/env python3
"""Exact archived prefix/optional compiler checks with durable stages and stacks."""
import argparse
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
import time


def policy():
    spec=importlib.util.spec_from_file_location('_rel_prefix_policy',Path(__file__).with_name('part_ev_relational_prefix_policy.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--campaign',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
    args=a.parse_args(argv);P=policy();output=P.canonical(args.output)
    request=P.checked(output/'request.json');stage=request.get('diagnostic_stage','prefix');decl=P.declaration(stage)
    P.require(request['schema']==decl['schema'] and request['declaration']==decl,'Bound diagnostic stage changed')
    rank=int(os.environ['RANK']);job=os.environ['SLURM_JOB_ID']
    P.require(os.environ.get('WORLD_SIZE')=='2' and os.environ.get('LOCAL_RANK')==str(rank),'Exactly two same-node torchrun ranks required')
    P.require(int(os.environ.get('SLURM_CPUS_PER_TASK','0'))==decl['cpus'],'Original eight-CPU allocation required')
    with P.Trace(output,rank,job,dict(campaign=str(args.campaign),authenticated=False),decl=decl) as trace:
        result=None;sampler=None;identity=None;compiled=None;profile=None;partitioner=None
        try:
            with trace.stage('archived_source_authentication'):
                identity=P.authenticate(args.campaign);P.validate_bundle(output,identity)
                trace.authority=identity['authority']
            with trace.stage('archived_imports'):
                sys.path.insert(0,identity['source'])
                from part_ev_relational_compiled_sporc.context import context
                from part_ev_relational_compiled_sporc import protocol as archive
                from part_ev_relational_compiled_sporc.execution import configure,Session
                configure(output,rank,2)
            with trace.stage('archived_load_and_environment'):
                spec=archive.load(args.campaign,worker=True);launch=archive.load_launch(args.campaign,worker=True)
                P.require(spec['content_hash']==identity['authority']['campaign_sha256'],'Prepared authority changed')
            ctx=context();R=ctx.runtime
            with trace.stage('cuda_nccl_setup'):
                actual_rank,world,device,gpu=R.setup(launch,training=True)
                P.require(actual_rank==rank and world==2,'CUDA rank identity changed')
                trace.record('observed','cuda_runtime',gpu=gpu,peers=getattr(R,'PEERS',[]))
            end=float(os.environ['SLURM_JOB_END_TIME']);P.require(end>time.time(),'Allocation already ended')
            R.DEADLINE=time.monotonic()+min(decl['walltime_minutes']*60-60,end-time.time()-60)
            # No replacement sampler, optimizer, fixture or computation is used.
            # A snapshot of stacks survives even a call that cannot poll STOP.
            with Session(output) as session:
                ctx.execution=session
                from part_ev_relational_template.diagnostics import HostSampler
                with trace.stage('original_host_sampler_start'):sampler=HostSampler().start()
                with trace.stage('exact_eager_independent_prefix'),session.eager_reference():
                    result=P.independent(trace,ctx.verification,R,device,rank,world,
                        output=output,spec=spec,gpu=gpu,job_id=job)
                if stage in ('compiler','partitioner'):
                    def checkpoint(name,proof):
                        path=output/f'rank_{rank}_{name}.json'
                        P.require(not path.exists(),'Existing intermediate diagnostic proof must be preserved')
                        P.write(path,P.hashed(dict(schema=decl['schema'],diagnostic_stage=stage,
                            authorizes_training=False,production_submission=False,authority=identity['authority'],
                            request_sha256=P.sha(output/'request.json'),job_id=job,rank=rank,proof=proof)))
                    checkpoint('prefix_result',result)
                    guard=P.partitioner_policy().overlay() if stage=='partitioner' else nullcontext()
                    try:
                        with guard as partitioner:
                            if partitioner is not None:
                                import copy
                                trace.record('observed','partitioner.applied',proof=copy.deepcopy(partitioner))
                            with trace.stage('compiler_qualification'):
                                compiled=P.compiler(trace,ctx,spec,device,rank,world,session)
                            checkpoint('compiler_checks',compiled)
                            from part_ev_relational_compiled_sporc.benchmark import compiled_profile
                            with trace.stage('full_capacity_compiled_profile'):
                                profile=P.full_profile(trace,ctx,compiled_profile,device,rank,world,session)
                            checkpoint('compiled_profile',profile)
                    finally:
                        if partitioner is not None:checkpoint('partitioner_overlay',partitioner)
                with trace.stage('original_host_sampler_stop'):host=sampler.stop();sampler=None
            with trace.stage('source_recheck'):
                P.require(P.authenticate(args.campaign)['authority']==identity['authority'],'Archive changed during diagnostic')
                P.validate_bundle(output,identity)
            P.write(output/f'rank_{rank}_result.json',P.hashed(dict(schema=decl['schema'],diagnostic_stage=stage,
                diagnostic_prefix_complete=True,authorizes_training=False,production_submission=False,
                diagnostic_compiler_complete=True if stage in ('compiler','partitioner') else None,
                authority=identity['authority'],request_sha256=P.sha(output/'request.json'),job_id=job,rank=rank,
                gpu=gpu,host=host,checks=result,compiler_checks=compiled,compiled_profile=profile,
                partitioner_overlay=partitioner,scope=decl['scope'])))
        except BaseException as error:
            # Rank-local failure publication never waits for a failed peer.
            P.write(output/f'rank_{rank}_failure.json',P.hashed(dict(schema=decl['schema'],diagnostic_stage=stage,
                diagnostic_prefix_complete=result is not None,
                compiler_qualification_complete=compiled is not None,compiled_profile_complete=profile is not None,
                diagnostic_compiler_complete=False if stage in ('compiler','partitioner') else None,
                authorizes_training=False,production_submission=False,
                authority=trace.authority,job_id=job,rank=rank,partitioner_overlay=partitioner,
                error=type(error).__name__+': '+str(error)[:8192])))
            raise
        finally:
            if sampler is not None:
                with trace.stage('original_host_sampler_cleanup'):sampler.stop()
            if 'torch.distributed' in sys.modules:
                dist=sys.modules['torch.distributed']
                if dist.is_initialized():
                    with trace.stage('distributed_cleanup'):dist.destroy_process_group()
    return 0


if __name__=='__main__':raise SystemExit(main())
