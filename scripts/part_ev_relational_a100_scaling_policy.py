"""Fixed, non-admitting same-node 2/4-A100 benchmark and conditional costs."""
import importlib.util
import json
import math
from pathlib import Path
import shutil

def local(name):
    spec=importlib.util.spec_from_file_location('_a100_policy_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

B=local('part_ev_relational_gh_scaling_policy')
K=local('part_ev_relational_a100_compiler')
X=local('part_ev_relational_solver_execution')
require=B.require;digest=B.digest;sha=B.sha;checked=B.checked;write_new=B.write_new
SCHEMA='relational_a100_compiled_scaling_diagnostic_v1'
PYTHON='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python'
CASES=B.CASES
POPULATIONS={'2':[3,5],'4':[1,2,3,2]}
WORKER_NCCL_ENVIRONMENT={'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1'}
FILES=('submit_part_ev_relational_a100_scaling.py','diagnose_part_ev_relational_a100_scaling.py',
    'part_ev_relational_a100_scaling_policy.py','part_ev_relational_a100_compiler.py',
    'part_ev_relational_gh_scaling_policy.py','part_ev_relational_solver_execution.py',
    'part_ev_relational_compiler_toolchain.py','diagnose_part_ev_relational_solver_efficiency.py',
    'diagnose_part_ev_relational_gh_scaling.py','submit_part_ev_relational_solver_efficiency.py',
    'submit_part_ev_relational_gh_scaling_diagnostic.py')
DECLARATION=dict(B.DECLARATION,schema=SCHEMA,worlds=[2,4],execution=X.PROFILE,
    normalization={'2':'SyncBatchNorm','4':'SyncBatchNorm'},unequal_population=POPULATIONS,
    layout='one_four_A100_allocation_two_rank_torchrun_then_four_rank_torchrun',
    local_batch={'2':256,'4':128},host_compiler=K.POLICY,threads_per_rank=2,
    compiler_threads=1,compiler_cache='isolated_world_and_rank',
    diagnostic_budget_bytes=2**30,reserve_bytes=4*2**30,walltime_minutes=60,
    cpus=16,memory_gib=128,compile_in_timed_windows=False,
    parent_nccl_environment='clear_all_before_torchrun',worker_nccl_environment=dict(WORKER_NCCL_ENVIRONMENT),
    conditional_projection='new_synthetic_compute_plus_authenticated_old_two_A100_noncompute_costs',
    note='Same-host synthetic compute/scaling only; conditional costs are not production admission or measured end-to-end runtime')


def positive(value):return type(value) in (float,int) and math.isfinite(value) and value>0


def nccl_environment(environ):
    return {k:v for k,v in sorted(environ.items()) if k.startswith(('NCCL_','TORCH_NCCL_'))}


def validate_nccl_environment(environ):
    """torchrun injects async error handling=1 after the parent clears overrides."""
    observed=nccl_environment(environ)
    require(observed==WORKER_NCCL_ENVIRONMENT,
        'Expected only torchrun default NCCL error handling; observed '+json.dumps(observed,sort_keys=True))
    return observed


def authenticate(campaign):
    campaign=Path(campaign)
    require(not any(p.is_symlink() for p in (campaign,*campaign.parents)),'Canonical archived campaign required')
    campaign=campaign.resolve(strict=True);source=campaign/'source'
    require(source.is_dir() and not source.is_symlink(),'Archived source required')
    manifest_path=campaign/'source_manifest.json';require(not manifest_path.is_symlink(),'Manifest symlink forbidden')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'));actual={}
    for item in source.rglob('*'):
        require(not item.is_symlink(),'Archived source symlink forbidden')
        if item.is_file():actual[item.relative_to(source).as_posix()]=sha(item)
    require(actual and actual==manifest,'Archived source changed')
    launch=checked(campaign/'launch.json');spec=checked(campaign/'campaign.json');bench=checked(campaign/'benchmark.json')
    require(launch['schema']==spec['schema']==bench['schema']=='part_ev_relational_template_sporc_v1',
        'Original SPORC relational archive required')
    require(launch['platform']=='sporc' and launch['resources']['machine']=='x86_64'
        and launch['resources']['gpus']==2 and launch['resources']['gpu']=='a100','Original two-A100 archive required')
    require(launch['source_sha256']==spec['source_sha256']==bench['source_sha256']==digest(manifest)
        and spec['launch_sha256']==bench['launch_sha256']==launch['content_hash']
        and bench['campaign_sha256']==spec['content_hash']
        and launch['science_sha256']==spec['science_sha256']==bench['science_sha256']
        and bench['environment_sha256']==digest(spec['environment']) and launch['environment']==spec['environment'],
        'Archived source/science/environment identity mismatch')
    require(bench['complete'] is True and bench['runtime']['platform']=='sporc'
        and bench['runtime']['world_size']==2 and 'A100' in bench['runtime']['gpu']['name'],
        'Complete original A100 benchmark required; cost rejection is not overridden')
    recipe=spec['recipes']['ranger_full_v1']
    require(all(recipe.get(k)==v for k,v in dict(global_batch_size=512,total_steps=1000000,
        steps_per_epoch=20000,validation_events_per_epoch=1280000).items()),'Locked recipe differs')
    require(len(spec['tasks'])==1 and spec['tasks'][0]['seed']==101
        and spec['tasks'][0]['recipe']=='ranger_full_v1' and spec['parameters']['candidate']==2358233,
        'Original seed/model identity required')
    files={name:sha(campaign/name) for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json')}
    identity=dict(campaign=campaign,source=source,launch=launch,spec=spec,benchmark=bench,
        evidence_sha256=digest(files),evidence_files_sha256=files)
    identity['cost_anchor']=cost_anchor(identity)
    return identity


def cost_anchor(identity):
    """Read scalar costs only; never open the ROOT/PT/prediction paths in metadata."""
    bench=identity['benchmark'];m=bench['models']['candidate']
    require(m['validation']['events']==128000,'Historical validation timing population changed')
    training=m['training'];require(len(training)==2,'Historical rank timing incomplete')
    train=max(w['seconds']/w['steps'] for rank in training for w in rank['windows'])
    stresses=m['stress']+[v for rank in m['pathological'] for v in rank.values()]
    stress=max(s['seconds']/s['measured_steps'] for s in stresses)
    row=dict(source_benchmark_sha256=identity['evidence_files_sha256']['benchmark.json'],
        job_id=str(bench['job_id']),loading_seconds_per_attempt=m['replay_timing']['train_seconds_per_batch'],
        validation_128k_seconds=m['validation']['seconds'],restart_seconds=m['io']['restart_seconds'],
        weights_seconds=m['io']['weights_seconds'],cold_seconds=m['cold_start_seconds'],
        audit_seconds=bench['admission_audit_seconds'],historical_training_seconds_per_attempt=train,
        historical_stress_seconds_per_attempt=stress)
    require(all(positive(v) for k,v in row.items() if k not in ('source_benchmark_sha256','job_id')),
        'Historical cost timing incomplete/nonfinite')
    return row


def project(compute_seconds,anchor,world):
    require(world in (2,4) and positive(compute_seconds),'Invalid conditional timing')
    require(all(positive(v) for k,v in anchor.items() if k not in ('source_benchmark_sha256','job_id')),
        'Invalid conditional cost anchor')
    tau=compute_seconds+anchor['loading_seconds_per_attempt']
    other=(500*anchor['validation_128k_seconds']+1105*anchor['restart_seconds']+51*anchor['weights_seconds']
        +anchor['cold_seconds']+anchor['audit_seconds'])
    seconds=1.30*(1000000*tau+other)+max(900,anchor['restart_seconds'])
    minutes=math.ceil(seconds/60)
    return dict(conditional=True,authorizes_training=False,attempts=1000000,committed_checks=50,
        margin=1.30,seconds_per_attempt_with_historical_loading=tau,allocation_minutes=minutes,
        allocation_days=minutes/1440,gpu_hours=world*minutes/60,under_20_days=minutes<=20*1440,
        assumptions='Historical two-A100 loading/validation/I/O/startup unchanged; new production compilation, health instrumentation, streams, trimming, recovery, contention and queue time unmeasured')


def space(output):
    count=0
    for path in Path(output).rglob('*'):
        require(not path.is_symlink(),'Diagnostic symlink forbidden')
        try:
            if path.is_file():count+=path.stat().st_size
        except FileNotFoundError:pass
    require(count<=DECLARATION['diagnostic_budget_bytes'],'Diagnostic/compiler cache exceeds shared one-GiB allowance')
    require(shutil.disk_usage(output).free>=DECLARATION['reserve_bytes'],'Four-GiB reserve must remain free')
    return count


def verify_bundle(output,identity):
    output=Path(output).resolve(strict=True);paths=[*FILES,'request.json','worker.sh'];entries={}
    manifest=output/'diagnostic.sha256';require(not manifest.is_symlink(),'Manifest symlink forbidden')
    for line in manifest.read_text().splitlines():
        value,name=line.split('  ',1)
        require(Path(name).name==name and name not in entries,'Malformed/duplicate manifest entry')
        entries[name]=value
    require(set(entries)==set(paths),'Frozen diagnostic source closure incomplete')
    for name,value in entries.items():
        path=output/name;require(not path.is_symlink() and sha(path)==value,'Frozen diagnostic bytes changed: '+name)
    record=json.loads((output/'request.json').read_text())
    require(record['schema']==SCHEMA and record['declaration']==DECLARATION
        and record['campaign']==str(identity['campaign']) and record['output']==str(output)
        and record['evidence_sha256']==identity['evidence_sha256']
        and record['evidence_files_sha256']==identity['evidence_files_sha256']
        and record['cost_anchor']==identity['cost_anchor']
        and record['diagnostic_sources_sha256']=={name:entries[name] for name in FILES}
        and record['authorizes_training'] is False and record['production_submission'] is False,
        'Frozen diagnostic declaration/archive binding changed')
    return sha(manifest)
