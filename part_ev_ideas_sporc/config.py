"""CPU-light immutable SPORC contracts; original Tigris configs are not edited."""
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from part_ev_fullscale.protocol import digest
from part_ev_workspace.config import POLICY as BASE_POLICY,PARITY as BASE_PARITY,recipe
from part_ev_state_compare.identity import identity_policy

REGISTRY={
    'hypothesis':dict(package='part_ev_class_hypothesis',arm='hypothesis',parameters=2826662,
        run_id='CLASS_HYPOTHESIS_STATE_EV_LAYERWISE',title='Class-hypothesis relational readout'),
    'transport':dict(package='part_ev_transport',arm='transport',parameters=2361414,
        run_id='TRANSPORT_STATE_EV_LAYERWISE',title='Globally coordinated attention'),
    'decay':dict(package='part_ev_decay_hypotheses',arm='decay',parameters=2788358,
        run_id='DECAY_HYPOTHESES_STATE_EV_LAYERWISE',title='Explicit decay-hypothesis combinations')}
SCHEMA='part_ev_ideas_sporc_v1'
RESOURCES=dict(machine='x86_64',partition='tier3',gpu='a100',gpus=2,local_batch=256,
    workers=1,threads=2,cpus=8,memory_gib=128,batchnorm='SyncBatchNorm',
    python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python')
STORAGE_POLICY='owned_remaining_plus_reserve_aggregate_advisory_v1'
PROBE_POLICY=dict(version='sporc_fixed_restored_native_identity_v1',warmups_per_model=1,
    measured_trials=['native_a','candidate_a','native_b','candidate_b'],optimizer_steps=0,retries=0,
    batch=8,particles=11,restore='exact_full_state_rank_rng_trimmer_clear_gradients',
    transport_identity='forced_native_context_only',production_warmup=False)


def configuration(method):
    if method not in REGISTRY:raise ValueError('Unknown SPORC method')
    item=REGISTRY[method];source=import_module(item['package']+'.config')
    counts=dict(control=2327462,candidate=item['parameters'])
    if source.COUNTS!={'control':counts['control'],item['arm']:counts['candidate']}:
        raise ValueError('Original model parameter contract changed')
    policy=deepcopy(BASE_POLICY);parity=deepcopy(BASE_PARITY)
    policy.update(full_validation_reader='native_finite_file_workers0',finite_file_events=100000,
        rank_rng='101_plus_rank_after_loader_setup',world_size=2,production_arms=['candidate'])
    parity.update(math_rtol=1e-9,math_atol=1e-10)
    tasks=[dict(architecture=arm,run_id=run,seed=101,recipe='ranger_full_v1') for arm,run in
        [('control','LW_STATE_EV_DISPOSABLE_REFERENCE'),('candidate',item['run_id'])]]
    science=dict(method=method,source=deepcopy(source.SCIENCE),parameters=counts,
        execution='two_same_node_a100_ddp_syncbn_global512_v1',production_arms=['candidate'],
        identity_probe=PROBE_POLICY,batchnorm_identity=identity_policy(parity))
    if method in ('hypothesis','decay'):
        from .logit_identity import policy_for
        science['logit_identity']=deepcopy(policy_for(method))
    def budget():
        p=counts['candidate']
        return policy['benchmark_bytes']+51*(8*p+2**20)+3*(24*p+16*2**20)+5_000_000*64+64*2**20+2**30
    return SimpleNamespace(method=method,source_package=item['package'],source_arm=item['arm'],title=item['title'],
        SCHEMA=SCHEMA,SCIENCE=science,COUNTS=counts,TASKS=tasks,CLASSES=deepcopy(source.CLASSES),
        PLATFORMS={'sporc':deepcopy(RESOURCES)},POLICY=policy,PARITY=parity,
        IDENTITY_POLICY=identity_policy(parity),PROBE_POLICY=deepcopy(PROBE_POLICY),STORAGE_POLICY=STORAGE_POLICY,
        recipe=recipe,campaign_budget=budget,
        science_hash=lambda:digest(dict(science=science,recipe=recipe(),policy=policy,parity=parity)))
