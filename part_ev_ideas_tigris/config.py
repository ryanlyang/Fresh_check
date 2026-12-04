"""Additive one-GH200 execution contracts; original SPORC configs stay unchanged."""
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from part_ev_fullscale.protocol import digest
from part_ev_workspace.config import POLICY as BASE_POLICY,PARITY as BASE_PARITY,recipe
from part_ev_state_compare.identity import identity_policy
from part_ev_ideas_sporc.config import PROBE_POLICY as FIXED_PROBE

REGISTRY={
    'routing':dict(package='part_ev_depth_routing',arm='routing',parameters=2501270,
        run_id='DEPTH_ROUTING_STATE_EV_LAYERWISE',title='Selective depth routing'),
    'modes':dict(package='part_ev_modes',arm='modes',parameters=2331303,
        run_id='MULTIMODE_STATE_EV_LAYERWISE',title='Multiple learned modes per class')}
SCHEMA='part_ev_ideas_tigris_v1'
RESOURCES=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
STORAGE_POLICY='owned_remaining_plus_reserve_aggregate_advisory_v1'


def configuration(method):
    if method not in REGISTRY:raise ValueError('Unknown Tigris method')
    item=REGISTRY[method];source=import_module(item['package']+'.config')
    counts=dict(control=2327462,candidate=item['parameters'])
    if source.COUNTS!={'control':counts['control'],item['arm']:counts['candidate']}:
        raise ValueError('Original SPORC model parameter contract changed')
    policy,parity=deepcopy(BASE_POLICY),deepcopy(BASE_PARITY)
    policy.update(full_validation_reader='native_finite_file_workers0',finite_file_events=100000,
        rank_rng='101_after_single_rank_loader_setup',world_size=1,production_arms=['candidate'])
    if method=='modes':policy['mode_diagnostic_batches']=16
    parity.update(math_rtol=1e-9,math_atol=1e-10)
    probe=deepcopy(source.IDENTITY_PROBE_POLICY) if method=='modes' else deepcopy(FIXED_PROBE)
    if method=='routing':
        probe.update(version='tigris_fixed_restored_native_identity_v1',transport_identity='not_applicable')
    tasks=[dict(architecture=arm,run_id=run,seed=101,recipe='ranger_full_v1') for arm,run in
        [('control','LW_STATE_EV_DISPOSABLE_REFERENCE'),('candidate',item['run_id'])]]
    science=dict(method=method,source=deepcopy(source.SCIENCE),parameters=counts,
        execution='one_gh200_native_batchnorm_global512_v1',production_arms=['candidate'],
        identity_probe=probe,batchnorm_identity=identity_policy(parity))
    if method=='modes':
        from .active_probe import POLICY as ACTIVE_PROBE
        science['active_probe']=deepcopy(ACTIVE_PROBE)
    def budget():
        p=counts['candidate']
        return policy['benchmark_bytes']+51*(8*p+2**20)+3*(24*p+16*2**20)+5_000_000*64+64*2**20+2**30
    return SimpleNamespace(method=method,source_package=item['package'],source_arm=item['arm'],title=item['title'],
        SCHEMA=SCHEMA,SCIENCE=science,COUNTS=counts,TASKS=tasks,CLASSES=deepcopy(source.CLASSES),
        PLATFORMS={'tigris':deepcopy(RESOURCES)},POLICY=policy,PARITY=parity,
        IDENTITY_POLICY=identity_policy(parity),PROBE_POLICY=probe,STORAGE_POLICY=STORAGE_POLICY,
        recipe=recipe,campaign_budget=budget,
        science_hash=lambda:digest(dict(science=science,recipe=recipe(),policy=policy,parity=parity)))

