"""Declared diagnostic controls, never an adopted training/precision policy."""
import hashlib
import json

SCHEMA = 'reciprocal_v2_fp32_core_a100_diagnostic_v1'
PACKAGE = 'part_ev_reciprocal_fp32_core'
JOB_NAME = 'reciprocal_fp32_core'
RESOURCES = dict(partition='tier3', gpu='a100', gpus=1, cpus=4, memory_gib=16, minutes=90, threads=2)
CASES = tuple((n, seed, scale) for seed in (2409, 4291)
              for n in (1, 2, 3, 7, 17, 65, 97, 128) for scale in (0., .001, .01, 1., 1000.))
POWERS = (0, -20)
LEAVES = ('state', 'anchor', 'bias', 'P', 'T', 't_raw', 'q_raw')
GRADIENT_CASES = ((3, 618), (7, 1770), (128, 4291))
BOUNDS = dict(rtol=.01, atol=.001, norm=True)
FORCE_BOUNDS = dict(rtol=.002, atol=.002, norm=True)
FD_READINESS = dict(rtol=1e-4, atol=1e-6, state_power=-34, other_power=-12)
TIMING = dict(batch=256, lengths=[64, 128], warmup=20, measured=20,
              modes=['original_amp', 'fp32_core'], seed=101, maximum_skip_fraction=.05, memory_fraction=.9)
LEARNING = dict(successes=16, maximum_attempts=64, minimum_loss_fraction=.99)
SCOPE = dict(synthetic_only=True, authorizes_training=False, changes_admission=False,
             adopts_alternative=False, production_enabled=False, complete_benchmark=False,
             interpretation='Experimental FP32 two-step macros with AMP elsewhere. '
             'Fixed objective powers 0/-20 test scaling sensitivity; original bounds retained. '
             'Disposable synthetic optimizer steps do not advance a campaign.')
RAW_LIMIT = 768 * 2**20
PACKET_LIMIT = 96 * 2**20
SOURCE_LIMIT = 256 * 2**20
RESERVE = 2**30


def digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def configuration():
    return dict(resources=RESOURCES, cases=[list(c) for c in CASES], powers=list(POWERS), leaves=list(LEAVES),
                gradient_cases=[list(c) for c in GRADIENT_CASES], bounds=BOUNDS, force_bounds=FORCE_BOUNDS,
                fd_readiness=FD_READINESS, timing=TIMING, learning=LEARNING, scope=SCOPE,
                raw_limit=RAW_LIMIT, packet_limit=PACKET_LIMIT, source_limit=SOURCE_LIMIT, reserve=RESERVE)
