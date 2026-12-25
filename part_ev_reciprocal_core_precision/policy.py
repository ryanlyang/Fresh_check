import hashlib
import json

SCHEMA='reciprocal_v2_a100_core_precision_investigation_v1'
PACKAGE='part_ev_reciprocal_core_precision'
JOB_NAME='reciprocal_core_precision'
RESOURCES=dict(partition='tier3',gpus=1,gpu='a100',cpus=4,memory_gib=16,minutes=45,threads=2)
POWERS=(-20,-19,-18)
REDUCTIONS=(True,False)
CASES=tuple((n,s,scale) for s in (2409,4291) for n in (1,2,3,7,17,65,97,128)
    for scale in (0.,.001,.01,1.,1000.))
TRACE_CASES=((7,4291,0.),(65,4291,0.))
SCOPE=dict(synthetic_only=True,classifiers=0,optimizer_steps=0,authorizes_training=False,
    changes_admission=False,adopts_alternative=False,
    interpretation='Fixed numerical controls, not candidate training or qualification. '
      'Reduction=False and alternative probe scales are explicit diagnostic exceptions; neither is adopted.')
RAW_LIMIT=2*2**30
INPUT_LIMIT=2**30
SOURCE_LIMIT=256*2**20
PACKET_LIMIT=32*2**20
RESERVE=2**30


def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def arms():return [(reduction,power) for reduction in REDUCTIONS for power in POWERS]
