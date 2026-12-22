"""Torch-free diagnostic scope; existing comparison gates stay unchanged."""
METHODS=('sparse_code','mixed_orthogonal')
SCHEMA='sporc_native_geometry_investigation_v1'
RESOURCES=dict(partition='tier3',gpu='a100',gpus=1,cpus=4,memory_gib=16,minutes=45,threads=2)
GRADIENT_CASES=((3,618),(7,1770),(128,4291))
FORWARD_LENGTHS=(1,2,3,7,17,65,97,128)
FORWARD_SEEDS=(2409,4291)
WARMUP_CALLS=20
ROLES=('cpu_fp32','cpu_fp64','cuda_fp32','cuda_fp64')
CONTROL_NAMES=('hand_values','wrap_boundary','signed_pi_boundary','duplicates',
               'near_collinear','floor_neighborhood','wrapped_padding','permuted_padding')
RAW_LIMIT=2*2**30
INPUT_LIMIT=2**30
SOURCE_LIMIT=512*2**20
PACKET_LIMIT=128*2**20
RESERVE=2**30
EPS=1e-8
ORIGINAL_RTOL=2e-5
ORIGINAL_ATOL=2e-6
SCOPE=dict(synthetic_only=True,optimizer_steps=0,models_built=0,real_data_opened=False,
    authorizes_training=False,changes_admission=False,native_feature_computation_changed=False,
    purpose='Measure native CPU/CUDA geometry and separately materialized intermediates; not a new roundoff acceptance policy')

def fixture_cases():
    return [(f'gradient_n{n}_s{s}',n,s) for n,s in GRADIENT_CASES]+[
        (f'forward_n{n}_s{s}',n,s) for s in FORWARD_SEEDS for n in FORWARD_LENGTHS]

def case_names():return [name for name,_,_ in fixture_cases()]+list(CONTROL_NAMES)
