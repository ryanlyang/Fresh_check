"""Stdlib-only fixed declaration for the non-admitting compiled scaling pair."""
import importlib.util
from pathlib import Path


def local(name):
    spec=importlib.util.spec_from_file_location('_compiled_scaling_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


P=local('part_ev_relational_gh_scaling_policy')
X=local('part_ev_relational_solver_execution')
K=local('part_ev_relational_compiler_toolchain')
SCHEMA='relational_gh200_compiled_scaling_diagnostic_v1'
CASES=P.CASES
FILES=('submit_part_ev_relational_compiled_scaling.py','diagnose_part_ev_relational_compiled_scaling.py',
       'part_ev_relational_compiled_scaling_policy.py','part_ev_relational_solver_execution.py',
       'part_ev_relational_compiler_toolchain.py','submit_part_ev_relational_solver_efficiency.py',
       'diagnose_part_ev_relational_solver_efficiency.py','submit_part_ev_relational_gh_scaling_diagnostic.py',
       'diagnose_part_ev_relational_gh_scaling.py','part_ev_relational_gh_scaling_policy.py')
DECLARATION=dict(P.DECLARATION,schema=SCHEMA,execution=X.PROFILE,host_compiler=K.POLICY,
    compiler_cache='isolated_per_world_and_rank_inside_shared_512_MiB_allowance',
    reserve_bytes=4*2**30,compile_in_timed_windows=False,
    sweep_qualification='original_FP64_n3_FP32_n1_2_3_7_17_65_97_128_on_every_rank',
    model_qualification='compiled_vs_eager_FP32_AMP_n3_n7_all_309_gradients_on_every_rank',
    distributed_qualification='compiled_local_DDP_vs_eager_global_FP32_AMP_n3_n7_all_309_gradients',
    higher_order_admission=False,
    note='Matched compiled one-/two-node synthetic compute only; no production admission or full-schedule estimate')
require=P.require
digest=P.digest
sha=P.sha
authenticate=P.authenticate
write_new=P.write_new


def verify_bundle(output,identity):
    """Bind every executable/helper, generated worker and declaration to the archive."""
    import json
    output=Path(output).resolve(strict=True)
    paths=[*FILES,'request.json','worker_1.sh','worker_2.sh']
    manifest=output/'diagnostic.sha256'
    require(not manifest.is_symlink(),'Diagnostic manifest symlink forbidden')
    entries={}
    for line in manifest.read_text().splitlines():
        value,name=line.split('  ',1)
        require(Path(name).name==name and name not in entries,'Malformed/duplicate diagnostic manifest entry')
        entries[name]=value
    require(set(entries)==set(paths),'Frozen diagnostic source closure incomplete')
    for name,value in entries.items():
        path=output/name
        require(not path.is_symlink() and sha(path)==value,'Frozen diagnostic bytes changed: '+name)
    request=json.loads((output/'request.json').read_text())
    require(request['schema']==SCHEMA and request['declaration']==DECLARATION
        and request['campaign']==str(identity['campaign']) and request['output']==str(output)
        and request['evidence_sha256']==identity['evidence_sha256']
        and request['evidence_files_sha256']==identity['evidence_files_sha256']
        and request['diagnostic_sources_sha256']=={name:entries[name] for name in FILES}
        and request['authorizes_training'] is False and request['production_submission'] is False,
        'Frozen diagnostic declaration/archive binding changed')
    return sha(manifest)
