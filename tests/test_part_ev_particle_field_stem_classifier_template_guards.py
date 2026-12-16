"""Keep the approved precision fork from silently changing scientific controls."""
import ast
import importlib
from pathlib import Path
import pytest

def normalized_module(package,module):
    path=Path(importlib.import_module(package+'.'+module).__file__)
    text=path.read_text(encoding='utf-8').replace('part_ev_particle_field_stem_classifier','part_ev_particle_field')
    text=text.replace('EVPARTICLEFIELDSC','EVPARTICLEFIELD').replace('evparticlefieldsc_tigris','evparticlefield_tigris')
    text=text.replace('particle_field_tigris_stem_classifier_fp32_v1','particle_field_scoped_v1')
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}

@pytest.mark.parametrize('module,names',[
    ('runtime',None),('benchmark',None),('continuation',None),('retention',None),
    ('quality',None),('metrics',None),('diagnostics',None),('status',None),
    ('verification',None),('amp_verification',None),('forward_verification',None),
    ('evidence',None),
    ('engine',('train','audit_training','evaluate','load_selected','read_chunk','atomic_predictions')),
    ('restart',('compare','snapshot','restore','probe','restore_rng_modes')),
    ('submission',('request','dispatch','finish_pipeline','resume','preflight','enter_segment','authenticate_benchmark')),
])
def test_existing_mathematics_training_and_gate_functions_are_preserved(module,names):
    base=normalized_module('part_ev_particle_field',module)
    variant=normalized_module('part_ev_particle_field_stem_classifier',module)
    selected=tuple(base) if names is None else names
    assert selected
    for name in selected:
        assert name in base and name in variant,(module,name)
        if module=='diagnostics' and name=='memory':
            # The exact already-reviewed child-ESRCH fix is the only /proc change.
            assert variant[name]==normalized_module('part_ev_relational_template',module)[name]
            continue
        assert variant[name]==base[name],(module,name)
