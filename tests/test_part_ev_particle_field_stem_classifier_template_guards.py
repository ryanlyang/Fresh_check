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
    if package=='part_ev_particle_field' and module=='benchmark':
        # Normalize only the documented multi-forward observer-scope correction.
        # All warmups, measured calls, timing/synchronization and other code
        # must still match the inherited implementation exactly.
        old="""            with audit_precision(model,expected_dtype=torch.float32) as trace:
                for _ in range(steps):
                    if R.stopped():raise TimeoutError('Incomplete inference evidence')
                    if not bool(model(*values).isfinite().all()):raise ValueError('Nonfinite inference')"""
        new="""            trials=[]
            for index in range(steps):
                if R.stopped():raise TimeoutError('Incomplete inference evidence')
                with audit_precision(model,expected_dtype=torch.float32) as trace:
                    if not bool(model(*values).isfinite().all()):raise ValueError('Nonfinite inference')
                trials.append(dict(step=index+1,precision=trace))"""
        assert text.count(old)==1;text=text.replace(old,new)
        old='seconds=time.monotonic()-start,precision=trace)'
        new="seconds=time.monotonic()-start,precision=trials[0]['precision'],\n                              precision_schema=INFERENCE_PROOF_SCHEMA,precision_trials=trials)"
        assert text.count(old)==1;text=text.replace(old,new)
    if package=='part_ev_particle_field' and module=='evidence':
        old="""            inf=model['inference'][key];require((inf['batch'],inf['particles'],inf['warmup'],inf['steps'])==(batch,128,warm,steps) and positive(inf['seconds']),'Complete full-length inference')
            precision(inf['precision'],'torch.float32',arm,spec)"""
        new="            validate_inference(model['inference'][key],batch=batch,warmup=warm,steps=steps,arm=arm,spec=spec)"
        assert text.count(old)==1;text=text.replace(old,new)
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
