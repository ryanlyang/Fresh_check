"""Preserve each native input audit and CPU mathematical prerequisite."""
from . import artifacts as A


def prepare(ctx,output,inventory,contents,yaml_sha):
    import torch
    quality=ctx.source('quality');row=quality.run(inventory,contents,yaml_sha)
    quality.validate(row,inventory,contents,yaml_sha)
    A.write(output/'input_quality.json',A.hashed(row))
    math=ctx.source('verification').math_checks(torch.device('cpu'),small=True)
    result=dict(input_quality=row,input_quality_sha256=A.sha(output/'input_quality.json'),cpu_math=math)
    if ctx.config.method=='origin':
        audit=ctx.source('audit');audit.require_contract()
        declared=audit.prepared(row,math,inventory,contents,yaml_sha)
        A.write(output/'measurement_audit.json',A.hashed(declared))
        result.update(measurement_contract_sha256=audit.CONTRACT_SHA256,measurement_audit=declared,
                      measurement_audit_sha256=A.sha(output/'measurement_audit.json'))
    else:ctx.native_evidence.validate_cpu_math(math)
    result['prepared_evidence_sha256']=A.digest(result)
    return result


def validate(ctx,spec,output=None):
    keys=['input_quality','input_quality_sha256','cpu_math']
    ctx.source('quality').validate(spec['input_quality'],spec['inventory'],spec['data_contents'],spec['data_config_sha256'])
    if ctx.config.method=='origin':
        audit=ctx.source('audit');audit.require_contract(spec['measurement_contract_sha256'])
        audit.validate_prepared(spec['measurement_audit'],spec)
        keys+=['measurement_contract_sha256','measurement_audit','measurement_audit_sha256']
    else:ctx.native_evidence.validate_cpu_math(spec['cpu_math'])
    if spec.get('prepared_evidence_sha256')!=A.digest({k:spec[k] for k in keys}):
        raise ValueError('Prepared mathematical/input-audit authority changed')
    if output is not None:
        for name in ('input_quality', 'measurement_audit'):
            if name not in spec:continue
            path=output/(name+'.json')
            if A.sha(path)!=spec[name+'_sha256'] or A.checked(path)!=A.hashed(spec[name]):
                raise ValueError('Prepared audit file changed: '+name)
    return True
