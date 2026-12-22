"""Read-only review of retained standalone A100 geometry packets."""
from pathlib import Path
import sys
import torch
from .verifier import validate_arrays
from .policy import VERSION,POLICY_SHA256,NATIVE_SOURCES,digest


def review(diagnostic,*,_cpu_fixture=False):
    """Run in a fresh CPU process; never mutate the archived diagnostic."""
    d=Path(diagnostic).resolve(strict=True)
    sys.path.insert(0,str(d/'source'))
    from part_ev_geometry_diagnostic import protocol as P,compute as C,runner as R
    from part_ev_geometry_diagnostic.policy import ROLES,METHODS,SCHEMA,case_names,SCOPE
    from part_ev_geometry_diagnostic.worker import original_geometry
    if not Path(P.__file__).resolve().is_relative_to(d/'source'):
        raise ValueError('Use a fresh process with the archived diagnostic reader')
    request=P.load(d);session=P.checked(d/'results/session.json');root=P.checked(d/'results/report.json')
    device='cpu' if _cpu_fixture else 'cuda';roles=ROLES[:2] if _cpu_fixture else ROLES
    if (not P.same_interpreter(sys.executable,request['python']) or session['schema']!=SCHEMA
        or session['source_sha256']!=request['source_sha256'] or session['scope']!=SCOPE
        or session['device']!=device or not _cpu_fixture and not str(session['job_id']).isdigit()
        or root.get('complete') is not True or root['device']!=device
        or root['source_sha256']!=request['source_sha256'] or root['scope']!=SCOPE
        or set(root['methods'])!=set(METHODS)):
        raise ValueError('Complete source/job-bound original CUDA diagnostic required')
    from weaver.nn.model import ParticleTransformer as N
    from .capture import source_fingerprints
    native=source_fingerprints(N)
    if native!=NATIVE_SOURCES:raise ValueError('Qualified native coordinate source changed')
    own=Path(__file__).resolve().parent
    def sources():return {p.name:P.sha(p) for p in sorted(own.glob('*.py'))}|{'README.md':P.sha(own/'README.md')}
    initial=sources();result={};all_inputs={}
    for method in METHODS:
        report=P.checked(d/'results'/method/'report.json');hw=report['hardware']
        if (report['schema']!=SCHEMA or report.get('complete') is not True or report['scope']!=SCOPE
            or report['method']!=method or report['diagnostic_source_sha256']!=request['source_sha256']
            or report['source_sha256']!=request['methods'][method]['source_sha256']
            or report['job_id']!=session['job_id'] or report['roles']!=list(roles)
            or set(report['cases'])!=set(case_names()) or set(root['methods'][method]['cases'])!=set(case_names())
            or report['native_source_sha256']!=P.sha(N.__file__)
            or report['torch']!=str(torch.__version__)):
            raise ValueError('Complete original method/hardware/runtime identity required: '+method)
        if _cpu_fixture:
            if hw!=dict(device='CPU_ONLY_NOT_A100_ADMISSION',environment_verified=False):
                raise ValueError('CPU fixture cannot claim A100 hardware')
        elif (hw.get('device')!='actual_single_A100' or hw.get('environment_verified') is not True
            or 'A100' not in hw.get('gpu','') or hw.get('capability')!=[8,0]
            or type(hw.get('total_memory')) is not int or hw['total_memory']<=0
            or not isinstance(hw.get('driver'),str)):
            raise ValueError('Actual A100 diagnostic identity required')
        expected=C.cases(R.fixture_module(d,method));archived=original_geometry(d,method,expected)
        rows={};failures=[];maximum=0.;comparisons=0;history_comparisons=0;identities={}
        for name in case_names():
            ref=report['cases'][name]['raw']
            if ref!=root['methods'][method]['cases'][name]['raw']:raise ValueError('Conflicting raw packet reference')
            raw=P.tensor_load(d/'results',ref);C.validate_packet(raw,name,expected[name],roles=roles)
            if (raw['original_geometry'].keys()!=archived[name].keys()
                or any(not C.bit_equal(a,archived[name][k]) for k,a in raw['original_geometry'].items())
                or C.tensor_hash(raw['vectors'])!=report['cases'][name]['input_sha256']
                or C.tensor_hash(raw['mask'])!=report['cases'][name]['mask_sha256']):
                raise ValueError('Original archive/input identity changed')
            identities[name]=(raw['vectors'],raw['mask'])
            role=device+'_fp32';h=raw['roles'][role]['native_helpers'];ci=h['coordinates_i'];cj=h['coordinates_j']
            ci=torch.stack([ci[k] for k in ('pt','rapidity','phi')],1)
            cj=torch.stack([cj[k] for k in ('pt','rapidity','phi')],1)
            arrays={('whole_'+device):raw['roles'][role]['native_calls'][-1],**raw['original_geometry']}
            checks={}
            for source,a in arrays.items():
                comparisons+=1
                try:
                    checks[source]=validate_arrays(raw['vectors'],a,ci,cj)
                    maximum=max(maximum,checks[source]['stage_b']['maximum_tolerance_ratio'])
                except ValueError as error:
                    checks[source]=dict(passed=False,error=str(error));failures.append((name,source,str(error)))
            # Do not select only the most favorable native warm-up call.
            for k,a in enumerate([*raw['roles'][role]['native_calls'],raw['roles'][role]['native_after_trace']]):
                history_comparisons+=1
                try:validate_arrays(raw['vectors'],a,ci,cj)
                except ValueError as error:failures.append((name,'history_'+str(k),str(error)))
            rows[name]=dict(checks=checks,raw=ref)
        result[method]=dict(cases=len(rows),comparisons=comparisons,history_comparisons=history_comparisons,
            passed=not failures,failures=failures,maximum_feature_tolerance_ratio=maximum,
            hardware=hw,records=rows)
        all_inputs[method]=identities
    for name in case_names():
        a,b=(all_inputs[m][name] for m in METHODS)
        if any(not C.bit_equal(x,y) for x,y in zip(a,b)):raise ValueError('Method inputs changed')
    P.load(d)
    if sources()!=initial:raise ValueError('Verifier source changed during review')
    return dict(schema='native_geometry_saved_diagnostic_review_v1',complete=True,
        qualification_passed=all(r['passed'] for r in result.values()),authorizes_training=False,
        changes_existing_admission=False,policy_version=VERSION,policy_sha256=POLICY_SHA256,
        verifier_source_sha256=digest(initial),verifier_sources=initial,diagnostic=str(d),
        diagnostic_source_sha256=request['source_sha256'],job_id=session['job_id'],
        device='CPU_SOFTWARE_FIXTURE_NOT_A100_QUALIFICATION' if _cpu_fixture else 'CPU_review_of_authenticated_actual_A100_readbacks',
        method_inputs_identical=True,methods=result)
