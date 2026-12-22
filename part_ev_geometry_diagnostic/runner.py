"""Sequential method collection and independent CPU raw-evidence summary."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from . import protocol as P
from .policy import METHODS,SCHEMA,SCOPE,RESOURCES,ROLES,case_names


def fixture_module(output,method):
    path=P.owned(output/'bases'/method/'source','part_ev_'+method+'/fixtures.py')
    spec=importlib.util.spec_from_file_location('_geometry_fixture_'+method,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def summarize(output):
    output=P.plain(output);request=P.load(output);session=P.checked(output/'results/session.json')
    if P.plain(Path(__file__).parents[1])!=output/'source':raise ValueError('Run the frozen standalone diagnostic summary')
    if session['schema']!=SCHEMA or session['source_sha256']!=request['source_sha256'] or session['device'] not in ('cpu','cuda') or session['scope']!=SCOPE:
        raise ValueError('Original source-bound diagnostic session required')
    import torch
    from . import compute as C
    torch.set_num_threads(RESOURCES['threads'])
    expected_roles=ROLES if session['device']=='cuda' else ROLES[:2]
    reports={};all_inputs={}
    for method in METHODS:
        report=P.checked(output/'results'/method/'report.json')
        if (report['schema']!=SCHEMA or report.get('complete') is not True or report['scope']!=SCOPE
            or report['method']!=method or report['diagnostic_source_sha256']!=request['source_sha256']
            or report['source_sha256']!=request['methods'][method]['source_sha256'] or report['roles']!=list(expected_roles)
            or set(report['cases'])!=set(case_names())):raise ValueError('Complete source-bound method report required')
        hardware=report['hardware']
        if report['job_id']!=session['job_id']:raise ValueError('Diagnostic job identity changed')
        if session['device']=='cpu':
            if hardware!=dict(device='CPU_ONLY_NOT_A100_ADMISSION',environment_verified=False):raise ValueError('CPU collection cannot claim A100 qualification')
        elif (hardware.get('device')!='actual_single_A100' or hardware.get('environment_verified') is not True
            or 'A100' not in hardware.get('gpu','') or hardware.get('capability')!=[8,0]
            or type(hardware.get('total_memory')) is not int or hardware['total_memory']<=0
            or not isinstance(hardware.get('driver'),str) or not str(session['job_id']).isdigit()):
            raise ValueError('Actual source/job-bound A100 diagnostic identity required')
        from .worker import original_geometry
        expected=C.cases(fixture_module(output,method));archived=original_geometry(output,method,expected)
        cases={};inputs={}
        for name in case_names():
            ref=report['cases'][name]['raw'];raw=P.tensor_load(output/'results',ref)
            C.validate_packet(raw,name,expected[name],roles=expected_roles)
            if raw['original_geometry'].keys()!=archived[name].keys() or any(not C.bit_equal(v,archived[name][k]) for k,v in raw['original_geometry'].items()):
                raise ValueError('Raw original A100 geometry changed')
            if C.tensor_hash(raw['vectors'])!=report['cases'][name]['input_sha256'] or C.tensor_hash(raw['mask'])!=report['cases'][name]['mask_sha256']:
                raise ValueError('Raw diagnostic input identity changed')
            inputs[name]=(raw['vectors'],raw['mask'])
            observations={}
            for role,row in raw['roles'].items():
                observations[role]=dict(native_call_changes=sum(not C.bit_equal(a,b) for a,b in zip(row['native_calls'],row['native_calls'][1:])),
                    native_after_trace_equal=C.bit_equal(row['native_calls'][-1],row['native_after_trace']),
                    whole_vs_materialized_helpers=C.compare(row['native_calls'][-1],row['native_helpers']['output']),
                    whole_vs_scalar_fp64=C.compare(row['native_calls'][-1],raw['scalar']['features']))
            if session['device']=='cuda':
                a,b=raw['roles']['cuda_fp32'],raw['roles']['cpu_fp32']
                observations['cpu_cuda']=dict(features=C.original_features(a['native_calls'][-1],b['native_calls'][-1],raw['mask']),
                    helper_stages=C.stage_differences(a['native_helpers'],b['native_helpers']),
                    expanded_stages=C.stage_differences(a['expanded'],b['expanded']),
                    cuda_vs_cuda64=C.original_features(a['native_calls'][-1],raw['roles']['cuda_fp64']['native_calls'][-1],raw['mask']),
                    cuda_with_cpu_coordinates=C.compare(raw['coordinate_substitutions']['cuda_with_cpu_coordinates'],b['native_helpers']['output']),
                    cpu_with_cuda_coordinates=C.compare(raw['coordinate_substitutions']['cpu_with_cuda_coordinates'],a['native_helpers']['output']))
            originals={}
            for key,value in raw['original_geometry'].items():originals[key]=C.original_gate(raw['vectors'],value)
            if session['device']=='cuda':originals['new_cuda']=C.original_gate(raw['vectors'],raw['roles']['cuda_fp32']['native_calls'][-1])
            cases[name]=dict(raw=ref,observations=observations,original_gate=originals)
        all_inputs[method]=inputs;reports[method]=dict(hardware=report['hardware'],seconds=report['seconds'],cases=cases)
    for name in case_names():
        a,b=(all_inputs[method][name] for method in METHODS)
        if not C.bit_equal(a[0],b[0]) or not C.bit_equal(a[1],b[1]):raise ValueError('Methods did not use identical synthetic geometry inputs')
    failures={method:{name:[rank for rank,row in record['original_gate'].items() if not row['passed']]
        for name,record in report['cases'].items() if any(not row['passed'] for row in record['original_gate'].values())}
        for method,report in reports.items()}
    row=dict(schema=SCHEMA,complete=True,scope=SCOPE,source_sha256=request['source_sha256'],device=session['device'],
        method_inputs_identical=True,methods=reports,original_geometry_failures=failures,
        arithmetic_cause_established=False,admission_policy_revision=None,
        interpretation='Collection is evidence, not a pass or a new roundoff policy. Materialized traces and coordinate substitutions can differ from the original fused path.')
    P.load(output)
    P.write(output/'results/report.json',P.sealed(row))
    print(json.dumps(dict(stage='geometry_diagnostic_complete',complete=True,authorizes_training=False,
        device=session['device'],original_geometry_failures=failures),allow_nan=False),flush=True)
    return 0

def run(output,device):
    output=P.plain(output);request=P.load(output)
    if P.plain(Path(__file__).parents[1])!=output/'source':raise ValueError('Run the frozen standalone diagnostic')
    if not P.same_interpreter(sys.executable,request['python']):raise ValueError('Original existing interpreter required')
    results=output/'results';results.mkdir(exist_ok=False)
    P.write(results/'session.json',P.sealed(dict(schema=SCHEMA,source_sha256=request['source_sha256'],device=device,
        job_id=os.environ.get('SLURM_JOB_ID'),scope=SCOPE,started=time.time())))
    script=output/'source/scripts/run_part_ev_geometry_diagnostic.py'
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(output/'source'),
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    try:
        for method in METHODS:
            subprocess.run([sys.executable,'-B',str(script),'--output',str(output),'--phase','method','--method',method,'--device',device],
                cwd=output,env=env,check=True)
        # CPU reduction never creates a second CUDA context next to a worker.
        subprocess.run([sys.executable,'-B',str(script),'--output',str(output),'--phase','summary'],cwd=output,
            env=dict(env,CUDA_VISIBLE_DEVICES=''),check=True)
    except BaseException as error:
        P.write(results/'error.json',dict(schema=SCHEMA,complete=False,authorizes_training=False,error=type(error).__name__+': '+str(error)))
        raise
    return 0

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--phase',choices=('collect','method','summary'),default='collect');p.add_argument('--method',choices=METHODS)
    a=p.parse_args(argv)
    if a.phase=='method':
        if a.method is None:p.error('Method worker requires its selected source')
        from .worker import collect
        return collect(a.output,a.method,a.device)
    if a.method is not None:p.error('Method selection applies only to internal workers')
    return summarize(a.output) if a.phase=='summary' else run(a.output,a.device)
