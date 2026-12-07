"""Authenticate and bind the admitted trainer without changing its module globals.

Only artifact/admission protocol calls are dependency-injected into a private
function namespace. Original code objects, model, runtime, precision, optimizer,
loaders and restart functions remain from the passed campaign's frozen source.
"""
import copy
import importlib
import inspect
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace
from . import protocol as P


def scoped_files(source):
    source=Path(source);names=set(P.EXTRA_SOURCES)
    for package in P.SOURCE_PACKAGES:
        names.update(p.relative_to(source).as_posix() for p in (source/package).rglob('*.py'))
    if not all((source/n).is_file() for n in names):raise ValueError('Missing vetted execution source')
    return {n:P.sha(source/n) for n in sorted(names)}


def bootstrap(benchmark,controller_source):
    source=P.canonical(benchmark).resolve(strict=True)/'source'
    controller_source=P.canonical(controller_source).resolve(strict=True)
    # The dispatcher archive is not a replacement scientific implementation.
    # Check the complete relevant package closure before importing the backend.
    admitted=scoped_files(source);vetted=scoped_files(controller_source)
    if admitted!=vetted:
        changed=[n for n in sorted(set(admitted)|set(vetted)) if admitted.get(n)!=vetted.get(n)]
        raise ValueError('Vetted execution source differs from passed benchmark; no reuse: '+str(changed[:20]))
    extra_modules={str(Path(n).with_suffix('')).replace('\\','/').replace('/','.')
        for n in P.EXTRA_SOURCES if n.endswith('.py')}
    for name,module in list(sys.modules.items()):
        if name in extra_modules or any(name==p or name.startswith(p+'.') for p in P.SOURCE_PACKAGES):
            file=getattr(module,'__file__',None)
            if file and not Path(file).resolve().is_relative_to(source):
                raise ValueError('Mixed live/frozen scientific imports: '+name)
    sys.path.insert(0,str(source))
    original=importlib.import_module('part_ev_decay_hypotheses.protocol')
    if Path(original.__file__).resolve()!=source/'part_ev_decay_hypotheses/protocol.py':
        raise ValueError('Backend did not import from passed snapshot')
    return SimpleNamespace(P=original,R=importlib.import_module('part_ev_decay_hypotheses.runtime'),
        E=importlib.import_module('part_ev_decay_hypotheses.engine'),
        S=importlib.import_module('part_ev_decay_hypotheses.submission'),
        C=importlib.import_module('part_ev_decay_hypotheses.config'),source=source,scoped_source=admitted)


def inspect_pending(benchmark,backend,summary_job):
    """Authenticate prepared source and the exact existing summary, not a pass."""
    benchmark=P.canonical(benchmark).resolve(strict=True)
    original=backend.P;launch=original.load_launch(benchmark,worker=True)
    spec=original.load(benchmark,worker=True)
    if (launch['platform']!='tigris' or launch['resources']!=P.RESOURCES
            or spec['parameters'].get('decay')!=P.PARAMETERS or original.task('decay')!=P.TASK
            or spec['recipes']['ranger_full_v1']!=backend.C.recipe()
            or backend.C.SCIENCE.get('version')!='explicit_soft_prong_decay_hypotheses_v1'):
        raise ValueError('Wrong prepared decay model or single-GH200 platform')
    if launch['auto_production'] is not False:
        raise ValueError('Existing automatic dispatcher: do not attach another')
    rows=backend.S.journal(benchmark,'pipeline')
    if {r['phase'] for r in rows}!={'prepare','benchmark','summary'}:
        raise ValueError('Expected an existing benchmark-only three-job chain')
    summary=next(r for r in rows if r['phase']=='summary')
    measured=next(r for r in rows if r['phase']=='benchmark')
    argv=summary.get('request',[])
    if (summary['job']!=summary_job or summary.get('cluster')!='tigris'
            or '--job-name=evdh_tigris_summary' not in argv or '--partition=tigris' not in argv
            or '--dependency=afterany:'+measured['job'] not in argv
            or argv[-3:]!=[str(benchmark/'source/sbatch/run_part_ev_decay_hypotheses.sh'),str(benchmark),'summary']):
        raise ValueError('Summary job does not belong to this prepared decay benchmark')
    recipe=spec['recipes']['ranger_full_v1']
    if (recipe['total_steps'],recipe['epochs'],recipe['steps_per_epoch'],recipe['validation_events_per_epoch'])!=(1000000,50,20000,1280000):
        raise ValueError('Full original training schedule required')
    names=['launch.json','campaign.json','source_manifest.json','pipeline_submissions.json',
        'data_contents.json','native_control_identity.json']
    hashes={name:P.sha(benchmark/name) for name in names}
    return P.hashed(dict(benchmark=str(benchmark),legacy_launch_sha256=launch['content_hash'],
        legacy_science_sha256=launch['science_sha256'],prepared_sha256=spec['content_hash'],
        source_sha256=spec['source_sha256'],files=hashes,scoped_source=backend.scoped_source,
        task=P.TASK,parameters=P.PARAMETERS,resources=launch['resources'],python=launch['python'],
        account=launch['account'],repo=launch['repo'],summary_job=summary_job,
        legacy_control_policy=launch['control_mode'],new_control_training=False,authorizes_training=False)),spec


def inspect_benchmark(benchmark,backend,summary_job):
    pending,spec=inspect_pending(benchmark,backend,summary_job)
    benchmark=Path(benchmark);launch=backend.P.load_launch(benchmark,worker=True)
    summary=backend.P.review(benchmark)  # Raw evidence/restart/I/O hashes, not cached pass flags.
    if summary.get('passed') is not True or summary.get('complete') is not True:
        raise ValueError('Decay benchmark is incomplete or not admitted; no production')
    candidate=next(r for r in summary['models'] if r['arm']=='decay')
    if (type(candidate['train_hours']) is not int or type(candidate['evaluate_hours']) is not int
            or not 1<=candidate['train_hours']<=min(480,launch['max_train_hours'])
            or not 1<=candidate['evaluate_hours']<=min(24,launch['max_evaluate_hours'])):
        raise ValueError('Candidate recommendation exceeds reviewed ceilings; never clamp')
    names=['benchmark.json','raw/control.json','raw/decay.json']
    for arm in ('control','decay'):
        names.extend('probes/'+arm+'/'+n for n in ('initial.pt','middle.pt','io_restart.pt','io_weights.pt','io_predictions.npz'))
    hashes={name:P.sha(benchmark/name) for name in names}
    return P.hashed(dict(pending=pending,benchmark=str(benchmark),
        prepared_sha256=spec['content_hash'],
        benchmark_sha256=hashes['benchmark.json'],source_sha256=spec['source_sha256'],
        files=hashes,scoped_source=backend.scoped_source,task=P.TASK,parameters=P.PARAMETERS,
        candidate_recommendation=candidate,resources=launch['resources'],runtime=summary['runtime'],
        python=launch['python'],account=launch['account'],repo=launch['repo'],
        legacy_control_policy=launch['control_mode'],new_control_training=False)),spec


def production_spec(launch,evidence,prepared):
    if launch['pending']!=evidence['pending']:raise ValueError('Prepared benchmark changed since follow-up attachment')
    return P.hashed(dict(schema=P.SCHEMA,controller_launch_sha256=launch['content_hash'],
        launch_sha256=launch['content_hash'],benchmark=evidence['benchmark'],benchmark_sha256=evidence['benchmark_sha256'],
        campaign_sha256=evidence['prepared_sha256'],source_sha256=evidence['source_sha256'],
        controller_source_sha256=launch['source_sha256'],evidence_sha256=evidence['content_hash'],
        scoped_source=evidence['scoped_source'],tasks=[P.TASK],parameters={'decay':P.PARAMETERS},
        recipes=prepared['recipes'],inventory=prepared['inventory'],
        data_config_sha256=prepared['data_config_sha256'],data_contents_sha256=prepared['data_contents_sha256'],
        environment=prepared['environment'],platform='tigris',resources=evidence['resources'],runtime=evidence['runtime'],
        models=[evidence['candidate_recommendation']],production_arms=['decay'],
        authorizes_training=True,authorizes_control_training=False,control_mode='candidate_only'))


def bind_engine(original,protocol):
    """Reuse exact admitted function code, with private artifact-only dependencies.

    No setattr on the original module, no exec/eval, no changed tensor operation.
    Every internal engine helper resolves against this SAME private namespace.
    """
    namespace=dict(original.__dict__);namespace.update(P=protocol,COUNTS={'decay':P.PARAMETERS})
    clones={}
    for name,value in original.__dict__.items():
        if inspect.isfunction(value) and value.__globals__ is original.__dict__:
            cloned=FunctionType(value.__code__,namespace,name,value.__defaults__,value.__closure__)
            cloned.__kwdefaults__=copy.copy(value.__kwdefaults__)
            cloned.__module__=value.__module__;cloned.__qualname__=value.__qualname__
            clones[name]=cloned
    required={'train','evaluate','save','restore','validate','audit_training','verify_completion','verify_runtime','initial_state'}
    if not required<=clones.keys():raise ValueError('Unsupported frozen engine API')
    namespace.update(clones)
    def scoped(function):
        def call(output,spec,arm,*a,**kw):
            if arm!='decay' or spec.get('production_arms')!=['decay'] or spec.get('authorizes_control_training') is not False:
                raise ValueError('Only decay training/evaluation is authorized')
            return function(output,spec,arm,*a,**kw)
        return call
    api=SimpleNamespace(**{n:clones[n] for n in required},namespace=namespace)
    api.train=scoped(clones['train']);api.evaluate=scoped(clones['evaluate'])
    return api


def artifact_protocol(output,spec,backend):
    """Only output ownership/admission changes. Tasks retain their original name."""
    original=backend.P;output=Path(output)
    def task(arm):
        if arm!='decay':raise ValueError('No control authority in candidate-only campaign')
        return copy.deepcopy(P.TASK)
    def run_directory(root,arm):
        if Path(root)!=output:raise ValueError('Foreign production output')
        return output/'production/runs'/task(arm)['run_id']/'seed_101'
    return SimpleNamespace(SCHEMA=P.SCHEMA,task=task,run_directory=run_directory,
        checked=P.checked,read=P.read,write=P.write,sha=P.sha,file_lock=original.file_lock)
