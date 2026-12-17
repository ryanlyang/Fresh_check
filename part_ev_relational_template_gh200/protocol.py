"""Independent hashed authority, source/data boundaries and owned storage."""
from copy import deepcopy
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import sys
import sysconfig
from part_ev_fullscale.protocol import digest, file_sha256 as sha, read_json as read
from part_ev_fullscale.protocol import write_json, file_lock
from .config import (SCHEMA,SCIENCE,COUNTS,TASK,PLATFORM,POLICY,PARITY,
                     recipe,science_hash,budget,IDENTITY_POLICY)
from . import direct as D

SOURCE_PACKAGES = ('part_ev_relational_template_gh200','part_ev_relational_template','part_ev_ideas_sporc','part_ev_frontier_sporc','part_ev_reference_frames','part_ev_fullscale','part_ev_state_compare',
    'part_ev_state_speed','part_ev_message_study','part_layerwise_screen','part_ev_screen',
    'part_ev_gpu_scaling','part_ev_state_fullscale','part_ev_transport')
SOURCE_FILES = ('scripts/run_part_ev_relational_template_gh200.py','scripts/submit_part_ev_relational_template_gh200.py',
    'sbatch/run_part_ev_relational_template_gh200.sh','sbatch/submit_part_ev_relational_template_gh200.sh',
    'part_ev_state_compare/RELATIONAL_GRAPH_TEMPLATE_MATCHING_PLAN.md',
    'part_ev_state_compare/LOCKED_JETCLASS_COMPARISON_CONTRACT.md',
    'part_ev_state_compare/GEOMETRIC_FIELD_GRAPH_FOREST_OVERVIEW.md',
    'part_ev_state_compare/ARCHITECTURE_RESEARCH_HANDOFF.md','part_ev_relational_template_gh200/README.md','part_ev_relational_template/README.md','part_ev_relational_template/IMPLEMENTATION_DECISIONS.md',
'particle_transformer/data/JetClass/JetClass_full.yaml')
from scripts.part_ev_relational_compiled_scaling_policy import FILES as DIAGNOSTIC_HELPERS
SOURCE_FILES+=tuple('scripts/'+name for name in DIAGNOSTIC_HELPERS)
SOURCE_FILES+=('part_ev_relational_template_gh200/COPY_PROVENANCE.json',)
SOURCE_FILES+=('part_ev_relational_template_gh200/RESTART_SKIP_ADMISSION_REVIEW.md',)
SOURCE_FILES+=('part_ev_relational_template_gh200/DIRECT_TRAINING.md',)

def source_allowed(name):
    p=Path(name)
    return (name in SOURCE_FILES or (len(p.parts)>1 and p.parts[0] in SOURCE_PACKAGES
            and (p.suffix=='.py' or (p.parts[0]=='part_ev_relational_template_gh200' and p.name=='README.md'))))

def hashed(row):
    if not isinstance(row,dict) or 'content_hash' in row: raise ValueError('Unhashed mapping required')
    return dict(row,content_hash=digest(row))

def checked(path):
    row=read(path)
    if (not isinstance(row,dict) or row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'})):
        raise ValueError('Artifact checksum mismatch: '+str(path))
    return row

def sync_directory(path):
    if os.name!='nt':
        fd=os.open(str(path),os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)

def write(path,row):
    write_json(path,row);sync_directory(Path(path).parent)

def owned(root,relative):
    root=Path(root)
    if root.is_symlink():raise ValueError('Owned root symlink forbidden')
    root=root.resolve();p=Path(relative)
    if p.is_absolute() or '..' in p.parts or not p.parts or '\\' in str(relative):
        raise ValueError('Noncanonical owned relative path')
    path=root/p
    if not path.resolve().is_relative_to(root):raise ValueError('Owned path escaped output')
    current=path
    while current!=root:
        if current.is_symlink():raise ValueError('Owned symlink forbidden')
        current=current.parent
    return path

def inventory(source):
    source=Path(source);result={}
    for path in sorted(source.rglob('*')):
        if path.is_symlink():raise ValueError('Frozen source symlink forbidden')
        if path.is_file():result[path.relative_to(source).as_posix()]=sha(path)
    if not result:raise ValueError('Empty frozen source')
    return result

def verify_snapshot(output):
    output=Path(output);expected=read(output/'source_manifest.json')
    if inventory(output/'source')!=expected:raise ValueError('Frozen source inventory/content changed')
    return digest(expected)

def runtime_environment():
    from part_ev_fullscale.protocol import environment
    from part_ev_fullscale.model import reference_metadata
    from part_ev_transport.native_attention import source_identity
    reference=reference_metadata();attention=source_identity()
    row=environment();row.update(reference=reference,native_attention_source=attention)
    import torch
    row['cudnn_version']=torch.backends.cudnn.version()
    row['distributed_capabilities']=dict(available=torch.distributed.is_available(),nccl=torch.distributed.is_nccl_available())
    from .execution import K,POLICY as execution_policy
    from . import submission
    row['compiled_execution']=execution_policy
    compiler=K.probe(submission.environment(str(Path(sys.executable))))
    row['host_compiler']=dict(policy=compiler['policy'],compilers=compiler['compilers'])
    roots=sorted({sysconfig.get_path(n) for n in ('purelib','platlib')})
    from .model import build_model,inventory as parameter_inventory
    from part_ev_relational_template.runtime import parameter_digest
    from importlib import import_module
    from .submission import REQUIRED_FILES
    from part_ev_relational_template.submission import REQUIRED_FILES as MODEL_FILES
    for name in sorted(REQUIRED_FILES|MODEL_FILES):import_module(name[:-3].replace('/','.'))
    from .context import Context
    execution=Context()
    # Instantiate the factories too, so their deferred transitive imports are
    # resolved before any data scan, without importing unrelated campaigns.
    for name in ('model','runtime','restart','engine','benchmark','precision','verification'):
        getattr(execution,name)
    row['constructor_compatibility']={}
    for arm in COUNTS:
        model=build_model(arm)
        if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 constructor masters required')
        row['constructor_compatibility'][arm]=dict(inventory_sha256=digest(parameter_inventory(model)),initial_sha256=parameter_digest(model),
            normalization=[n for n,m in model.named_modules() if isinstance(m,torch.nn.SyncBatchNorm)])
    row['installed_distributions']=dict(sorted((d.metadata['Name'].lower(),d.version)
        for d in importlib.metadata.distributions(path=roots) if d.metadata['Name']))
    return row

def verify_host(launch):
    if (platform.system()!='Linux' or platform.machine()!=PLATFORM['machine']
            or Path(sys.executable).resolve()!=Path(launch['python']).resolve()):
        raise ValueError('Use the recorded Linux aarch64 GH200 interpreter')

def load_launch(output,*,worker=False):
    output=Path(output).resolve(strict=True);row=checked(output/'launch.json')
    expected=dict(schema=SCHEMA,science_sha256=science_hash(),output=str(output),
        platform='tigris',resources=PLATFORM,policy=POLICY,tasks=[TASK],
        source_sha256=verify_snapshot(output),storage_policy='owned_remaining_plus_reserve_v1')
    if (any(row.get(k)!=v for k,v in expected.items())
            or output.parent!=Path(row['repo'])/'checkpoints/part_ev_relational_template_gh200'
            or type(row.get('auto_production')) is not bool
            or type(row.get('max_train_hours')) is not int or not row['max_train_hours']>=1
            or type(row.get('max_evaluate_hours')) is not int or not row['max_evaluate_hours']>=1):
        raise ValueError('Relational-template launch/location/authority changed')
    if 'allocation_limit_hours' in row and (type(row['allocation_limit_hours']) is not int or row['allocation_limit_hours']<1):
        raise ValueError('Invalid reviewed per-allocation ceiling')
    if (row.get('allocation_limit_hours')!=480 or row.get('max_train_hours')!=480
            or row.get('single_training_allocation') is not True or row.get('production_walltime_minutes')!=28800):
        raise ValueError('Frozen exact twenty-day single-allocation authority required')
    if type(row.get('single_training_allocation',False)) is not bool:
        raise ValueError('Invalid reviewed single-training-allocation choice')
    if D.enabled(row):
        D.check_limits(row)
        if row['auto_production'] is not True:raise ValueError('Direct launch requires its initially queued dispatcher')
    if worker:
        verify_host(row)
        if Path(__file__).resolve().parents[1]!=output/'source':
            raise ValueError('Worker imported live checkout instead of frozen source')
        for name,module in tuple(sys.modules.items()):
            if name.split('.')[0] in SOURCE_PACKAGES and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(output/'source'):
                    raise ValueError('Imported dependency escaped frozen source: '+name)
        for module in (m for n,m in tuple(sys.modules.items()) if n.startswith('scripts.')):
            if getattr(module,'__file__',None) and not Path(module.__file__).resolve().is_relative_to(output/'source'):
                raise ValueError('Imported compiler helper escaped frozen source')
    return row

def data_records(inventory):
    if set(inventory.get('splits',{}))!={'train','val'}:raise ValueError('Train/val only; no test access')
    return [r for split in ('train','val') for r in inventory['splits'][split]['files']]

def verify_data(spec,*,contents=False):
    from part_ev_fullscale.data import DATA_CONFIG
    if sha(DATA_CONFIG)!=spec['data_config_sha256']:raise ValueError('Preprocessing YAML changed')
    records=data_records(spec['inventory'])
    for row in records:
        p=Path(row['path']);st=p.lstat()
        if p.is_symlink() or not p.is_file() or st.st_size!=row['size_bytes'] or st.st_mtime_ns!=row['mtime_ns']:
            raise ValueError('Prepared train/val file metadata changed: '+str(p))
    if contents:
        observed={r['path']:sha(r['path']) for r in records}
        if observed!=spec['data_contents']:raise ValueError('Train/validation data bytes changed')

def prepare(output):
    from part_ev_fullscale.data import inspect_dataset,DATA_CONFIG
    from .model import build_model,inventory as parameter_inventory
    from part_ev_relational_template.runtime import parameter_digest
    from part_ev_relational_template.quality import audit
    from part_ev_relational_template.verification import math_checks
    from part_ev_relational_template.evidence import validate_math
    import torch
    output=Path(output);launch=load_launch(output,worker=True)
    if (output/'campaign.json').exists():raise FileExistsError('Already prepared; use a new output')
    check_storage(launch);env=runtime_environment()
    if env!=launch['environment'] or env['torch_cuda'] is None:raise ValueError('Preparation environment changed')
    data=inspect_dataset(launch['data'],include_test=False,check_entries=True)
    contents={r['path']:sha(r['path']) for r in data_records(data)}
    quality=audit(data);write(output/'input_quality.json',hashed(quality))
    inventories={};initial={};linears={};buffers={}
    for arm in COUNTS:
        model=build_model(arm)
        inventories[arm]=parameter_inventory(model);initial[arm]=parameter_digest(model)
        linears[arm]=sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
        buffers[arm]=[dict(name=n,shape=list(v.shape),dtype=str(v.dtype)) for n,v in model.named_buffers()]
        del model
    from part_ev_state_compare.identity import state_inventory
    native_identity=state_inventory(build_model('control'))
    mathematical=math_checks(small=True);validate_math(mathematical,small=True)
    spec=hashed(dict(schema=SCHEMA,launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science=SCIENCE,science_sha256=science_hash(),parameters=COUNTS,tasks=[TASK],
        recipes={'ranger_full_v1':recipe()},policy=POLICY,parity=PARITY,
        identity_policy=IDENTITY_POLICY,
        environment=env,inventory=data,data_contents=contents,data_contents_sha256=digest(contents),
        data_config_sha256=sha(DATA_CONFIG),model_inventories=inventories,buffer_inventories=buffers,
        linear_inventories=linears,initial_parameter_sha256=initial,cpu_math=mathematical,native_identity_inventory=native_identity,
        input_quality_sha256=sha(output/'input_quality.json'),authorizes_training=False,
        **({'direct_training':D.policy()} if D.enabled(launch) else {})))
    write(output/'campaign.json',spec);return spec

def load(output,*,worker=False,environment=True):
    output=Path(output);launch=load_launch(output,worker=worker);row=checked(output/'campaign.json')
    fixed=dict(schema=SCHEMA,launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science=SCIENCE,science_sha256=science_hash(),parameters=COUNTS,tasks=[TASK],
        recipes={'ranger_full_v1':recipe()},policy=POLICY,parity=PARITY,
        identity_policy=IDENTITY_POLICY,
        authorizes_training=False)
    if any(row.get(k)!=v for k,v in fixed.items()):raise ValueError('Prepared relational-template contract changed')
    if D.enabled(row)!=D.enabled(launch):raise ValueError('Prepared direct route changed')
    if digest(row['data_contents'])!=row['data_contents_sha256']:
        raise ValueError('Data content evidence changed')
    if set(row['model_inventories'])!=set(COUNTS) or set(row['initial_parameter_sha256'])!=set(COUNTS):
        raise ValueError('Missing prepared model inventories')
    if set(row.get('linear_inventories',{}))!=set(COUNTS):raise ValueError('Missing linear precision inventories')
    for arm in COUNTS:
        entries=row['model_inventories'][arm]
        if (len({e['name'] for e in entries})!=len(entries)
                or sum(e['parameters'] for e in entries)!=COUNTS[arm]):
            raise ValueError('Invalid prepared ordered parameter inventory')
        linears=row['linear_inventories'][arm]
        if not linears or linears!=sorted(set(linears)):raise ValueError('Invalid prepared linear inventory')
    # Rebuild immutable topology/initialization instead of accepting a forged
    # same-sized inventory with different names, shapes or buffer constants.
    import torch
    from .model import build_model,inventory as parameter_inventory
    from part_ev_relational_template.runtime import parameter_digest
    for arm in COUNTS:
        model=build_model(arm)
        buffers=[dict(name=n,shape=list(v.shape),dtype=str(v.dtype)) for n,v in model.named_buffers()]
        linears=sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
        if (row['model_inventories'][arm]!=parameter_inventory(model) or row['buffer_inventories'][arm]!=buffers
                or row['linear_inventories'][arm]!=linears or row['initial_parameter_sha256'][arm]!=parameter_digest(model)):
            raise ValueError('Prepared topology/initialization differs from frozen executable')
        from part_ev_state_compare.identity import state_inventory
        if arm=='control' and row['native_identity_inventory']!=state_inventory(model):raise ValueError('Native typed identity inventory changed')
        del model
    from part_ev_relational_template.evidence import validate_math
    validate_math(row['cpu_math'],small=True)
    if sha(output/'input_quality.json')!=row['input_quality_sha256']:raise ValueError('Input quality authority changed')
    if environment and row['environment']!=runtime_environment():raise ValueError('Preparation environment changed')
    verify_data(row);return row

def used_bytes(root):
    total=0
    for path in Path(root).rglob('*'):
        if path.is_symlink():raise ValueError('Output symlink forbidden')
        try:
            if path.is_file():total+=path.stat().st_size
        except FileNotFoundError:pass
    return total

def check_storage(launch,*,production=False,extra=0):
    reserved=budget() if production or launch['auto_production'] else POLICY['benchmark_bytes']+POLICY['source_bytes']
    # Unknown files must not pay down future obligations. Release only phases
    # already sealed and credit only authenticated committed output categories.
    output=Path(launch['output']);credit=0
    if used_bytes(output/'probes')>POLICY['benchmark_bytes']:
        raise OSError('Owned disposable probes exceed the reviewed 4-GiB ceiling; nothing deleted')
    from .execution import cache_bytes,POLICY as execution_policy
    cache=cache_bytes(output)
    if used_bytes(output/'probes')+cache>POLICY['benchmark_bytes']:
        raise OSError('Probes and compiler caches exceed the existing combined 4-GiB allowance')
    if used_bytes(output/'logs')>256*2**20:
        raise OSError('Owned logs exceed the reviewed 256-MiB ceiling; nothing deleted')
    if (output/'source_manifest.json').exists() and launch.get('source_sha256')==verify_snapshot(output):
        credit+=POLICY['source_bytes']  # Frozen source has no future writes.
    if (output/'benchmark.json').exists():
        evidence=checked(output/'benchmark.json')
        if evidence.get('complete') is True and evidence.get('launch_sha256')==launch.get('content_hash'):
            credit+=POLICY['benchmark_bytes']-execution_policy['cache_bytes']  # Keep bounded future compiler headroom reserved.
    if production or launch['auto_production']:
        run=run_directory(output)
        if (run/'restart_index.json').exists():
            index=checked(run/'restart_index.json')
            plan=checked(output/'production.json')
            if index.get('campaign')!=plan['content_hash']:raise ValueError('Storage restart authority changed')
            selected=set()
            for entry in (index['latest'],index.get('previous')):
                if entry is None:continue
                path=owned(run,entry['file'])
                if path.is_file():credit+=min(path.stat().st_size,24*COUNTS['candidate']+16*2**20)
                if entry['state'].get('best_file'):selected.add(entry['state']['best_file'])
            for relative in selected:
                path=owned(run,relative)
                if path.is_file():credit+=min(path.stat().st_size,8*COUNTS['candidate']+2*2**20)
            if (run/'training_complete.json').exists():
                done=checked(run/'training_complete.json');path=run/'best_model_val.pt'
                if done.get('production_sha256')!=plan['content_hash']:raise ValueError('Storage completion authority changed')
                if path.exists():credit+=min(path.stat().st_size,8*COUNTS['candidate']+2*2**20)
                prediction_credit=0
                import re
                for side in (run/'full_validation').glob('file_*.json'):
                    if not re.fullmatch(r'file_[0-4][0-9]\.json',side.name):continue
                    row=checked(side);path=side.with_suffix('.npz')
                    if row['contract'].get('production_sha256')!=plan['content_hash']:
                        raise ValueError('Storage prediction authority changed')
                    if path.is_file():prediction_credit+=path.stat().st_size
                credit+=min(prediction_credit,5000000*48)
    needed=POLICY['reserve_bytes']+max(0,reserved-credit)+extra
    path=Path(launch['output'])
    while not path.exists():path=path.parent
    available=shutil.disk_usage(path).free
    if available<needed:raise OSError(f'Need {needed/2**30:.3f} GiB owned remaining headroom including reserve; '
                                    f'available {available/2**30:.3f} GiB. Nothing deleted.')
    return dict(required_bytes=needed,available_bytes=available,
                advisory='Concurrent campaigns may write; speculative foreign reservations are advisory only.')

def production_spec(output):
    from .evidence import summarize
    output=Path(output);launch=load_launch(output);spec=load(output)
    if D.enabled(launch):
        from . import submission
        return D.training_request(submission,output,launch,spec)
    evidence=checked(output/'benchmark.json');summary=summarize(evidence,spec,launch,packet_root=output)
    if not summary['passed']:raise ValueError('Benchmark not admitted: '+str(summary['failures']))
    from .submission import authenticate_benchmark
    jobs=authenticate_benchmark(output,evidence,launch)
    return hashed(dict(schema=SCHEMA,authorizes_training=True,tasks=[TASK],parameters=COUNTS,
        science=SCIENCE,science_sha256=science_hash(),launch_sha256=launch['content_hash'],
        campaign_sha256=spec['content_hash'],benchmark_sha256=sha(output/'benchmark.json'),
        source_sha256=spec['source_sha256'],environment=spec['environment'],inventory=spec['inventory'],
        data_contents_sha256=spec['data_contents_sha256'],data_config_sha256=spec['data_config_sha256'],
        model_inventories=spec['model_inventories'],initial_parameter_sha256=spec['initial_parameter_sha256'],
        recipes=spec['recipes'],resources=PLATFORM,platform='tigris',runtime=evidence['runtime'],
        identity_policy=IDENTITY_POLICY,
        recommendation=summary['recommendation'],benchmark_jobs=jobs,input_quality_sha256=spec['input_quality_sha256']))

def load_production(output,*,worker=False):
    load(output,worker=worker);saved=checked(Path(output)/'production.json')
    expected=production_spec(output)
    if D.enabled(expected):
        from . import submission
        D.verify_bound(submission,output,expected,saved)
    elif saved!=expected:raise ValueError('Production admission/evidence changed')
    if checked(Path(output)/'production/campaign.json')!=saved:raise ValueError('Production campaign copy changed')
    return saved

def run_directory(output):
    return owned(output,'production/runs/'+TASK['run_id']+'/seed_101')

def review(output):
    from .evidence import summarize
    output=Path(output);launch=load_launch(output)
    if D.enabled(launch):return D.review(sys.modules[__name__],output)
    missing=[name for name in ('campaign.json','benchmark.json') if not (output/name).exists()]
    if missing:return dict(schema=SCHEMA,passed=False,complete=False,authorizes_training=False,
                           failures=['Missing '+', '.join(missing)],recommendation=None)
    try:
        evidence=checked(output/'benchmark.json');result=summarize(evidence,load(output),launch,packet_root=output)
        if result['passed']:
            from .submission import authenticate_benchmark
            result['benchmark_jobs']=authenticate_benchmark(output,evidence,launch)
        return result
    except (ValueError,KeyError,OSError,TypeError) as exc:
        return dict(schema=SCHEMA,passed=False,complete=False,authorizes_training=False,
                    failures=[f'{type(exc).__name__}: {exc}'],recommendation=None)
