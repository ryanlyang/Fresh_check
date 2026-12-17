"""Independent hashed authority, source/data boundaries and owned storage."""
from copy import deepcopy
import importlib.metadata
import inspect
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import sysconfig
from part_ev_fullscale.protocol import digest, file_sha256 as sha, read_json as read
from part_ev_fullscale.protocol import write_json, file_lock
from .config import (SCHEMA,SCIENCE,COUNTS,TASK,PLATFORM,POLICY,PARITY,AMP_GRADIENT_POLICY,RESTART_PROBE_POLICY,
                     recipe,science_hash,budget,DATA_CONFIG_SHA256,DATA_CONFIG_LF_SHA256)

from part_ev_tigris_direct import pipeline as direct

SOURCE_PACKAGES = ('part_ev_tigris_direct','part_ev_reciprocal_refinement','part_ev_fullscale','part_ev_state_compare',
    'part_ev_state_speed','part_ev_message_study','part_layerwise_screen','part_ev_screen',
    'part_ev_gpu_scaling','part_ev_state_fullscale')
SOURCE_FILES = ('part_ev_tigris_direct/__init__.py','part_ev_tigris_direct/pipeline.py',
    'part_ev_tigris_direct/README.md',
    'scripts/run_part_ev_reciprocal_refinement.py','scripts/submit_part_ev_reciprocal_refinement.py',
    'sbatch/run_part_ev_reciprocal_refinement.sh','sbatch/submit_part_ev_reciprocal_refinement.sh',
    'part_ev_state_compare/RECIPROCAL_ENERGY_REFINEMENT_PLAN.md',
    'part_ev_state_compare/LOCKED_JETCLASS_COMPARISON_CONTRACT.md',
    'part_ev_state_compare/ARCHITECTURE_RESEARCH_HANDOFF.md','part_ev_reciprocal_refinement/README.md',
    'part_ev_reciprocal_refinement/IMPLEMENTATION_DECISIONS.md','particle_transformer/data/JetClass/JetClass_full.yaml')

def source_allowed(name):
    p=Path(name)
    return (name in SOURCE_FILES or (len(p.parts)>1 and p.parts[0] in SOURCE_PACKAGES
            and (p.suffix=='.py' or (p.parts[0]=='part_ev_reciprocal_refinement' and p.name=='README.md'))))

def fixture_reference():
    name='part_ev_state_compare/RECIPROCAL_ENERGY_REFINEMENT_PLAN.md'
    return dict(file=name,sha256=sha(Path(__file__).resolve().parents[1]/name),generator='section8_public_tensor_fixture_no_real_data_fitting')

def locked_data_config_sha256(content):
    """Recognize only the two exact LF/CRLF encodings; return actual byte identity.

    This never parses/reserializes YAML or rewrites a file. The campaign remains
    bound to the raw frozen bytes even if another encoding has identical text.
    """
    actual=hashlib.sha256(content).hexdigest()
    lf=content.replace(b'\r\n',b'\n')
    if (actual not in (DATA_CONFIG_SHA256,DATA_CONFIG_LF_SHA256)
            or hashlib.sha256(lf).hexdigest()!=DATA_CONFIG_LF_SHA256
            or hashlib.sha256(lf.replace(b'\n',b'\r\n')).hexdigest()!=DATA_CONFIG_SHA256):
        raise ValueError('Locked JetClass_full.yaml bytes changed: actual SHA256='+actual+
                         '; approved LF='+DATA_CONFIG_LF_SHA256+'; approved CRLF='+DATA_CONFIG_SHA256)
    return actual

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
    import torch
    reference=reference_metadata()
    attention={name:hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() for name,fn in (
      ('multi_head_attention_forward',torch.nn.functional.multi_head_attention_forward),
      ('MultiheadAttention.forward',torch.nn.MultiheadAttention.forward))}
    row=environment();row.update(reference=reference,native_attention_source=attention,
        cudnn_version=torch.backends.cudnn.version())
    roots=sorted({sysconfig.get_path(n) for n in ('purelib','platlib')})
    row['installed_distributions']=dict(sorted((d.metadata['Name'].lower(),d.version)
        for d in importlib.metadata.distributions(path=roots) if d.metadata['Name']))
    return row

def verify_host(launch):
    if (platform.system()!='Linux' or platform.machine()!=PLATFORM['machine']
            or Path(sys.executable).resolve()!=Path(launch['python']).resolve()):
        raise ValueError('Use the recorded Linux aarch64 Tigris interpreter')

def load_launch(output,*,worker=False):
    output=Path(output).resolve(strict=True);row=checked(output/'launch.json')
    direct.check_limits(row)
    expected=dict(schema=SCHEMA,science_sha256=science_hash(),output=str(output),
        platform='tigris',resources=PLATFORM,policy=direct.effective_policy(POLICY,row),tasks=[TASK],
        source_sha256=verify_snapshot(output),storage_policy='owned_remaining_plus_reserve_v1',
        allow_segmented=False,max_continuations=0,single_training_allocation=True)
    if (any(row.get(k)!=v for k,v in expected.items())
            or output.parent!=Path(row['repo'])/'checkpoints/part_ev_reciprocal_refinement'
            or row.get('auto_production') is not True
            or any(row.get(k) is not None and (type(row[k]) is not int or row[k]<1) for k in ('max_train_hours','max_evaluate_hours'))):
        raise ValueError('Reciprocal-refinement launch/location/authority changed')
    if row.get('allocation_limit_hours') is not None and (type(row['allocation_limit_hours']) not in (int,float) or not math.isfinite(row['allocation_limit_hours']) or row['allocation_limit_hours']<=0):
        raise ValueError('Invalid reviewed per-allocation ceiling')
    if type(row.get('single_training_allocation',False)) is not bool:
        raise ValueError('Invalid reviewed single-training-allocation choice')
    import re
    if (not isinstance(row.get('account'),str) or not isinstance(row.get('qos'),str)
            or not re.fullmatch('[A-Za-z0-9_.-]+',row['account']) or not re.fullmatch('[A-Za-z0-9_.-]+',row['qos'])
            or not isinstance(row.get('qos_preflight'),dict) or row['qos_preflight'].get('qos')!=row['qos']
            or row['qos_preflight'].get('account')!=row['account']):raise ValueError('Missing frozen actual account/QoS preflight')
    if worker:
        verify_host(row)
        if Path(__file__).resolve().parents[1]!=output/'source':
            raise ValueError('Worker imported live checkout instead of frozen source')
        for name,module in tuple(sys.modules.items()):
            if name.split('.')[0] in SOURCE_PACKAGES and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(output/'source'):
                    raise ValueError('Imported dependency escaped frozen source: '+name)
    return row

def data_records(inventory):
    if set(inventory.get('splits',{}))!={'train','val'}:raise ValueError('Train/val only; no test access')
    from part_ev_fullscale.data import CLASSES,SPLITS
    root=Path(inventory['data_root'])
    for split in ('train','val'):
        row=inventory['splits'][split];records=row['files'];directory=root/'Pythia'/SPLITS[split][0]
        names={f'{label}_{i:03d}.root' for label in CLASSES for i in SPLITS[split][1]}
        if (len(records)!=len(names) or {r['name'] for r in records}!=names
                or row['file_count']!=len(names) or row['event_count']!=len(names)*100000
                or row['expected_event_count']!=len(names)*100000 or Path(row['directory'])!=directory
                or any(r['num_entries']!=100000 or Path(r['path'])!=directory/r['name'] for r in records)):
            raise ValueError('Exact official train/validation membership/population required')
    return [r for split in ('train','val') for r in inventory['splits'][split]['files']]

def verify_data(spec,*,contents=False):
    from part_ev_fullscale.data import DATA_CONFIG
    actual=locked_data_config_sha256(DATA_CONFIG.read_bytes())
    if actual!=spec['data_config_sha256']:raise ValueError('Locked preprocessing YAML changed')
    records=data_records(spec['inventory'])
    if set(spec['data_contents'])!={r['path'] for r in records}:raise ValueError('Data content identity membership changed')
    for row in records:
        p=Path(row['path']);st=p.lstat()
        if p.is_symlink() or not p.is_file() or st.st_size!=row['size_bytes'] or st.st_mtime_ns!=row['mtime_ns']:
            raise ValueError('Prepared train/val file metadata changed: '+str(p))
    if contents:
        observed={r['path']:sha(r['path']) for r in records}
        if observed!=spec['data_contents']:raise ValueError('Train/validation data bytes changed')

def prepare(output):
    from part_ev_fullscale.data import inspect_dataset,DATA_CONFIG,_validated_config
    from .model import build_model,inventory as parameter_inventory
    from .runtime import parameter_digest
    from .quality import audit
    from .verification import math_checks
    from .evidence import validate_math
    import torch
    output=Path(output);launch=load_launch(output,worker=True)
    data_config_sha256=locked_data_config_sha256(DATA_CONFIG.read_bytes())
    _validated_config(DATA_CONFIG)
    if (output/'campaign.json').exists():raise FileExistsError('Already prepared; use a new output')
    check_storage(launch);env=runtime_environment()
    if env!=launch['environment'] or env['torch_cuda'] is None:raise ValueError('Preparation environment changed')
    # This fixed synthetic control calibration precedes every ROOT/validation probe.
    from .controls import calibrate,reconstruct
    from .packets import save
    calibration=calibrate();reconstruct(calibration)
    control_calibration=save(output,'probes/math/control_calibration.pt',calibration,limit=8*2**20)
    data=inspect_dataset(launch['data'],include_test=False,check_entries=True)
    contents={r['path']:sha(r['path']) for r in data_records(data)}
    quality=audit(data);write(output/'input_quality.json',hashed(quality))
    inventories={};initial={};linears={};buffers={}
    for arm in COUNTS:
        model=build_model(arm)
        inventories[arm]=parameter_inventory(model);initial[arm]=parameter_digest(model)
        linears[arm]=sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
        buffers[arm]=[dict(name=n,shape=list(v.shape),dtype=str(v.dtype)) for n,v in model.named_buffers()]
        if arm=='candidate':model.validate_buffers()
        del model
    mathematical=math_checks(small=True,packet_root=output);validate_math(mathematical,small=True,packet_root=output)
    spec=hashed(dict(schema=SCHEMA,launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science=SCIENCE,science_sha256=science_hash(),parameters=COUNTS,tasks=[TASK],
        recipes={'ranger_full_v1':recipe()},policy=direct.effective_policy(POLICY,launch),parity=PARITY,resources=PLATFORM,
        amp_gradient_policy=AMP_GRADIENT_POLICY,amp_gradient_fixtures=amp_fixtures(),
        restart_probe_policy=RESTART_PROBE_POLICY,
        environment=env,inventory=data,data_contents=contents,data_contents_sha256=digest(contents),
        data_config_sha256=data_config_sha256,model_inventories=inventories,buffer_inventories=buffers,
        linear_inventories=linears,initial_parameter_sha256=initial,cpu_math=mathematical,control_calibration=control_calibration,
        input_quality_sha256=sha(output/'input_quality.json'),fixture_spec_reference=fixture_reference(),authorizes_training=False))
    write(output/'campaign.json',spec);return spec

def load(output,*,worker=False,environment=True):
    output=Path(output);launch=load_launch(output,worker=worker);row=checked(output/'campaign.json')
    fixed=dict(schema=SCHEMA,launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science=SCIENCE,science_sha256=science_hash(),parameters=COUNTS,tasks=[TASK],
        recipes={'ranger_full_v1':recipe()},policy=direct.effective_policy(POLICY,launch),parity=PARITY,resources=PLATFORM,
        amp_gradient_policy=AMP_GRADIENT_POLICY,amp_gradient_fixtures=amp_fixtures(),
        restart_probe_policy=RESTART_PROBE_POLICY,
        fixture_spec_reference=fixture_reference(),authorizes_training=False)
    if any(row.get(k)!=v for k,v in fixed.items()):raise ValueError('Prepared reciprocal energy refinement contract changed')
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
    from .runtime import parameter_digest
    for arm in COUNTS:
        model=build_model(arm)
        buffers=[dict(name=n,shape=list(v.shape),dtype=str(v.dtype)) for n,v in model.named_buffers()]
        linears=sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
        if (row['model_inventories'][arm]!=parameter_inventory(model) or row['buffer_inventories'][arm]!=buffers
                or row['linear_inventories'][arm]!=linears or row['initial_parameter_sha256'][arm]!=parameter_digest(model)):
            raise ValueError('Prepared topology/initialization differs from frozen executable')
        del model
    from .evidence import validate_math
    validate_math(row['cpu_math'],small=True,packet_root=output)
    if sha(output/'input_quality.json')!=row['input_quality_sha256']:raise ValueError('Input quality authority changed')
    from .quality import validate as validate_quality
    validate_quality(checked(output/'input_quality.json'),row['inventory'])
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

def proof_storage(output):
    """Sealed proof categories; publication temporaries require extra headroom."""
    import re
    categories={k:dict(files=0,bytes=0) for k in ('states','gradients','forward','shared','other')}
    bounds={'states':(96,64*2**20),'gradients':(3,48*2**20),'forward':(16,8*2**20),'shared':(1,128*2**20)}
    for path in (Path(output)/'probes').rglob('*'):
        if path.is_symlink():raise ValueError('Proof symlink forbidden')
        if not path.is_file():continue
        name=path.relative_to(Path(output)/'probes').as_posix()
        if re.fullmatch(r'states/[0-9a-f]{64}\.pt',name):category='states'
        elif re.fullmatch(r'gradients/n\d+_s\d+\.pt',name):category='gradients'
        elif re.fullmatch(r'forward/n\d+_s\d+\.pt',name):category='forward'
        elif name=='numerical_state_complete.pt':category='shared'
        else:category='other'
        size=path.stat().st_size;row=categories[category];row['files']+=1;row['bytes']+=size
        if category in bounds and (row['files']>bounds[category][0] or size>bounds[category][1]):raise ValueError('Sealed proof category bound: '+category)
    if categories['other']['bytes']>256*2**20:raise ValueError('Other mathematical/transcript evidence exceeds 256 MiB')
    if sum(r['bytes'] for r in categories.values())>POLICY['benchmark_bytes']:raise ValueError('Combined sealed proof bound')
    return categories

def amp_fixtures():
    return AMP_GRADIENT_POLICY

def check_write_reserve(output,bytes_bound):
    path=Path(output)
    while not path.exists():path=path.parent
    available=shutil.disk_usage(path).free
    if available<POLICY['reserve_bytes']+bytes_bound:raise OSError('Insufficient free reserve for owned atomic publication; no cleanup performed')

def written_proof_credit(output):
    path=Path(output)/'owned_write_index.json'
    if not path.exists():return 0
    row=checked(path)
    if row.get('schema')!='reciprocal_owned_writes_v1' or not isinstance(row.get('files'),dict):raise ValueError('Owned-write identity index changed')
    credit=0
    for relative,ref in row['files'].items():
        import re
        if (set(ref)!={'file','sha256','bytes'} or ref.get('file')!=relative or not relative.startswith('probes/')
                or type(ref['bytes']) is not int or ref['bytes']<0 or not isinstance(ref['sha256'],str)
                or not re.fullmatch('[0-9a-f]{64}',ref['sha256'])):raise ValueError('Owned proof-credit namespace/identity')
        file=owned(output,relative)
        # Reclaimed, redundant I/O/provisional objects give no credit. Required
        # raw nodes are still independently demanded by the admission graph.
        if not file.exists():continue
        if not file.is_file() or file.stat().st_size!=ref['bytes'] or sha(file)!=ref['sha256']:raise ValueError('Owned proof-credit bytes changed')
        credit+=ref['bytes']
    return min(credit,POLICY['benchmark_bytes'])

def check_storage(launch,*,production=False,extra=0):
    reserved=budget() if production or launch['auto_production'] else POLICY['benchmark_bytes']+POLICY['source_bytes']
    # Unknown files must not pay down future obligations. Release only phases
    # already sealed and credit only authenticated committed output categories.
    output=Path(launch['output']);credit=0
    if used_bytes(output/'probes')>POLICY['benchmark_bytes']:
        raise OSError('Owned disposable probes exceed the reviewed 8-GiB ceiling; nothing deleted')
    if used_bytes(output/'logs')>256*2**20:
        raise OSError('Owned logs exceed the reviewed 256-MiB ceiling; nothing deleted')
    if (output/'source_manifest.json').exists() and launch.get('source_sha256')==verify_snapshot(output):
        credit+=POLICY['source_bytes']  # Frozen source has no future writes.
    if (output/'benchmark.json').exists():
        evidence=checked(output/'benchmark.json')
        if evidence.get('complete') is True and evidence.get('launch_sha256')==launch.get('content_hash'):
            credit+=POLICY['benchmark_bytes']  # Disposable evidence is sealed.
        else:credit+=written_proof_credit(output)
    else:credit+=written_proof_credit(output)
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
                for side in (run/'full_validation').glob('file_*.json'):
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
    if direct.enabled(launch):
        from . import submission
        from . import controls, packets
        controls.reconstruct(packets.load(output,spec['control_calibration']))
        return direct.training_request(submission,output,launch,spec)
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
        amp_gradient_policy=AMP_GRADIENT_POLICY,amp_gradient_fixtures=spec['amp_gradient_fixtures'],
        recommendation=summary['recommendation'],benchmark_jobs=jobs,input_quality_sha256=spec['input_quality_sha256']))

def load_production(output,*,worker=False):
    load(output,worker=worker);saved=checked(Path(output)/'production.json')
    expected=production_spec(output)
    if direct.enabled(expected):
        from . import submission
        direct.verify_bound(submission,output,expected,saved)
    elif saved!=expected:raise ValueError('Production admission/evidence changed')
    if checked(Path(output)/'production/campaign.json')!=saved:raise ValueError('Production campaign copy changed')
    return saved

def run_directory(output):
    return owned(output,'production/runs/'+TASK['run_id']+'/seed_101')

def review(output):
    from .evidence import summarize
    output=Path(output);launch=load_launch(output)
    if direct.enabled(launch):return direct.review(sys.modules[__name__],output)
    missing=[name for name in ('campaign.json','benchmark.json') if not (output/name).exists()]
    if missing:return dict(schema=SCHEMA,passed=False,complete=False,authorizes_training=False,
                           failures=['Missing '+', '.join(missing)],recommendation=None)
    try:
        evidence=checked(output/'benchmark.json');result=summarize(evidence,load(output),launch,packet_root=output)
        if result['passed']:
            from .submission import authenticate_benchmark
            result['benchmark_jobs']=authenticate_benchmark(output,evidence,launch)
            result['authorizes_training']=True
        return result
    except (ValueError,KeyError,OSError,TypeError) as exc:
        return dict(schema=SCHEMA,passed=False,complete=False,authorizes_training=False,
                    failures=[f'{type(exc).__name__}: {exc}'],recommendation=None)
