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
from .config import (SCHEMA,SCIENCE,COUNTS,TASK,PLATFORM,POLICY,PARITY,IDENTITY_POLICY,
                     recipe,science_hash,budget)
from .public_source_contract import ARTIFACTS
from .audit import CONTRACT_SHA256

SOURCE_PACKAGES = ('part_ev_origin_tracking','part_ev_fullscale','part_ev_state_compare',
    'part_ev_state_speed','part_ev_message_study','part_layerwise_screen','part_ev_screen',
    'part_ev_gpu_scaling','part_ev_state_fullscale')
SOURCE_FILES = ('scripts/run_part_ev_origin_tracking.py','scripts/submit_part_ev_origin_tracking.py',
    'sbatch/run_part_ev_origin_tracking.sh','sbatch/submit_part_ev_origin_tracking.sh',
    'part_ev_state_compare/LATENT_COMMON_ORIGIN_TRACKING_PLAN.md',
    'part_ev_origin_tracking/IMPLEMENTATION_DECISIONS.md',
    'part_ev_origin_tracking/PUBLIC_SOURCE_AUDIT.md',
    'part_ev_origin_tracking/public_sources/.gitattributes',
    'particle_transformer/data/JetClass/JetClass_full.yaml')+tuple(
        'part_ev_origin_tracking/public_sources/'+row['local'] for row in ARTIFACTS)

def source_allowed(name):
    p=Path(name)
    return (name in SOURCE_FILES or (len(p.parts)>1 and p.parts[0] in SOURCE_PACKAGES
            and (p.suffix=='.py' or (p.parts[0]=='part_ev_origin_tracking' and p.name=='README.md'))))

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
    row=environment();roots=sorted({sysconfig.get_path(n) for n in ('purelib','platlib')})
    row['installed_distributions']=dict(sorted((d.metadata['Name'].lower(),d.version)
        for d in importlib.metadata.distributions(path=roots) if d.metadata['Name']))
    return row

def verify_host(launch):
    if (platform.system()!='Linux' or platform.machine()!=PLATFORM['machine']
            or Path(sys.executable).resolve()!=Path(launch['python']).resolve()):
        raise ValueError('Use the recorded Linux aarch64 Tigris interpreter')

def load_launch(output,*,worker=False):
    output=Path(output).resolve(strict=True);row=checked(output/'launch.json')
    expected=dict(schema=SCHEMA,science_sha256=science_hash(),output=str(output),
        measurement_contract_sha256=CONTRACT_SHA256,
        platform='tigris',resources=PLATFORM,policy=POLICY,tasks=[TASK],
        source_sha256=verify_snapshot(output),storage_policy='owned_remaining_plus_reserve_v1')
    if (any(row.get(k)!=v for k,v in expected.items())
            or output.parent!=Path(row['repo'])/'checkpoints/part_ev_origin_tracking'
            or type(row.get('auto_production')) is not bool
            or type(row.get('max_train_hours')) is not int or not 1<=row['max_train_hours']<=480
            or type(row.get('max_evaluate_hours')) is not int or not 1<=row['max_evaluate_hours']<=24):
        raise ValueError('Common-origin launch/location/authority changed')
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
    # Declared contract first; actual native input quality is checked below.
    launch=load_launch(output,worker=True)
    from . import audit,quality
    audit.require_contract(launch['measurement_contract_sha256'])
    from part_ev_fullscale.data import inspect_dataset,DATA_CONFIG
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_state_compare.identity import state_inventory,exact_state
    from .model import build_model,inventory as parameter_inventory,head_key
    from .runtime import parameter_digest
    import torch
    output=Path(output);launch=load_launch(output,worker=True)
    if (output/'campaign.json').exists():raise FileExistsError('Already prepared; use a new output')
    check_storage(launch)
    env=runtime_environment()
    if env!=launch['environment'] or env['torch_cuda'] is None:
        raise ValueError('Use the unchanged CUDA-enabled preparation environment')
    # Explicitly avoids inspecting/opening the independent test split.
    data=inspect_dataset(launch['data'],include_test=False,check_entries=True)
    contents={r['path']:sha(r['path']) for r in data_records(data)}
    quality_evidence=quality.run(data,contents,sha(DATA_CONFIG))
    write(output/'input_quality.json',hashed(quality_evidence))
    quality.validate(quality_evidence,data,contents,sha(DATA_CONFIG))
    seed_everything(101);control=build_model('control')
    native=state_inventory(control);shared={k:v.clone() for k,v in control.state_dict().items()}
    linear_layout=lambda m:sorted(n for n,v in m.named_modules() if isinstance(v,(torch.nn.Linear,torch.nn.Conv1d)))
    inventories={'control':parameter_inventory(control)};initial={'control':parameter_digest(control)}
    linears={'control':linear_layout(control)}
    del control
    seed_everything(101);candidate=build_model()
    exact_state({k:v for k,v in candidate.state_dict().items() if not head_key(k)},shared,native)
    inventories['tracking']=parameter_inventory(candidate);initial['tracking']=parameter_digest(candidate)
    linears['tracking']=linear_layout(candidate)
    # Real capability/autograd probe, not a version-only whitelist.
    from .verification import math_checks
    math_evidence=math_checks(torch.device('cpu'),small=True)
    measurement_audit=audit.prepared(quality_evidence,math_evidence,data,contents,sha(DATA_CONFIG))
    write(output/'measurement_audit.json',hashed(measurement_audit))
    spec=hashed(dict(schema=SCHEMA,launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science=SCIENCE,science_sha256=science_hash(),parameters=COUNTS,tasks=[TASK],
        recipes={'ranger_full_v1':recipe()},policy=POLICY,parity=PARITY,identity_policy=IDENTITY_POLICY,
        environment=env,inventory=data,data_contents=contents,data_contents_sha256=digest(contents),
        data_config_sha256=sha(DATA_CONFIG),model_inventories=inventories,identity_inventory=native,
        linear_inventories=linears,
        initial_parameter_sha256=initial,cpu_math=math_evidence,authorizes_training=False,
        measurement_contract_sha256=CONTRACT_SHA256,measurement_audit=measurement_audit,
        measurement_audit_sha256=sha(output/'measurement_audit.json')))
    write(output/'campaign.json',spec);return spec

def load(output,*,worker=False,environment=True):
    from .audit import require_contract,validate_prepared
    output=Path(output);launch=load_launch(output,worker=worker);row=checked(output/'campaign.json')
    require_contract(launch['measurement_contract_sha256'])
    fixed=dict(schema=SCHEMA,launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science=SCIENCE,science_sha256=science_hash(),parameters=COUNTS,tasks=[TASK],
        recipes={'ranger_full_v1':recipe()},policy=POLICY,parity=PARITY,identity_policy=IDENTITY_POLICY,
        authorizes_training=False,measurement_contract_sha256=CONTRACT_SHA256)
    if any(row.get(k)!=v for k,v in fixed.items()):raise ValueError('Prepared common-origin contract changed')
    if digest(row['data_contents'])!=row['data_contents_sha256']:
        raise ValueError('Data content evidence changed')
    if sha(output/'measurement_audit.json')!=row['measurement_audit_sha256']:
        raise ValueError('Prepared measurement audit payload changed')
    saved_audit=checked(output/'measurement_audit.json')
    if {k:v for k,v in saved_audit.items() if k!='content_hash'}!=row['measurement_audit']:
        raise ValueError('Prepared measurement audit/campaign mismatch')
    if checked(output/'input_quality.json')!=hashed(row['measurement_audit']['input_quality']):
        raise ValueError('Prepared raw input quality payload changed')
    validate_prepared(row['measurement_audit'],row)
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
        raise OSError('Owned disposable probes exceed the reviewed 2-GiB ceiling; nothing deleted')
    if used_bytes(output/'logs')>256*2**20:
        raise OSError('Owned logs exceed the reviewed 256-MiB ceiling; nothing deleted')
    if (output/'source_manifest.json').exists() and launch.get('source_sha256')==verify_snapshot(output):
        credit+=POLICY['source_bytes']  # Frozen source has no future writes.
    if (output/'benchmark.json').exists():
        evidence=checked(output/'benchmark.json')
        if evidence.get('complete') is True and evidence.get('launch_sha256')==launch.get('content_hash'):
            credit+=POLICY['benchmark_bytes']  # Disposable evidence is sealed.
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
                if path.is_file():credit+=min(path.stat().st_size,24*COUNTS['tracking']+16*2**20)
                if entry['state'].get('best_file'):selected.add(entry['state']['best_file'])
            for relative in selected:
                path=owned(run,relative)
                if path.is_file():credit+=min(path.stat().st_size,8*COUNTS['tracking']+2*2**20)
            if (run/'training_complete.json').exists():
                done=checked(run/'training_complete.json');path=run/'best_model_val.pt'
                if done.get('production_sha256')!=plan['content_hash']:raise ValueError('Storage completion authority changed')
                if path.exists():credit+=min(path.stat().st_size,8*COUNTS['tracking']+2*2**20)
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
    evidence=checked(output/'benchmark.json');summary=summarize(evidence,spec,launch)
    if not summary['passed']:raise ValueError('Benchmark not admitted: '+str(summary['failures']))
    return hashed(dict(schema=SCHEMA,authorizes_training=True,tasks=[TASK],parameters=COUNTS,
        science=SCIENCE,science_sha256=science_hash(),launch_sha256=launch['content_hash'],
        campaign_sha256=spec['content_hash'],benchmark_sha256=sha(output/'benchmark.json'),
        source_sha256=spec['source_sha256'],environment=spec['environment'],inventory=spec['inventory'],
        data_contents_sha256=spec['data_contents_sha256'],data_config_sha256=spec['data_config_sha256'],
        model_inventories=spec['model_inventories'],initial_parameter_sha256=spec['initial_parameter_sha256'],
        measurement_contract_sha256=CONTRACT_SHA256,measurement_audit=spec['measurement_audit'],
        measurement_audit_sha256=spec['measurement_audit_sha256'],
        recipes=spec['recipes'],resources=PLATFORM,platform='tigris',runtime=evidence['runtime'],
        recommendation=summary['recommendation']))

def load_production(output,*,worker=False):
    load(output,worker=worker);saved=checked(Path(output)/'production.json')
    if saved!=production_spec(output):raise ValueError('Production admission/evidence changed')
    if checked(Path(output)/'production/campaign.json')!=saved:raise ValueError('Production campaign copy changed')
    return saved

def run_directory(output):
    return owned(output,'production/runs/'+TASK['run_id']+'/seed_101')

def review(output):
    from .evidence import summarize
    output=Path(output);launch=load_launch(output)
    missing=[name for name in ('input_quality.json','measurement_audit.json','campaign.json','benchmark.json')
             if not (output/name).exists()]
    if missing:return dict(schema=SCHEMA,passed=False,complete=False,authorizes_training=False,
                           failures=['Missing '+', '.join(missing)],recommendation=None)
    try:return summarize(checked(output/'benchmark.json'),load(output),launch)
    except (ValueError,KeyError,OSError,TypeError) as exc:
        return dict(schema=SCHEMA,passed=False,complete=False,authorizes_training=False,
                    failures=[f'{type(exc).__name__}: {exc}'],recommendation=None)

