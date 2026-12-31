"""Authenticate the candidate, historical controller and new retry snapshot."""
import hashlib
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from .policy import PACKAGE,DIRECTORY,digest

ADAPTER='part_ev_reciprocal_v2_fp32_sporc_retry4d8'
FILES={ADAPTER+'/'+n for n in ('__init__.py','policy.py','source.py','controller.py','cli.py','cancel.py','README.md')}
FILES|={'scripts/submit_'+ADAPTER+'.py','scripts/run_'+ADAPTER+'.py',
    'sbatch/submit_'+ADAPTER+'.sh','sbatch/run_'+ADAPTER+'.sh'}

# The historical controller is an unchanged dependency in this new snapshot.
from part_ev_reciprocal_v2_fp32_sporc_retry5d.source import FILES as HISTORICAL_FILES
FILES |= HISTORICAL_FILES


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path):
    row=json.loads(Path(path).read_text(encoding='utf-8'))
    if row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):raise ValueError('Artifact checksum mismatch: '+str(path))
    return row


def inventory(root):
    result={}
    for p in Path(root).rglob('*'):
        if p.is_symlink():raise ValueError('Source symlink forbidden')
        if p.is_file():result[p.relative_to(root).as_posix()]=sha(p)
    return result


def original(output,*,worker=False):
    output=Path(output).resolve(strict=True)
    launch=checked(output/'launch.json');manifest=json.loads((output/'source_manifest.json').read_text())
    if (launch.get('schema')!=PACKAGE+'_v1' or launch.get('platform')!='sporc' or launch.get('output')!=str(output)
        or output.parent!=Path(launch['repo'])/'checkpoints'/PACKAGE
        or launch['source_sha256']!=digest(manifest) or inventory(output/'source')!=manifest):
        raise ValueError('Original admitted reciprocal FP32 snapshot/location changed')
    root=output/'source'
    for name,module in tuple(sys.modules.items()):
        if name.startswith('part_ev_') and not any(name==a or name.startswith(a+'.') for a in (ADAPTER,'part_ev_reciprocal_v2_fp32_sporc_retry5d','part_ev_reciprocal_v2_fp32_sporc_allocation')) and getattr(module,'__file__',None):
            if not Path(module.__file__).resolve().is_relative_to(root):raise ValueError('Original source namespace already came from another checkout')
    sys.path.insert(0,str(root));ctx=importlib.import_module(PACKAGE+'.context').context()
    ctx.protocol.load_launch(output,worker=worker)
    precision=importlib.import_module('part_ev_reciprocal_v2_fp32_source.policy')
    precision.require_policy()
    if (ctx.C.METHOD!='reciprocal_refinement' or ctx.C.COUNTS['candidate']!=1238324
        or ctx.C.POLICY.get('core_precision')!=precision.CORE_PRECISION
        or ctx.C.MASS_POLICY!='native_fp32_materialized_mass_finite_program_v1'
        or ctx.C.GEOMETRY_POLICY!='native_fp32_coordinate_qualification_and_replay_v1'):
        raise ValueError('Use the admitted FP32-core reciprocal v2 two-A100 candidate')
    return ctx


def verify(output):
    root=Path(output)/DIRECTORY
    if root.is_symlink() or (root/'source').is_symlink():raise ValueError('Allocation source symlink forbidden')
    row=checked(root/'snapshot.json')
    if set(row['files'])!=FILES or inventory(root/'source')!=row['files']:
        raise ValueError('Complete frozen allocation-controller source required')
    return row


def freeze(repo,output,protocol):
    repo=Path(repo).resolve();root=Path(output)/DIRECTORY
    if root.exists():return verify(output)
    dirty=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','-z','--untracked-files=all'],text=True)
    for record in dirty.split('\0'):
        name=record[3:] if len(record)>2 and record[2]==' ' else record
        if name in FILES:raise ValueError('Commit/push/pull allocation-controller dependencies first: '+name)
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    names=set(subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only',commit],text=True).splitlines())
    if not FILES<=names:raise ValueError('Allocation-controller dependencies are not committed')
    blob=subprocess.check_output(['git','-C',str(repo),'archive','--format=tar',commit,'--',*sorted(FILES)])
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as archive:
        members=archive.getmembers()
        if any(not m.isfile() and not m.isdir() or Path(m.name).is_absolute() or '..' in Path(m.name).parts for m in members):
            raise ValueError('Noncanonical allocation-controller archive')
        files={m.name:archive.extractfile(m).read() for m in members if m.isfile()}
    if set(files)!=FILES:raise ValueError('Incomplete allocation-controller archive')
    if sum(map(len,files.values()))>2**20:raise ValueError('Allocation-controller source exceeds its 1-MiB bound')
    protocol.check_storage(protocol.load_launch(output),extra=2**20)
    # A partial freeze is deliberately not overwritten/retried as a fresh run.
    root.mkdir()
    for name,data in files.items():
        target=root/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    row=protocol.hashed(dict(commit=commit,files=inventory(root/'source')))
    protocol.write(root/'snapshot.json',row)
    (root/'snapshot.sha256').write_text('\n'.join(f'{value}  source/{name}' for name,value in sorted(row['files'].items()))+'\n',encoding='utf-8')
    protocol.sync_directory(root);return verify(output)
