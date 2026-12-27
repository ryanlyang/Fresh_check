"""Additive committed snapshot; no original payload copies or campaign writes."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from part_ev_reciprocal_core_precision import protocol as Q
from . import policy as K

plain, owned, sha, checked, sealed, write, inventory = Q.plain, Q.owned, Q.sha, Q.checked, Q.sealed, Q.write, Q.inventory
read, verify_ref, tensor_load = Q.read, Q.verify_ref, Q.tensor_load
FILES = {K.PACKAGE + '/' + name for name in (
    '__init__.py', 'policy.py', 'protocol.py', 'readiness.py', 'intervention.py',
    'precision.py', 'compute.py', 'cli.py', 'README.md')}
FILES |= {'scripts/manage_part_ev_reciprocal_fp32_core.py', 'scripts/review_part_ev_reciprocal_fp32_readiness.py',
          'scripts/investigate_part_ev_reciprocal_core_derivatives.py', 'scripts/analyze_part_ev_reciprocal_core_traces.py',
          'sbatch/run_part_ev_reciprocal_fp32_core.sh'}


def overlay(repo):
    dirty = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '-z', '--untracked-files=all'], text=True)
    if any((r[3:] if len(r) > 2 and r[2] == ' ' else r) in FILES for r in dirty.split('\0')):
        raise ValueError('Commit/synchronize the exact diagnostic dependencies first')
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    data = subprocess.check_output(['git', '-C', str(repo), 'archive', '--format=tar', commit, '--', *sorted(FILES)])
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as archive:
        files = {}
        for member in archive.getmembers():
            if member.isdir():
                continue
            if not member.isfile() or member.name not in FILES:
                raise ValueError('Unexpected committed source archive member')
            if member.name in files:
                raise ValueError('Duplicate source archive member')
            files[member.name] = archive.extractfile(member).read()
    if set(files) != FILES:
        raise ValueError('Complete committed additive dependency set required')
    return commit, files


def origin(diagnostic):
    diagnostic = plain(diagnostic)
    req = checked(diagnostic / 'request.json')
    manifest = read(diagnostic / 'source_manifest.json')
    if (req.get('schema') != 'reciprocal_v2_a100_core_precision_investigation_v1'
        or req.get('output') != str(diagnostic) or req.get('source_sha256') != K.digest(manifest)
        or inventory(diagnostic / 'source') != manifest):
        raise ValueError('Exact saved core-precision diagnostic source required')
    return req, manifest


def prerequisite(diagnostic, derivative, repo, python):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    result = subprocess.run([python, '-B', str(repo / 'scripts/review_part_ev_reciprocal_fp32_readiness.py'),
        '--diagnostic', str(diagnostic), '--derivative-report', str(derivative)], env=env, text=True,
        stdout=subprocess.PIPE, check=True)
    row = json.loads(result.stdout)
    if (row.get('schema') != K.SCHEMA or row.get('content_hash') != K.digest({k: v for k, v in row.items() if k != 'content_hash'})
        or row.get('original_diagnostic') != str(diagnostic)
        or any(row.get(k) is not False for k in ('authorizes_training', 'changes_admission', 'adopts_alternative'))):
        raise ValueError('Complete isolated CPU prerequisite required')
    return row


def reserve(output, amount):
    parent = Path(output)
    while not parent.exists():
        parent = parent.parent
    if shutil.disk_usage(parent).free < K.RESERVE + amount:
        raise OSError('Insufficient bounded diagnostic headroom; nothing deleted')


def prepare(diagnostic, derivative, output, repo):
    diagnostic, derivative, output, repo = map(plain, (diagnostic, derivative, output, repo))
    old, manifest = origin(diagnostic)
    if output.exists():
        raise FileExistsError('Use a fresh standalone diagnostic directory')
    for base in (diagnostic, plain(old['original'])):
        if output.is_relative_to(base) or base.is_relative_to(output):
            raise ValueError('Separate diagnostic and all original campaign inputs required')
    commit, extra = overlay(repo)
    if set(extra) & set(manifest):
        raise ValueError('Only an additive diagnostic source overlay is permitted')
    size = sum((diagnostic / 'source' / n).stat().st_size for n in manifest) + sum(map(len, extra.values()))
    if size > K.SOURCE_LIMIT:
        raise ValueError('Bounded source budget exceeded')
    reserve(output, size + K.RAW_LIMIT)
    # The prerequisite runs before creating the new output, and cannot use any
    # live import from this manager's process in place of the frozen source.
    ready = prerequisite(diagnostic, derivative, repo, old['python'])
    if ready['original_request_sha256'] != old['content_hash'] or ready['original_diagnostic_source_sha256'] != old['source_sha256']:
        raise ValueError('Prerequisite/source binding changed')
    output.mkdir(parents=True)
    (output / 'logs').mkdir()
    for name in manifest:
        dst = owned(output, 'source/' + name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(owned(diagnostic / 'source', name), dst)
    for name, data in extra.items():
        dst = owned(output, 'source/' + name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    metadata = {}
    for src, name in ((diagnostic / 'request.json', 'original_request.json'),
                      (diagnostic / 'source_manifest.json', 'original_source_manifest.json'),
                      (diagnostic / 'base/launch.json', 'base_launch.json'),
                      (diagnostic / 'base/campaign.json', 'base_campaign.json')):
        shutil.copyfile(src, output / name)
        metadata[name] = sha(output / name)
    write(output / 'prerequisite.json', ready)
    metadata['prerequisite.json'] = sha(output / 'prerequisite.json')
    fresh = inventory(output / 'source')
    write(output / 'source_manifest.json', fresh)
    request = dict(schema=K.SCHEMA, output=str(output), original_diagnostic=str(diagnostic),
        python=old['python'], commit=commit, configuration=K.configuration(), source_sha256=K.digest(fresh),
        overlay={name: fresh[name] for name in extra}, metadata=metadata,
        prerequisite_sha256=ready['content_hash'], authorizes_training=False)
    write(output / 'request.json', sealed(request))
    load(output)
    if origin(diagnostic) != (old, manifest):
        raise ValueError('Original source changed during preparation')
    return request, ready


def load(output):
    output = plain(output)
    req = checked(output / 'request.json')
    manifest = read(output / 'source_manifest.json')
    if (req.get('schema') != K.SCHEMA or req.get('output') != str(output)
        or req.get('configuration') != K.configuration() or req.get('authorizes_training') is not False
        or inventory(output / 'source') != manifest or K.digest(manifest) != req.get('source_sha256')
        or set(req['overlay']) != FILES):
        raise ValueError('Fixed standalone diagnostic snapshot changed')
    required = {'original_request.json', 'original_source_manifest.json', 'base_launch.json', 'base_campaign.json', 'prerequisite.json'}
    if set(req['metadata']) != required or any(sha(owned(output, n)) != h for n, h in req['metadata'].items()):
        raise ValueError('Frozen prerequisite/original metadata changed')
    old = checked(output / 'original_request.json')
    old_manifest = read(output / 'original_source_manifest.json')
    ready = checked(output / 'prerequisite.json')
    if (old.get('schema') != 'reciprocal_v2_a100_core_precision_investigation_v1'
        or old.get('source_sha256') != K.digest(old_manifest)
        or old.get('output') != req.get('original_diagnostic')
        or set(old_manifest) & set(req['overlay']) or manifest != dict(old_manifest, **req['overlay'])
        or req['python'] != old['python'] or ready.get('content_hash') != req['prerequisite_sha256']
        or ready.get('schema') != K.SCHEMA or ready.get('original_request_sha256') != old['content_hash']
        or ready.get('original_diagnostic_source_sha256') != old['source_sha256']
        or ready.get('original_diagnostic') != old['output']
        or any(ready.get(k) is not False for k in ('authorizes_training', 'changes_admission', 'adopts_alternative'))):
        raise ValueError('Exact additive source and independent prerequisite binding required')
    launch, campaign = checked(output / 'base_launch.json'), checked(output / 'base_campaign.json')
    if (launch['python'] != req['python'] or launch['output'] != old['original']
        or sha(output / 'base_launch.json') != old['base_metadata']['launch.json']
        or sha(output / 'base_campaign.json') != old['base_metadata']['campaign.json']
        or campaign['launch_sha256'] != launch['content_hash'] or campaign.get('authorizes_training') is not False):
        raise ValueError('Original v2 campaign/environment binding changed')
    if sum(owned(output / 'source', n).stat().st_size for n in manifest) > K.SOURCE_LIMIT:
        raise ValueError('Source cap exceeded')
    return req, launch, campaign, ready


def save(output, name, row):
    import torch
    root = owned(output, 'results')
    path = owned(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(row, buffer)
    data = buffer.getvalue()
    if len(data) > K.PACKET_LIMIT or sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + len(data) > K.RAW_LIMIT:
        raise ValueError('Bounded diagnostic raw budget exceeded')
    reserve(output, len(data))
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return dict(file=name, bytes=len(data), sha256=sha(path))


def result_metadata(output, name, row):
    target = owned(output, 'results/' + name)
    data = json.dumps(sealed(row), sort_keys=True, indent=2, allow_nan=False).encode()
    if len(data) > 16 * 2**20 or sum(p.stat().st_size for p in (output / 'results').rglob('*') if p.is_file()) + len(data) + 1 > K.RAW_LIMIT:
        raise ValueError('Bounded result metadata/raw budget exceeded')
    reserve(output, len(data) + 1)
    write(target, sealed(row))
