"""Bounded CPU preparation audit using the native padded Weaver inputs."""
import math
import re
import sys

import torch
from part_ev_fullscale.data import CLASSES, EVENTS_PER_FILE, SPLITS, build_loader, shutdown_loader
from part_ev_fullscale.checkpoint import capture_rank_state, restore_rank_state
from part_ev_fullscale.protocol import digest
from part_ev_screen.data import batch_fingerprint
from . import runtime as R

READER = 'reciprocal_refinement_native_padded_first_file_per_class_v1'
BATCH, BATCHES, LENGTH = 512, 8, 128
GEOMETRY_JETS = 32
PADDED_PAIRS = LENGTH * (LENGTH + 1) // 2


def progress(phase, **fields):
    """Emit a flushed stage marker even if Slurm later kills the process."""
    if sys.platform.startswith('linux'):
        import resource
        fields['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    R.log('prepare', phase=phase, **fields)


def sample_files(inventory, split):
    # This is a disposable observer. The two native 1% windows would otherwise
    # include 2M training jets before the first batch was returned.
    if split not in ('train', 'val') or set(inventory['splits']) != {'train', 'val'}:
        raise ValueError('Reciprocal refinement preparation requires only train and val')
    files = inventory['splits'][split]['files']
    by_name = {r['name']: r for r in files}
    names = [f'{label}_{SPLITS[split][1][0]:03d}.root' for label in CLASSES]
    if len(by_name) != len(files) or any(
            name not in by_name or by_name[name]['num_entries'] != EVENTS_PER_FILE
            for name in names):
        raise ValueError('Missing, duplicate or incomplete reciprocal refinement audit files')
    return [by_name[name] for name in names]


def _audit_split(inventory, split, minima, maxima):
    from .verification import geometry
    files = sample_files(inventory, split)
    subset = {'splits': {split: {'files': files}}}
    progress('input_audit_start', split=split, files=len(files))
    loader, _ = build_loader(split, subset, BATCH, workers=0, seed=101)
    hashes = []
    counts = torch.zeros(LENGTH + 1, dtype=torch.int64)
    pairs = 0
    try:
        iterator = iter(loader)
        for _ in range(BATCHES):
            raw = next(iterator)
            xs, y = R.tensors(raw, torch.device('cpu'))
            R.input_health(xs, y)
            if len(y) != BATCH or xs[3].shape[-1] != LENGTH:
                raise ValueError('Incomplete native preparation batch')
            hashes.append(batch_fingerprint(raw))
            valid = xs[3][:, 0].bool()
            counts += torch.bincount(valid.sum(-1), minlength=LENGTH + 1)
            x = xs[1].transpose(1, 2)[valid]
            minima.copy_(torch.minimum(minima, x.amin(0)))
            maxima.copy_(torch.maximum(maxima, x.amax(0)))
            # Geometry is independent per jet. Keep wrapped slots and self
            # pairs because the native pair BN includes the padded triangle.
            for vectors in xs[2].split(GEOMETRY_JETS):
                features = geometry(vectors)
                if (features.shape != (len(vectors), 4, PADDED_PAIRS)
                        or features.dtype != torch.float32 or not bool(features.isfinite().all())):
                    raise ValueError('Invalid native padded geometry')
                pairs += len(vectors) * features.shape[-1]
                del features
    finally:
        shutdown_loader(loader)
    events = int(counts.sum())
    progress('input_audit_complete', split=split, events=events, padded_pairs=pairs)
    return dict(files=[r['name'] for r in files], events=events, batches=len(hashes),
                first_batch_sha256=hashes[0], batch_sha256=hashes,
                multiplicities=counts.tolist(), padded_pairs=pairs)


def audit(inventory):
    owner = torch.nn.Identity()
    rng = capture_rank_state(owner)
    minima = torch.full((17,), float('inf'))
    maxima = -minima
    try:
        # Release each iterator and both tables before opening the other split.
        rows = {s: _audit_split(inventory, s, minima, maxima) for s in ('train', 'val')}
        row = dict(passed=True, reader=READER, inventory_sha256=digest(inventory), splits=rows,
                   events=sum(r['events'] for r in rows.values()),
                   batches=sum(r['batches'] for r in rows.values()),
                   valid_particles=sum(i * n for r in rows.values() for i, n in enumerate(r['multiplicities'])),
                   feature_min=minima.tolist(), feature_max=maxima.tolist(),
                   only_authorized_inputs=True, raw_geometry_certified=True)
        validate(row, inventory)
        return row
    finally:
        restore_rank_state(owner, rng)


def validate(row, inventory):
    if (row.get('reader') != READER or row.get('inventory_sha256') != digest(inventory)
            or set(row.get('splits', {})) != {'train', 'val'}
            or any(row.get(k) is not True for k in ('passed', 'only_authorized_inputs', 'raw_geometry_certified'))
            or row.get('events') != 8192 or row.get('batches') != 16):
        raise ValueError('Invalid reciprocal refinement input audit authority or population')
    particles = 0
    for split, record in row['splits'].items():
        counts, hashes = record['multiplicities'], record['batch_sha256']
        if (not isinstance(counts, list) or not isinstance(hashes, list)
                or record['files'] != [r['name'] for r in sample_files(inventory, split)]
                or record['events'] != 4096 or record['batches'] != BATCHES
                or len(hashes) != BATCHES or hashes[0] != record['first_batch_sha256']
                or any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h) for h in hashes)
                or len(counts) != LENGTH + 1 or counts[0] or any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) != record['events'] or record['padded_pairs'] != record['events'] * PADDED_PAIRS):
            raise ValueError('Incomplete native padded input audit for ' + split)
        particles += sum(i * n for i, n in enumerate(counts))
    lo, hi = row['feature_min'], row['feature_max']
    if (row['valid_particles'] != particles or len(lo) != 17 or len(hi) != 17
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in lo + hi)
            or any(a > b for a, b in zip(lo, hi))):
        raise ValueError('Invalid audited particle count or feature bounds')
