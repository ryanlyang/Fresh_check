"""CPU preparation only. Keep Weaver's two prefetched windows within the job."""
import math
import re
import sys

import torch
from part_ev_fullscale.data import CLASSES, EVENTS_PER_FILE, SPLITS, build_loader, shutdown_loader
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_fullscale.protocol import digest
from part_ev_screen.data import batch_fingerprint

SAMPLE = 'axial_native_first_file_per_class_v1'
BATCH = 512
BATCHES = 8
GEOMETRY_JETS = 32


def progress(phase, **fields):
    """Flush before expensive steps so a hard kill leaves a useful last stage."""
    from .runtime import log
    if sys.platform.startswith('linux'):
        import resource
        fields['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    log('prepare', phase=phase, **fields)


def sample_files(inventory, split):
    # Native workers=0 fetches 1% of every file and holds the next window
    # before yielding the first batch. Restrict only this disposable observer.
    if split not in ('train', 'val') or set(inventory['splits']) != {'train', 'val'}:
        raise ValueError('Axial preparation requires only train and val')
    files = inventory['splits'][split]['files']
    by_name = {r['name']: r for r in files}
    index = SPLITS[split][1][0]
    names = [f'{label}_{index:03d}.root' for label in CLASSES]
    if len(by_name) != len(files) or any(
            name not in by_name or by_name[name].get('num_entries') != EVENTS_PER_FILE
            for name in names):
        raise ValueError('Missing, duplicate or incomplete axial audit files')
    return [by_name[name] for name in names]


def _audit_split(inventory, split, minima, maxima):
    from .runtime import input_health, tensors
    from .pairs import PairEncoder
    files = sample_files(inventory, split)
    # Construct a separate diagnostic view. Never narrow the campaign inventory.
    subset = {'splits': {split: {'files': files}}}
    progress('input_audit_start', split=split, files=len(files))
    loader, _ = build_loader(split, subset, BATCH, workers=0, seed=101)
    counts = torch.zeros(129, dtype=torch.int64)
    fingerprints = []
    pairs = 0
    try:
        iterator = iter(loader)
        for _ in range(BATCHES):
            raw = next(iterator)
            values, labels = tensors(raw, torch.device('cpu'))
            input_health(values, labels)
            if len(labels) != BATCH or values[3].shape[-1] != 128:
                raise ValueError('Incomplete native preparation batch')
            fingerprints.append(batch_fingerprint(raw))
            mask = values[3][:, 0].bool()
            features = values[1].transpose(1, 2)[mask]
            minima.copy_(torch.minimum(minima, features.amin(0)))
            maxima.copy_(torch.maximum(maxima, features.amax(0)))
            counts += torch.bincount(mask.sum(-1), minlength=129)
            # The FP32 geometry has no cross-jet operations or learned BN.
            for start in range(0, BATCH, GEOMETRY_JETS):
                jets = slice(start, start + GEOMETRY_JETS)
                pairs += PairEncoder.geometry(values[2][jets], mask[jets])[0].shape[0]
    finally:
        shutdown_loader(loader)
    progress('input_audit_complete', split=split, events=int(counts.sum()), pairs=pairs)
    return dict(files=[r['name'] for r in files], events=int(counts.sum()),
                batches=len(fingerprints), first_batch_sha256=fingerprints[0],
                batch_sha256=fingerprints, multiplicities=counts.tolist(), valid_pairs=pairs)


def audit(inventory):
    owner = torch.nn.Identity()
    rng = capture_rank_state(owner)
    minima = torch.full((17,), float('inf'))
    maxima = -minima
    try:
        # Each call releases its iterator and both large native tables before
        # opening the next split. No batch or iterator is saved in the report.
        records = {s: _audit_split(inventory, s, minima, maxima) for s in ('train', 'val')}
        nodes = sum(i * n for r in records.values() for i, n in enumerate(r['multiplicities']))
        row = dict(passed=True, reader=SAMPLE, inventory_sha256=digest(inventory),
                   splits=records, events=sum(r['events'] for r in records.values()),
                   batches=sum(r['batches'] for r in records.values()), valid_particles=nodes,
                   feature_min=minima.tolist(), feature_max=maxima.tolist(),
                   only_authorized_inputs=True, raw_geometry_certified=True)
        validate(row, inventory)
        return row
    finally:
        restore_rank_state(owner, rng)


def validate(row, inventory):
    """Reconstruct sample membership, population and valid lower-triangle counts."""
    if (row.get('reader') != SAMPLE or row.get('inventory_sha256') != digest(inventory)
            or set(row.get('splits', {})) != {'train', 'val'}
            or any(row.get(key) is not True for key in
                   ('passed', 'only_authorized_inputs', 'raw_geometry_certified'))
            or row.get('events') != 8192 or row.get('batches') != 16):
        raise ValueError('Invalid native input audit authority or population')
    nodes = 0
    for split, record in row['splits'].items():
        counts = record['multiplicities']
        hashes = record['batch_sha256']
        if (record['files'] != [r['name'] for r in sample_files(inventory, split)]
                or record['events'] != 4096 or record['batches'] != BATCHES
                or len(hashes) != BATCHES or hashes[0] != record['first_batch_sha256']
                or any(not re.fullmatch('[0-9a-f]{64}', h) for h in hashes)
                or len(counts) != 129 or counts[0] or any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) != record['events']
                or record['valid_pairs'] != sum(n * (i * (i + 1) // 2) for i, n in enumerate(counts))):
            raise ValueError('Incomplete native input or geometry audit for ' + split)
        nodes += sum(i * n for i, n in enumerate(counts))
    lo, hi = row['feature_min'], row['feature_max']
    if (row['valid_particles'] != nodes or len(lo) != 17 or len(hi) != 17
            or any(not math.isfinite(a) or not math.isfinite(b) or a > b for a, b in zip(lo, hi))):
        raise ValueError('Invalid audited particle count or feature bounds')
