"""Reciprocal refinement CPU preparation on generated train/validation TTrees only."""
from copy import deepcopy
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import torch
import uproot

from part_ev_fullscale import data
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_reciprocal_refinement import protocol as P, quality as Q, restart, verification
from part_ev_reciprocal_refinement.config import CLASSES


def _synthetic_tree(root):
    """Exercise all header/hash checks with one generated 100k tree per class."""
    for split in ('train', 'val'):
        (root / 'Pythia' / data.SPLITS[split][0]).mkdir(parents=True)
    n = data.EVENTS_PER_FILE
    ones = ak.from_regular(ak.Array(np.ones((n, 3), dtype=np.float32)), axis=1)
    columns = {'part_' + key: ones for key in (
        'px', 'py', 'pz', 'deta', 'dphi', 'charge', 'isChargedHadron',
        'd0val', 'dzval', 'd0err', 'dzerr')}
    for key in ('isNeutralHadron', 'isPhoton', 'isElectron', 'isMuon'):
        columns['part_' + key] = ones * 0
    columns.update(part_energy=ones * 4, jet_pt=np.full(n, 8., np.float32),
                   jet_energy=np.full(n, 16., np.float32))
    for name, label in zip(data.CLASSES, ('Hbb','Hcc','Hgg','Hqql','H4q','Tbqq','Tbl','Wqq','Zqq','QCD')):
        columns.update({'label_' + k: np.full(n, int(k == label), np.int32) for k in CLASSES})
        schema = {k: str(ak.type(v).content) if isinstance(v, ak.Array) else v.dtype
                  for k, v in columns.items()}
        source = root / 'Pythia' / data.SPLITS['train'][0] / f'{name}_000.root'
        with uproot.recreate(source) as out:
            out.mktree('tree', schema).extend(columns)
        for split in ('train', 'val'):
            directory, indices = data.SPLITS[split]
            for index in indices:
                path = root / 'Pythia' / directory / f'{name}_{index:03d}.root'
                if path != source:
                    path.hardlink_to(source)


@pytest.fixture(autouse=True)
def isolate_cpu_reader(monkeypatch):
    import weaver.utils.dataset as native
    monkeypatch.setattr(native, '_read_files', native._read_files)
    monkeypatch.setattr(data, '_READ_EVENT_COUNTS', {})
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        yield
    finally:
        torch.set_num_threads(before)


def test_bounded_native_prefetch_full_prepare_and_reload(tmp_path, monkeypatch):
    root = tmp_path / 'generated'
    _synthetic_tree(root)
    output = tmp_path / 'prepared'
    output.mkdir()
    # Only substitute the remote launch and environment. All 1,050 headers,
    # hashes, physical inputs, native reader, math and readback run locally.
    env = {'torch_cuda': 'synthetic_cpu_only'}
    launch = dict(content_hash='a' * 64, source_sha256='b' * 64, environment=env,
                  data=str(root), output=str(output), auto_production=True)
    monkeypatch.setattr(P, 'load_launch', lambda *a, **kw: launch)
    monkeypatch.setattr(P, 'runtime_environment', lambda: env)
    reads, slices = [], []
    read, geometry = data._strict_read_files, verification.geometry

    def observe_read(paths, branches, load_range, **kw):
        assert len(paths) == 10  # Fail before an accidental million-jet fetch.
        table = read(paths, branches, load_range, **kw)
        reads.append((sorted(Path(p).name for p in paths), load_range, len(table)))
        return table

    def observe_geometry(vectors):
        if vectors.shape[-1] == 128:
            assert len(vectors) <= 32
            slices.append(len(vectors))
        return geometry(vectors)

    monkeypatch.setattr(data, '_strict_read_files', observe_read)
    monkeypatch.setattr(verification, 'geometry', observe_geometry)
    spec = P.prepare(output)
    assert spec['authorizes_training'] is False
    assert len(spec['data_contents']) == len(P.data_records(spec['inventory'])) == 1050
    assert P.load(output) == spec
    assert len(reads) == 4 and sum(slices) == 8192
    report = P.checked(output / 'input_quality.json')
    assert report['valid_particles'] == 3 * 8192
    for i, (split, index) in enumerate((('train', 0), ('val', 120))):
        names = sorted(f'{label}_{index:03d}.root' for label in data.CLASSES)
        assert reads[2*i:2*i+2] == [(names, (0., .01), 10000), (names, (.01, .02), 10000)]
        row = report['splits'][split]
        assert sorted(row['files']) == names
        assert row['multiplicities'][3] == row['events'] == 4096
        assert row['padded_pairs'] == 4096 * 8256
    for key, bad in [('files', []), ('events', 4095), ('padded_pairs', 4096 * 6), ('batch_sha256', [])]:
        forged = deepcopy(report)
        forged['splits']['val'][key] = bad
        with pytest.raises(ValueError):
            Q.validate(forged, spec['inventory'])
    # Re-sealing a truncated audit and its outer references must still fail.
    report['splits']['train']['padded_pairs'] -= 1
    report.pop('content_hash')
    P.write(output / 'input_quality.json', P.hashed(report))
    spec['input_quality_sha256'] = P.sha(output / 'input_quality.json')
    spec.pop('content_hash')
    P.write(output / 'campaign.json', P.hashed(spec))
    with pytest.raises(ValueError, match='padded input audit'):
        P.load(output)


def test_geometry_failure_in_last_wrapped_slot_restores_rng_and_closes(monkeypatch):
    from part_ev_reciprocal_refinement.fixtures import batch
    raw = batch(512, 128, counts=[3] * 512)
    files = [dict(name=f'{label}_000.root', num_entries=100000) for label in data.CLASSES]
    inventory = {'splits': {'train': {'files': files}, 'val': {}}}
    closed = []
    monkeypatch.setattr(Q, 'build_loader', lambda *a, **kw: ([raw], None))
    monkeypatch.setattr(Q, 'shutdown_loader', lambda loader: closed.append(True))
    owner = torch.nn.Identity()
    rng = capture_rank_state(owner)
    native = verification.geometry

    def poison(vectors):
        torch.rand(3)
        features = native(vectors)
        features[-1, -1, -1] = float('nan')
        return features

    monkeypatch.setattr(verification, 'geometry', poison)
    with pytest.raises(ValueError, match='padded geometry'):
        Q.audit(inventory)
    restart.compare(capture_rank_state(owner), rng, exact=True)
    assert closed == [True]
    with pytest.raises(ValueError, match='only train and val'):
        Q.sample_files({'splits': dict(inventory['splits'], test={})}, 'train')
    with pytest.raises(ValueError, match='audit files'):
        Q.sample_files({'splits': {'train': {'files': files[1:]}, 'val': {}}}, 'train')


def test_failed_prepare_summary_and_dispatch_block_production(tmp_path, monkeypatch):
    from scripts import run_part_ev_reciprocal_refinement as worker
    from part_ev_reciprocal_refinement import submission
    monkeypatch.setattr(P, 'load_launch', lambda *a, **kw: {'auto_production': True})
    monkeypatch.setattr(submission, 'authenticate_dispatch', lambda *a: None)
    monkeypatch.setattr(submission, 'command', lambda *a, **kw: pytest.fail('Scheduler call'))
    args = worker.parse(['--phase', 'summary', '--output', str(tmp_path)])
    assert worker.main(args) == 1
    summary = P.checked(tmp_path / 'summary.json')
    assert summary['passed'] is False and summary['authorizes_training'] is False
    assert summary['failures'] == ['Missing campaign.json, benchmark.json']
    # Even forcing dispatch after the failed dependency cannot create a train job.
    with pytest.raises(FileNotFoundError, match='campaign.json'):
        submission.dispatch(tmp_path)
    assert not (tmp_path / 'production_submissions.json').exists()
