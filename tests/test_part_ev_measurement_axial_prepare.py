"""Exercise the CPU preparation audit with native Weaver and generated ROOT files."""
from copy import deepcopy
from pathlib import Path
import shutil

import awkward as ak
import numpy as np
import pytest
import torch
import uproot

from part_ev_fullscale import data
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_measurement_axial import protocol as P, quality as Q, restart
from part_ev_measurement_axial.pairs import PairEncoder


def generated_inventory(root, *, full=False):
    """Use official file counts and 100k entries per selected file, all synthetic."""
    n = data.EVENTS_PER_FILE
    keys = ('px', 'py', 'pz', 'energy', 'deta', 'dphi', 'charge', 'isChargedHadron',
            'isNeutralHadron', 'isPhoton', 'isElectron', 'isMuon', 'd0val', 'dzval', 'd0err', 'dzerr')
    ones = ak.from_regular(ak.Array(np.ones((n, 3), dtype=np.float32)), axis=1)
    columns = {'part_' + k: ones for k in keys}
    columns['part_energy'] = ones * 4
    columns['part_dphi'] = ones * .1
    for name in ('isNeutralHadron', 'isPhoton', 'isElectron', 'isMuon'):
        columns['part_' + name] = ones * 0
    columns.update(jet_pt=np.full(n, 8., np.float32), jet_energy=np.full(n, 16., np.float32))
    labels = ('QCD', 'Hbb', 'Hcc', 'Hgg', 'H4q', 'Hqql', 'Zqq', 'Wqq', 'Tbqq', 'Tbl')
    inv = {'data_root': str(root), 'splits': {}}
    for split in ('train', 'val'):
        folder, indices = data.SPLITS[split]
        directory = root / 'Pythia' / folder
        directory.mkdir(parents=True)
        rows = []
        for i, label in enumerate(data.CLASSES):
            first = directory / f'{label}_{indices[0]:03d}.root'
            if split == 'train':
                columns.update({'label_' + name: np.full(n, int(i == j), np.int32)
                                for j, name in enumerate(labels)})
                schema = {k: str(ak.type(v).content) if isinstance(v, ak.Array) else v.dtype
                          for k, v in columns.items()}
                with uproot.recreate(first) as out:
                    out.mktree('tree', schema).extend(columns)
            else:
                shutil.copyfile(root / 'Pythia' / data.SPLITS['train'][0] / f'{label}_000.root', first)
            for index in indices:
                path = directory / f'{label}_{index:03d}.root'
                # Ordinary audit tests leave non-sample files absent so accidental
                # reads fail. The end-to-end fixture can provide the entire tree.
                if full and path != first:
                    path.hardlink_to(first)
                st = (path if full else first).stat()
                rows.append(dict(name=path.name, path=str(path), num_entries=n,
                                 size_bytes=st.st_size, mtime_ns=st.st_mtime_ns))
        inv['splits'][split] = dict(directory=str(directory), files=list(reversed(rows)),
                                    file_count=len(rows), event_count=len(rows) * n,
                                    expected_event_count=len(rows) * n)
    return inv


@pytest.fixture(scope='module')
def inventory(tmp_path_factory):
    return generated_inventory(tmp_path_factory.mktemp('axial_synthetic_root'))


@pytest.fixture(autouse=True)
def isolate_native_reader(monkeypatch):
    # The workers=0 loader installs a process-global reader and path registry.
    import weaver.utils.dataset as native
    monkeypatch.setattr(native, '_read_files', native._read_files)
    monkeypatch.setattr(data, '_READ_EVENT_COUNTS', {})
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        yield
    finally:
        torch.set_num_threads(before)


def test_native_quality_bounds_prefetch_and_verifies_every_jet(inventory, monkeypatch):
    original = deepcopy(inventory)
    assert len(P.data_records(inventory)) == 1050
    reads, geometry = [], []
    native_read, native_geometry = data._strict_read_files, PairEncoder.geometry

    def observe_read(paths, branches, load_range, **kwargs):
        assert len(paths) == 10
        table = native_read(paths, branches, load_range, **kwargs)
        reads.append((sorted(Path(p).name for p in paths), load_range, len(table)))
        return table

    def observe_geometry(vectors, mask):
        assert len(mask) <= 32
        geometry.append(len(mask))
        return native_geometry(vectors, mask)

    monkeypatch.setattr(data, '_strict_read_files', observe_read)
    monkeypatch.setattr(PairEncoder, 'geometry', staticmethod(observe_geometry))
    owner = torch.nn.Identity()
    rng = capture_rank_state(owner)
    report = Q.audit(inventory)
    restart.compare(capture_rank_state(owner), rng, exact=True)
    assert inventory == original
    assert report['events'] == sum(geometry) == 8192
    assert report['valid_particles'] == 8192 * 3
    assert len(reads) == 4
    for i, (split, index) in enumerate((('train', 0), ('val', 120))):
        names = sorted(f'{label}_{index:03d}.root' for label in data.CLASSES)
        assert reads[2*i:2*i+2] == [(names, (0., .01), 10000), (names, (.01, .02), 10000)]
        row = report['splits'][split]
        assert sorted(row['files']) == names
        assert row['multiplicities'][3] == row['events'] == 4096
        assert row['valid_pairs'] == 6 * 4096
    Q.validate(P.hashed(report), inventory)
    for key, bad in [('files', []), ('events', 4095), ('valid_pairs', 1), ('batch_sha256', [])]:
        forged = deepcopy(report)
        forged['splits']['val'][key] = bad
        with pytest.raises(ValueError):
            Q.validate(P.hashed(forged), inventory)


def test_no_substitutions_or_test_split_in_prepare_audit(inventory):
    for split in ('train', 'val'):
        changed = deepcopy(inventory)
        changed['splits'][split]['files'].pop()
        with pytest.raises(ValueError, match='audit files'):
            Q.sample_files(changed, split)
    with pytest.raises(ValueError, match='only train and val'):
        Q.sample_files({'splits': dict(inventory['splits'], test={})}, 'train')


def test_dense_audit_keeps_every_valid_pair(inventory, monkeypatch):
    from part_ev_measurement_axial.fixtures import batch
    raw = batch(512, 128, counts=[128] * 512)
    monkeypatch.setattr(Q, 'build_loader', lambda *a, **kw: ([raw] * 8, None))
    report = Q.audit(inventory)
    for record in report['splits'].values():
        assert record['multiplicities'][128] == 4096
        assert record['valid_pairs'] == 4096 * 8256


def test_geometry_failure_aborts_and_restores_rng(inventory, monkeypatch):
    from part_ev_measurement_axial.fixtures import batch
    raw = batch(512, 128, counts=[3] * 512)
    closed = []
    monkeypatch.setattr(Q, 'build_loader', lambda *a, **kw: ([raw], None))
    monkeypatch.setattr(Q, 'shutdown_loader', lambda loader: closed.append(True))
    owner = torch.nn.Identity()
    rng = capture_rank_state(owner)
    def fail(*args):
        torch.rand(3)
        raise FloatingPointError('synthetic geometry failure')
    monkeypatch.setattr(PairEncoder, 'geometry', staticmethod(fail))
    with pytest.raises(FloatingPointError, match='synthetic geometry failure'):
        Q.audit(inventory)
    restart.compare(capture_rank_state(owner), rng, exact=True)
    assert closed == [True]


def test_complete_synthetic_cpu_preparation_and_reload(tmp_path, monkeypatch):
    """Exercise headers, hashes, audit, both inventories, math and readback.

    The remote launcher, environment identity and storage check are substituted.
    A hard-linked 1050-file tree supplies all official entry counts locally.
    """
    root = tmp_path / 'generated'
    generated_inventory(root, full=True)
    output = tmp_path / 'prepared'
    output.mkdir()
    environment = {'torch_cuda': 'synthetic_cpu_only'}
    launch = dict(content_hash='a' * 64, source_sha256='b' * 64, environment=environment,
                  data=str(root), output=str(output), auto_production=True)
    monkeypatch.setattr(P, 'load_launch', lambda *a, **kw: launch)
    monkeypatch.setattr(P, 'runtime_environment', lambda: environment)
    # This local test has no real Slurm storage reservation.
    monkeypatch.setattr(P, 'check_storage', lambda *a, **kw: {})
    def bounded_loader(split, selected, *args, **kwargs):
        assert len(selected['splits'][split]['files']) == 10
        return data.build_loader(split, selected, *args, **kwargs)
    monkeypatch.setattr(Q, 'build_loader', bounded_loader)
    spec = P.prepare(output)
    assert len(spec['data_contents']) == 1050
    assert spec['inventory']['splits']['train']['event_count'] == 100000000
    assert spec['inventory']['splits']['val']['event_count'] == 5000000
    assert spec['authorizes_training'] is False
    assert P.load(output) == spec
