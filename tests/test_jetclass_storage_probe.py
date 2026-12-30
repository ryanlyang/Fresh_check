"""Isolated storage tests with no cluster, dataset or model dependencies."""

import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jetclass_embedding_distillation import storage_probe as io


def test_weaver_ranges():
    ranges = list(io.entry_ranges())
    assert len(ranges) == 100
    assert ranges[0][0] == 0 and ranges[-1][1] == 100_000
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
    assert [(i, b-a) for i, (a, b) in enumerate(ranges) if b-a != 1000] == [
        (10, 999), (14, 1001)]
    assert sum(b-a for a, b in io.WINDOWS) == 5000


def test_actual_native_fetch_bounds(monkeypatch):
    weaver = pytest.importorskip("weaver.utils.dataset")
    assert version("weaver-core") == "0.4.17"
    calls = []

    def capture(config, files, bounds, options):
        assert files == ["synthetic"]
        start = int(bounds[0] * 100_000)
        calls.append((start, max(start + 1, int(bounds[1] * 100_000))))

    monkeypatch.setattr(weaver, "_load_next", capture)
    iterator = SimpleNamespace(ipos=0., _fetch_by_files=False, load_range=(0., 1.),
                               _fetch_step=.01, filelist=["synthetic"], _async_load=False,
                               _data_config=None, _sampler_options={})
    for _ in range(100):
        weaver._SimpleIter._try_get_next(iterator)
    assert calls == list(io.entry_ranges())
    assert iterator.ipos >= 1


@pytest.mark.parametrize("packed", [True, False])
def test_both_ranks_keyed_after_file_and_row_shuffle(tmp_path, packed):
    files = 3
    expected = io.write_sample(tmp_path, packed, files, 2)
    for rank in (0, 1):
        for start, stop in io.WINDOWS:
            data, _, _ = io.fetch(tmp_path, packed, rank, files, 2, (start, stop), expected)
            order = io.gather_indices(rank, files, start, stop)
            assert data.dtype == np.float32
            np.testing.assert_array_equal(np.sort(order), np.arange(files * (stop-start)))
            for bank in (0, 1):
                tags = data[bank, order, :3]
                np.testing.assert_array_equal(tags[:, 0], bank)
                np.testing.assert_array_equal(tags[:, 1], (order // (stop-start)) * 2 + rank)
                np.testing.assert_array_equal(tags[:, 2], start + order % (stop-start))
    key = io.WINDOWS[0][0] if packed else 0
    path = io.file_path(tmp_path, 0, 1, key)
    original = path.read_bytes()
    path.write_bytes(io.file_path(tmp_path, 0, 0, key).read_bytes())
    with pytest.raises(ValueError, match="Payload mismatch"):
        io.fetch(tmp_path, packed, 0, files, 2, io.WINDOWS[0], expected)
    path.write_bytes(io.file_path(tmp_path, 1, 1, key).read_bytes())
    with pytest.raises(ValueError, match="Payload mismatch"):
        io.fetch(tmp_path, packed, 0, files, 2, io.WINDOWS[0], expected)
    path.write_bytes(original)
    with path.open("r+b") as f:
        f.write(b"bad!")
    with pytest.raises(ValueError, match="Payload mismatch"):
        io.fetch(tmp_path, packed, 0, files, 2, io.WINDOWS[0], expected)
    with path.open("wb") as f:
        f.write(b"short")
    with pytest.raises(EOFError):
        io.fetch(tmp_path, packed, 0, files, 2, io.WINDOWS[0], expected)


@pytest.mark.parametrize("banks", [1, 2])
def test_own_temporary_files_only(tmp_path, capsys, banks):
    original = tmp_path / "unrelated"
    original.write_text("keep")
    io.probe(tmp_path, tmp_path, 1, banks)
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["strategy"] for r in results if "strategy" in r] == [
        "per_file_first", "per_file_repeat", "packed_first", "packed_repeat",
        "sample_ram", "tmp_packed_first", "tmp_packed_repeat"]
    assert results[-1]["complete"]
    assert list(tmp_path.iterdir()) == [original] and original.read_text() == "keep"


def test_missing_allocation_rejected(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(SystemExit, match="compute job"):
        io.sporc_roots()


@pytest.mark.parametrize("reported, expected", [
    ("xfs\nxfs\n", "xfs"), ("ceph\n", "ceph"), ("xfs\ntmpfs\n", "tmpfs,xfs"), ("", "unknown")
])
def test_stacked_mounts(monkeypatch, reported, expected):
    monkeypatch.setattr(io.subprocess, "check_output", lambda *a, **kw: reported)
    assert io.fs_type(Path("/tmp")) == expected


def test_staging_only(tmp_path, capsys):
    io.probe(tmp_path, tmp_path, 1, 2, packed_only=True)
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["strategy"] for r in output if "strategy" in r] == [
        "packed_first", "packed_repeat", "sample_ram", "tmp_packed_first", "tmp_packed_repeat"]
    assert output[-1]["complete"]


def test_sporc_automount_and_private_subdirectory(tmp_path, monkeypatch):
    mount = tmp_path / "scratch"
    actual = tmp_path / ".autofs" / "scratch"
    actual.mkdir(parents=True)
    original = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, **kw: actual if self == mount else original(self, **kw))
    assert io.scratch_directory(mount, "test", 0, actual) == actual
    own = actual / "test"
    own.mkdir()
    assert io.scratch_directory(mount, "test", own.stat().st_uid, actual) == own
    with pytest.raises(SystemExit, match="user directory"):
        io.scratch_directory(mount, "test", own.stat().st_uid + 1, actual)
    with pytest.raises(SystemExit, match="mount"):
        io.scratch_directory(mount, "test", 0, tmp_path / "other")


def test_failed_read_does_not_leave_payloads(tmp_path, monkeypatch):
    def failed(*args):
        raise OSError("I/O error")
    monkeypatch.setattr(io, "read_part", failed)
    with pytest.raises(OSError, match="I/O error"):
        io.probe(tmp_path, None, 1, 1)
    assert not list(tmp_path.iterdir())


def test_sbatch_script_is_linux_text():
    raw = Path(io.__file__).read_bytes()
    assert raw.startswith(b"#!/") and b"\r" not in raw
