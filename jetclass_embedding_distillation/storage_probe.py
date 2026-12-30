#!/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B
#SBATCH --job-name=jc-storage
#SBATCH --partition=tier3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=jc-storage-%j.out
"""Small, standalone synthetic storage experiment. No training or job submission."""

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np


GIB = 1 << 30
RANKS = 2
BATCH = 256
DIM = 128
ROW_BYTES = DIM * 4


def entry_ranges():
    """Mirror Weaver 0.4.17's successive ipos += .01 and ROOT truncation."""
    pos = 0.0
    while pos < 1:
        start = int(pos * 100_000)
        pos += 0.01
        stop = min(100_000, max(start + 1, int(min(pos, 1.0) * 100_000)))
        yield start, stop


# Five adjacent windows include both of the non-1000-row cases.
WINDOWS = tuple(entry_ranges())[10:15]


def emit(**fields):
    print(json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)


def fs_type(root):
    # Stacked mounts can repeat a filesystem type (SPORC job 22273082).
    output = subprocess.check_output(
        ["findmnt", "-T", str(root), "-n", "-o", "FSTYPE"], text=True
    )
    types = sorted(set(output.split()))
    return ",".join(types) or "unknown"


def scratch_directory(mount, username, uid, automount):
    # On sporcsubmit the administrator's /scratch is a link to /.autofs/scratch.
    resolved = mount.resolve(strict=True)
    if resolved not in (mount, automount) or not resolved.is_dir():
        raise SystemExit("Unexpected scratch mount. Check the SPORC mount table.")
    personal = resolved / username
    if personal.is_symlink():
        raise SystemExit("Unexpected scratch user directory. No benchmark started.")
    if personal.exists():
        if not personal.is_dir() or personal.stat().st_uid != uid:
            raise SystemExit("Unexpected scratch user directory. No benchmark started.")
        return personal
    return resolved  # TemporaryDirectory creates a random, private 0700 subdirectory.


def sporc_roots():
    host = socket.gethostname().split(".")[0]
    node = (os.environ.get("SLURMD_NODENAME") or os.environ.get("SLURM_JOB_NODELIST", "")).split(".")[0]
    if not os.environ.get("SLURM_JOB_ID") or node != host or "submit" in host:
        raise SystemExit("Use sbatch on SPORC. Refusing bulk I/O outside a compute job.")
    if int(os.environ.get("SLURM_MEM_PER_NODE", 0)) < 24 * 1024:
        raise SystemExit("Request at least --mem=24G for this probe.")
    import pwd
    scratch = scratch_directory(Path("/scratch"), pwd.getpwuid(os.getuid()).pw_name,
                                os.getuid(), Path("/.autofs/scratch"))
    home = Path.home().resolve()
    scratch_type = fs_type(scratch)
    if (scratch.stat().st_dev == home.stat().st_dev
            or scratch.stat().st_dev == Path("/").stat().st_dev
            or scratch_type != "ceph"):
        raise SystemExit("Cannot establish separate scratch backing. Check mounts first.")
    tmp = Path("/tmp")
    tmp_type = fs_type(tmp)
    distinct = tmp.stat().st_dev not in {scratch.stat().st_dev, home.stat().st_dev}
    emit(host=host, job=os.environ["SLURM_JOB_ID"], scratch_type=scratch_type,
         tmp_device_distinct=distinct, tmp_is_link=tmp.is_symlink(),
         tmp_type=tmp_type, tmp_free_gib=round(shutil.disk_usage(tmp).free / GIB, 2),
         scratch_fs_free_gib=round(shutil.disk_usage(scratch).free / GIB, 2))
    if (tmp_type not in {"ext4", "ext3", "xfs", "btrfs", "zfs"} or tmp.is_symlink()
            or not distinct
            or shutil.disk_usage(tmp).free < 12 * GIB):
        emit(skip="job tmp is not clearly separate disk storage with 12 GiB free")
        tmp = None
    return scratch, tmp


def synthetic(rank, bank, start, stop, files):
    """Use incompressible FP32 data and independent exact row identity tags."""
    rng = np.random.default_rng([404, rank, bank, start])
    block = rng.random((files, stop - start, DIM), dtype=np.float32)
    block[:, :, 0] = bank
    block[:, :, 1] = np.arange(files)[:, None] * RANKS + rank
    block[:, :, 2] = np.arange(start, stop)
    return block


def gather_indices(rank, files, start, stop):
    # Stand-in for the loader's actual file order and row permutation. No shared RNG.
    file_order = np.random.default_rng([101, rank]).permutation(files)
    size = stop - start
    indices = np.random.default_rng([101, rank, start]).permutation(files * size)
    return file_order[indices // size] * size + indices % size


def file_path(root, rank, bank, index):
    return root / f"r{rank}-t{bank}-{index}.bin"


def write_sample(root, packed, files, banks):
    expected = {}
    for rank in range(RANKS):
        for bank in range(banks):
            for start, stop in WINDOWS:
                block = synthetic(rank, bank, start, stop, files)
                expected[rank, bank, start] = hashlib.sha256(block).digest()
                if packed:
                    with file_path(root, rank, bank, start).open("xb") as fh:
                        fh.write(block)
                else:
                    for i, part in enumerate(block):
                        mode = "xb" if start == WINDOWS[0][0] else "ab"
                        with file_path(root, rank, bank, i).open(mode) as fh:
                            fh.write(part)
                del block
    return expected


def flush_sample(root):
    # Only our own sample files. This is a hint, never a guarantee of cold storage.
    hinted = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
    for path in root.iterdir():
        with path.open("r+b") as fh:
            os.fsync(fh.fileno())
            if hinted:
                try:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    hinted = False
    return hinted


def read_part(path, offset, out):
    with path.open("rb", buffering=0) as fh:
        fh.seek(offset)
        view = memoryview(out).cast("B")
        while view:
            n = fh.readinto(view)
            if not n:
                raise EOFError(f"Short read of {path.name}")
            view = view[n:]


def fetch(root, packed, rank, files, banks, bounds, expected):
    start, stop = bounds
    began = perf_counter()
    data = np.empty((banks, files, stop - start, DIM), dtype=np.float32)
    for bank, block in enumerate(data):
        if packed:
            read_part(file_path(root, rank, bank, start), 0, block)
        else:
            offset = (start - WINDOWS[0][0]) * ROW_BYTES
            for i, part in enumerate(block):
                read_part(file_path(root, rank, bank, i), offset, part)
    loaded = perf_counter()
    for bank, block in enumerate(data):
        if hashlib.sha256(block).digest() != expected[rank, bank, start]:
            raise ValueError(f"Payload mismatch for rank {rank}, teacher {bank}, start {start}")
    return data.reshape(banks, -1, DIM), loaded - began, perf_counter() - began


def run_rank(rank, root, packed, files, banks, expected, resident):
    indices = [gather_indices(rank, files, *bounds) for bounds in WINDOWS]

    def load(i):
        return fetch(root, packed, rank, files, banks, WINDOWS[i], expected)

    start_clock = perf_counter()
    cache = [load(i) for i in range(len(WINDOWS))] if resident else None
    preload = perf_counter() - start_clock if resident else 0.0
    reads, verified, waits, gathers = [], [], [], []
    signature = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=1) as reader:
        future = None if resident else reader.submit(load, 0)
        for i, order in enumerate(indices):
            before = perf_counter()
            data, read_s, verified_s = cache[i] if resident else future.result()
            waits.append(perf_counter() - before)
            reads.append(read_s)
            verified.append(verified_s)
            future = None
            if not resident and i + 1 < len(indices):
                future = reader.submit(load, i + 1)
            before = perf_counter()
            for j in range(0, len(order), BATCH):
                batch = data[:, order[j:j + BATCH], :]
                # The entire source has already been checked. Sample the shuffled stream.
                signature.update(batch[:, 0, :3].tobytes())
            gathers.append(perf_counter() - before)
            del data
    return dict(preload=preload, read=reads, verified=verified, wait=waits,
                gather=gathers, signature=signature.hexdigest())


def measure(name, root, packed, files, banks, expected, signatures, resident=False):
    # Two concurrent rank readers. No ROOT, artificial sleeps, GPU work or DDP.
    with ThreadPoolExecutor(max_workers=RANKS) as pool:
        futures = [pool.submit(run_rank, r, root, packed, files, banks, expected, resident)
                   for r in range(RANKS)]
        results = [f.result() for f in futures]
    observed = [r["signature"] for r in results]
    if signatures and signatures != observed:
        raise ValueError("Shuffled sample mismatch across storage strategies")
    signatures[:] = observed
    sizes = np.array([(b - a) * files for a, b in WINDOWS])
    reads = np.max([r["read"] for r in results], axis=0)
    verified = np.max([r["verified"] for r in results], axis=0)
    # A read of window i+1 must fit within the time to consume i on both ranks.
    needed = verified[1:] * 1000 * BATCH / sizes[:-1]
    emit(strategy=name, preload_sample_s=round(max(r["preload"] for r in results), 4),
         slow_rank_read_ms=np.round(reads * 1000, 2).tolist(),
         slow_rank_read_and_verify_ms=np.round(verified * 1000, 2).tolist(),
         max_prefetch_needed_ms_per_step=None if resident else round(float(max(needed)), 4),
         unpaced_wait_after_first_s=round(max(sum(r["wait"][1:]) for r in results), 4),
         gather_ms_per_step=round(max(sum(r["gather"]) for r in results)
                                  * 1000 * BATCH / int(sum(sizes)), 4))


def probe(base, tmp, files, banks, packed_only=False):
    size = files * RANKS * banks * ROW_BYTES * sum(b - a for a, b in WINDOWS)
    if shutil.disk_usage(base).free < 2 * size + GIB:
        raise RuntimeError("Insufficient free space for synthetic probe and margin")
    emit(files_per_rank=files, sample_bytes=size, banks=banks, windows=WINDOWS,
         ranks=RANKS, logical_reads_per_fetch=dict(per_file=RANKS * files * banks,
                                                    packed=RANKS * banks))
    signatures = []
    for packed in ((True,) if packed_only else (False, True)):
        with tempfile.TemporaryDirectory(prefix="jc-io-", dir=base) as directory:
            root = Path(directory)
            emit(temporary_sample=directory, layout="packed" if packed else "per_file")
            expected = write_sample(root, packed, files, banks)
            emit(cache_drop_hint=flush_sample(root))
            label = "packed" if packed else "per_file"
            for attempt in ("first", "repeat"):
                measure(label + "_" + attempt, root, packed, files, banks, expected, signatures)
            if packed:
                measure("sample_ram", root, True, files, banks, expected, signatures, resident=True)
                if tmp is not None:
                    with tempfile.TemporaryDirectory(prefix="jc-io-", dir=tmp) as local_dir:
                        local = Path(local_dir)
                        began = perf_counter()
                        for path in root.iterdir():
                            shutil.copyfile(path, local / path.name)
                        hint = flush_sample(local)
                        emit(stage_sample_s=round(perf_counter() - began, 4), cache_drop_hint=hint)
                        for attempt in ("first", "repeat"):
                            measure("tmp_packed_" + attempt, local, True, files, banks,
                                    expected, signatures)
    if os.name == "posix":
        import resource
        emit(process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    emit(complete=True, payload_sha256_verified=True, shuffled_samples_agree=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required="SLURM_JOB_ID" not in os.environ)
    mode.add_argument("--local", action="store_true", help="small local smoke test")
    mode.add_argument("--sporc", action="store_true", help="inside a SPORC compute allocation")
    mode.add_argument("--print-job", action="store_true", help="print a pasteable sbatch command only")
    parser.add_argument("--banks", type=int, choices=(1, 2), default=2)
    parser.add_argument("--packed-only", action="store_true", help="skip the per-file layout")
    args = parser.parse_args()
    if args.print_job:
        if args.banks != 2:
            parser.error("The pasteable job runs the default dual-bank test.")
        export = " --export=ALL,JC_STORAGE_PACKED_ONLY=1" if args.packed_only else ""
        print(f"sbatch{export} <<'END_JC_STORAGE_PROBE'")
        print(Path(__file__).read_text(encoding="utf-8").rstrip())
        print("END_JC_STORAGE_PROBE")
    elif args.local:
        if "SLURM_JOB_ID" in os.environ or "sporc" in socket.gethostname().lower():
            raise SystemExit("Use --sporc in a compute allocation.")
        probe(Path(tempfile.gettempdir()), None, 16, args.banks, args.packed_only)
    else:
        scratch, tmp = sporc_roots()
        packed_only = args.packed_only or os.environ.get("JC_STORAGE_PACKED_ONLY") == "1"
        probe(scratch, tmp, 500, args.banks, packed_only)


if __name__ == "__main__":
    main()
