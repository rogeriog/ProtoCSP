"""Automatic anonymous-formula-sorted layout for the LeMat parquet database.

Raw HuggingFace shards keep every formula class scattered across every row
group, so a filtered query decompresses the heavy structural columns for the
whole dataset (~40s per query at 5M rows). This module rewrites the shards
once, on first use, into a single parquet file sorted by
(chemical_formula_anonymous, energy / nsites). In that layout each class's
rows are physically contiguous, so parquet row-group statistics let the
reader skip straight to the matching row groups (~ms per query), while the
energy-sorted tail keeps the cheapest candidates first within each class.

The build is a two-phase external sort with hard memory bounds: sorted runs
per shard on local scratch, then class-range segments merged via contiguous
slices (no filters, no scattered IO), concatenated in order. No shard is ever
deleted until the output validates.
"""

import glob
import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import polars as pl

PARTITION_SUFFIX = "_by_anon"
PARTITION_DIRNAME = "sorted" + PARTITION_SUFFIX
PARTITION_MARKER = "_BUILD_COMPLETE.json"
DATA_NAME = "data.parquet"
FORMAT_VERSION = "sorted-v2"
SEGMENT_ROWS = 400_000
RUN_CHUNK_ROWS = 200_000
RUN_BUILD_WORKERS = 4
SORT_KEY = ("chemical_formula_anonymous", pl.col("energy") / pl.col("nsites"))


def partition_dir_for(source_dir):
    return os.path.join(os.path.normpath(source_dir) + PARTITION_SUFFIX, PARTITION_DIRNAME)


def data_file_for(partition_dir):
    return os.path.join(partition_dir, DATA_NAME)


def read_marker(partition_dir):
    path = os.path.join(partition_dir, PARTITION_MARKER)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def shard_fingerprint(shard_paths):
    return sorted((os.path.basename(p), os.path.getsize(p)) for p in shard_paths)


def partition_is_current(partition_dir, shard_paths):
    """True when the sorted file was built from exactly these shards (name, size).

    The marker is JSON, so the stored fingerprint comes back as a list of lists
    while shard_fingerprint() returns a list of tuples. Both are normalised to
    tuples before comparing: without that, ``[["a", 1]] == [("a", 1)]`` is False,
    and with PROTOCSP_KEEP_SOURCE=1 (shards kept on disk) every start-up treated
    the shards as changed and rebuilt the full database (~2 min per CLI call,
    then deleted the shards when the variable was unset).
    """
    meta = read_marker(partition_dir)
    if meta is None or not os.path.isfile(data_file_for(partition_dir)):
        return False
    stored = [tuple(x) for x in (meta.get("sources") or [])]
    return (meta.get("format") == FORMAT_VERSION
            and stored == shard_fingerprint(shard_paths))


def _start_monitor(tag, interval=10):
    stop = threading.Event()
    t0 = time.time()

    def loop():
        while not stop.is_set():
            rss_gb = io_r = io_w = 0.0
            try:
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("VmRSS"):
                            rss_gb = int(line.split()[1]) / 1e6
            except Exception:
                pass
            try:
                with open("/proc/self/io") as f:
                    for line in f:
                        if line.startswith("read_bytes"):
                            io_r = int(line.split()[1]) / 1e9
                        elif line.startswith("write_bytes"):
                            io_w = int(line.split()[1]) / 1e9
            except Exception:
                pass
            print(f"[partition] {tag} t={time.time() - t0:.0f}s "
                  f"peakRSS={rss_gb:.2f}GB io_read={io_r:.2f}GB io_write={io_w:.2f}GB",
                  flush=True)
            stop.wait(interval)

    threading.Thread(target=loop, daemon=True).start()
    return stop


def _write_sorted_runs(shard_path, run_prefix):
    # Chunked so a single shard can never exceed the memory bound, whatever
    # its size (also lets an already-sorted file pass through cheaply).
    runs, off = [], 0
    while True:
        df = (pl.scan_parquet(shard_path).slice(off, RUN_CHUNK_ROWS)
                .collect().sort(*SORT_KEY))
        if df.is_empty():
            break
        rp = f"{run_prefix}_{off:09d}.parquet"
        df.write_parquet(rp, compression="lz4")
        runs.append((rp, len(df)))
        off += len(df)
    return runs


def build_partition(source_dir, verbose=True):
    """Build the sorted data file from shards in source_dir. Returns the
    partition dir. Original shards are deleted only after the output
    validates; set PROTOCSP_KEEP_SOURCE=1 to keep them."""
    shard_paths = sorted(glob.glob(os.path.join(source_dir, "*.parquet")))
    if not shard_paths:
        raise FileNotFoundError(f"no .parquet shards found in {source_dir}")
    keep_source = os.environ.get("PROTOCSP_KEEP_SOURCE") == "1"

    partition_dir = partition_dir_for(source_dir)
    staging_dir = partition_dir + ".tmp"
    if os.path.isdir(staging_dir):
        shutil.rmtree(staging_dir)
    os.makedirs(staging_dir)
    if os.path.isdir(partition_dir):
        shutil.rmtree(partition_dir)
    t0 = time.time()

    def log(msg):
        if verbose:
            print(f"[partition] {msg}", flush=True)

    monitor = _start_monitor("build")
    tmp_root = os.environ.get("PARTITION_TMPDIR", tempfile.gettempdir())
    run_dir = tempfile.mkdtemp(prefix="protocsp_runs_", dir=tmp_root)
    seg_dir = tempfile.mkdtemp(prefix="protocsp_segs_", dir=tmp_root)
    try:
        log(f"phase1: sorting {len(shard_paths)} shards -> local scratch {run_dir} "
            f"({RUN_BUILD_WORKERS}x parallel)")
        run_paths, total_rows = [], 0
        with ThreadPoolExecutor(max_workers=RUN_BUILD_WORKERS) as ex:
            futures = [ex.submit(_write_sorted_runs, sp,
                                 os.path.join(run_dir, f"run_{i:04d}"))
                       for i, sp in enumerate(shard_paths)]
            for fut in futures:
                for rp, n in fut.result():
                    run_paths.append(rp)
                    total_rows += n
        log(f"phase1 done: {total_rows} rows in sorted runs ({time.time() - t0:.0f}s)")

        log("phase2: reading anon columns of runs to plan segments")
        run_anons, class_rows = [], {}
        for rp in run_paths:
            anon = pl.scan_parquet(rp).select("chemical_formula_anonymous") \
                    .collect().to_series().to_list()
            run_anons.append(anon)
            for a in anon:
                class_rows[a] = class_rows.get(a, 0) + 1
        classes = sorted(class_rows)
        segments, lo, acc = [], 0, 0
        for i, c in enumerate(classes):
            n = class_rows[c]
            if acc > 0 and acc + n > SEGMENT_ROWS:
                segments.append((classes[lo], c))
                lo, acc = i, 0
            acc += n
        segments.append((classes[lo], None))
        log(f"phase2 done: {len(classes)} classes -> {len(segments)} segments "
            f"(<=~{SEGMENT_ROWS} rows each)")

        log(f"phase3: merging segments via contiguous slices -> {seg_dir}")
        import numpy as np
        run_anons_np = [np.asarray(a) for a in run_anons]
        seg_paths = []
        for si, (c_lo, c_hi) in enumerate(segments):
            parts = []
            for rp, anon_np in zip(run_paths, run_anons_np):
                start = int(anon_np.searchsorted(c_lo))
                end = len(anon_np) if c_hi is None else int(anon_np.searchsorted(c_hi))
                if end > start:
                    parts.append(pl.scan_parquet(rp).slice(start, end - start)
                                   .collect())
            seg = pl.concat(parts).sort(*SORT_KEY)
            seg_path = os.path.join(seg_dir, f"seg_{si:05d}.parquet")
            seg.write_parquet(seg_path, compression="lz4")
            seg_paths.append(seg_path)
            log(f"  segment {si + 1}/{len(segments)} "
                f"[{c_lo}..{c_hi or 'end'}): {len(seg)} rows "
                f"({time.time() - t0:.0f}s)")

        log("phase4: streaming segments into final data.parquet")
        out_path = os.path.join(staging_dir, DATA_NAME)
        out_lf = pl.concat([pl.scan_parquet(p) for p in seg_paths])
        if "__rowid" not in out_lf.collect_schema().names():
            out_lf = out_lf.with_row_index("__rowid")
        out_lf.sink_parquet(out_path, compression="lz4", row_group_size=32768)
    finally:
        monitor.set()

    log("phase5: validating output row order")
    df_check = pl.scan_parquet(out_path).select(
        ["chemical_formula_anonymous", "energy", "nsites"]).collect()
    assert len(df_check) == total_rows, \
        f"row count mismatch: {len(df_check)} != {total_rows}"
    keys = list(zip(df_check["chemical_formula_anonymous"].to_list(),
                    (df_check["energy"] / df_check["nsites"]).to_list()))
    assert keys == sorted(keys), "output is not in sorted order"
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.rmtree(seg_dir, ignore_errors=True)

    meta = {"sources": shard_fingerprint(shard_paths),
            "total_rows": total_rows,
            "built": time.time(),
            "layout": "sorted-by-(anon,energy_per_atom)",
            "format": FORMAT_VERSION}
    with open(os.path.join(staging_dir, PARTITION_MARKER), "w") as f:
        json.dump(meta, f)
    os.rename(staging_dir, partition_dir)
    log(f"done in {time.time() - t0:.0f}s: {total_rows} rows -> {data_file_for(partition_dir)}")

    if keep_source:
        log("PROTOCSP_KEEP_SOURCE=1: keeping original shards")
    else:
        for p in shard_paths:
            os.remove(p)
        log("original shards deleted (data preserved in sorted file)")
    return partition_dir


def ensure_partitioned(source_dir, verbose=True):
    """Return a valid partition dir for source_dir, building/rebuilding if
    missing, incomplete, or stale. The caller decides whether to use it."""
    partition_dir = partition_dir_for(source_dir)
    shard_paths = sorted(glob.glob(os.path.join(source_dir, "*.parquet")))
    if partition_is_current(partition_dir, shard_paths):
        return partition_dir
    if not shard_paths:
        meta = read_marker(partition_dir)
        data_path = data_file_for(partition_dir)
        if meta and meta.get("format") == FORMAT_VERSION and os.path.isfile(data_path):
            return partition_dir
        if meta and os.path.isfile(data_path):
            os.rename(data_path, os.path.join(source_dir, DATA_NAME))
            shutil.rmtree(partition_dir)
        else:
            raise FileNotFoundError(f"no .parquet shards found in {source_dir}")
    if verbose and not os.path.isdir(partition_dir):
        print(f"[partition] building class-sorted database for {source_dir} "
              f"(one-time automatic step)...", flush=True)
    elif verbose:
        print("[partition] source shards changed: rebuilding sorted database...",
              flush=True)
    return build_partition(source_dir, verbose=verbose)
