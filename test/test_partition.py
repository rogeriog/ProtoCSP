"""Tests for automatic class-sorted partitioning of parquet databases."""

import json
import os

import polars as pl
import pytest
from pymatgen.core import Lattice, Structure

from protocsp.core import ProtoCSP, _pymatgen_to_lemat_anon
from protocsp.partition import (
    PARTITION_MARKER,
    build_partition,
    data_file_for,
    ensure_partitioned,
    partition_dir_for,
    partition_is_current,
    read_marker,
)


def fe_bcc(a=2.87):
    return Structure(Lattice.cubic(a), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def nacl():
    lattice = Lattice.cubic(5.64)
    return Structure(lattice, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def make_row(struct, anon, reduced, entry_id, energy):
    return {
        "chemical_formula_anonymous": anon,
        "chemical_formula_reduced": reduced,
        "immutable_id": entry_id,
        "energy": energy,
        "nsites": len(struct),
        "lattice_vectors": struct.lattice.matrix.tolist(),
        "species_at_sites": [str(site.specie) for site in struct],
        "cartesian_site_positions": struct.cart_coords.tolist(),
    }


def write_shards(source_dir, n_shards=2):
    """Write a tiny two-class shard set, deliberately unordered."""
    os.makedirs(source_dir, exist_ok=True)
    rows = [
        make_row(fe_bcc(), "A", "Fe", "fe_hi", -6.0),
        make_row(fe_bcc(), "A", "Fe", "fe_lo", -9.0),
        make_row(nacl(), "AB", "NaCl", "nacl0", -3.0),
    ]
    shards = [rows[:2], rows[2:]] if n_shards == 2 else [rows]
    paths = []
    for i, shard_rows in enumerate(shards):
        path = os.path.join(source_dir, f"train-0000{i}-of-0000{len(shards)}.parquet")
        pl.DataFrame(shard_rows).write_parquet(path)
        paths.append(path)
    return paths


def test_build_partition_creates_sorted_file_and_deletes_shards(tmp_path):
    source = str(tmp_path / "unique_pbe")
    shards = write_shards(source)
    part = build_partition(source, verbose=False)

    assert part == partition_dir_for(source)
    for p in shards:
        assert not os.path.exists(p)
    data = data_file_for(part)
    assert os.path.isfile(data)
    df = pl.read_parquet(data)
    assert len(df) == 3
    assert df["chemical_formula_anonymous"].to_list() == ["A", "A", "AB"]
    marker = read_marker(part)
    assert marker and marker["total_rows"] == 3


def test_ensure_partitioned_is_idempotent_and_detects_staleness(tmp_path):
    source = str(tmp_path / "unique_pbe")
    write_shards(source)
    part = ensure_partitioned(source, verbose=False)
    mtime = os.path.getmtime(data_file_for(part))

    part2 = ensure_partitioned(source, verbose=False)
    assert part2 == part
    assert os.path.getmtime(data_file_for(part)) == mtime

    # staleness: new different shards appear -> rebuild triggered
    pl.DataFrame([make_row(fe_bcc(), "A", "Fe", "fe_new", -5.0)]).write_parquet(
        os.path.join(source, "train-00000-of-00001.parquet"))
    assert not partition_is_current(part, [os.path.join(source, "train-00000-of-00001.parquet")])
    part3 = ensure_partitioned(source, verbose=False)
    df = pl.read_parquet(data_file_for(part3))
    assert "fe_new" in df["immutable_id"].to_list()


def test_keep_source_does_not_rebuild_on_every_start(tmp_path, monkeypatch):
    """Regression: the JSON marker stores fingerprints as lists, shard_fingerprint()
    returns tuples; comparing them unnormalised made every start-up with
    PROTOCSP_KEEP_SOURCE=1 rebuild the database (~2 min per CLI call on LeMat)."""
    monkeypatch.setenv("PROTOCSP_KEEP_SOURCE", "1")
    source = str(tmp_path / "unique_pbe")
    shards = write_shards(source)
    part = ensure_partitioned(source, verbose=False)
    assert all(os.path.exists(p) for p in shards)
    assert partition_is_current(part, sorted(shards))
    marker_mtime = os.path.getmtime(os.path.join(part, PARTITION_MARKER))
    ensure_partitioned(source, verbose=False)
    assert os.path.getmtime(os.path.join(part, PARTITION_MARKER)) == marker_mtime


def test_incomplete_partition_without_marker_is_rebuilt(tmp_path):
    source = str(tmp_path / "unique_pbe")
    write_shards(source)
    part = build_partition(source, verbose=False)
    os.remove(os.path.join(part, PARTITION_MARKER))
    write_shards(source)
    assert read_marker(part) is None
    part2 = ensure_partitioned(source, verbose=False)
    assert read_marker(part2) is not None


def test_protocsp_end_to_end_sorted_query(tmp_path):
    source = str(tmp_path / "unique_pbe")
    write_shards(source)
    csp = ProtoCSP(source, check_symmetry=False)
    assert csp.partition_dir is not None

    entries = csp._get_entries("A")
    assert len(entries) == 2
    assert all("structure" not in e for e in entries)  # still lazy
    assert csp._get_entries("A9B9C9") == []
    cands = csp.generate("Fe", top_k=1)
    assert cands and cands[0]["structure"].composition.reduced_formula == "Fe"


def test_anon_conversion_is_consistent():
    assert _pymatgen_to_lemat_anon("AB2") == "A2B"
