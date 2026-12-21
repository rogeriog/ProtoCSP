"""Tests for the LeMat-specific candidate curation (ProtoCSP(lemat_curation=...)).

Each test builds a tiny parquet file in the LeMat-Bulk schema that reproduces one
defect seen in the real database (see the LeMat curation block in protocsp/core.py):
per-source energy offsets, vacuum cells, and isolated broken entries.
"""

import polars as pl
import pytest
from pymatgen.core import Lattice, Structure

from protocsp.core import LEMAT_CROSS_SOURCE_HF_MAX_GAP, ProtoCSP


def rocksalt(a=5.64):
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def cscl(a=3.3):
    return Structure(Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def element(symbol, a=4.0):
    return Structure(Lattice.cubic(a), [symbol], [[0, 0, 0]])


def row(struct, anon, reduced, entry_id, e_per_atom, lemat_schema=True):
    r = {
        "chemical_formula_anonymous": anon,
        "chemical_formula_reduced": reduced,
        "immutable_id": entry_id,
        "energy": e_per_atom * len(struct),
        "nsites": len(struct),
        "lattice_vectors": struct.lattice.matrix.tolist(),
        "species_at_sites": [str(site.specie) for site in struct],
        "cartesian_site_positions": struct.cart_coords.tolist(),
    }
    if lemat_schema:
        r["cross_compatibility"] = True
    return r


def elemental_rows(lemat_schema=True):
    # Per-source offset of 1 eV/atom: OQMD elements sit 1 eV/atom below MP ones,
    # like the pseudopotential offsets between sources in LeMat.
    return [
        row(element("Na"), "A", "Na", "mp-na", -1.0, lemat_schema),
        row(element("Cl"), "A", "Cl", "mp-cl", -1.0, lemat_schema),
        row(element("Na"), "A", "Na", "oqmd-na", -2.0, lemat_schema),
        row(element("Cl"), "A", "Cl", "oqmd-cl", -2.0, lemat_schema),
    ]


def write(path, rows):
    pl.DataFrame(rows).write_parquet(path)
    return str(path)


def test_auto_detection_follows_schema(tmp_path):
    lemat = write(tmp_path / "lemat.parquet", elemental_rows(True))
    custom = write(tmp_path / "custom.parquet", elemental_rows(False))
    assert ProtoCSP(lemat).lemat_curation is True
    assert ProtoCSP(custom).lemat_curation is False
    assert ProtoCSP({}).lemat_curation is False
    assert ProtoCSP(lemat, lemat_curation=False).lemat_curation is False
    assert ProtoCSP(custom, lemat_curation=True).lemat_curation is True


def offset_library(tmp_path):
    # Raw energy prefers the OQMD CsCl cell (-3.9 < -3.0 eV/atom), but against each
    # source's own elements the MP rocksalt is more stable: Hf(mp) = -3.0 - (-1.0) = -2.0,
    # Hf(oqmd) = -3.9 - (-2.0) = -1.9.
    rows = elemental_rows() + [
        row(cscl(), "AB", "NaCl", "oqmd-cscl", -3.9),
        row(rocksalt(), "AB", "NaCl", "mp-rocksalt", -3.0),
    ]
    return write(tmp_path / "lemat.parquet", rows)


def test_exact_match_ranks_by_source_referenced_formation_energy(tmp_path):
    path = offset_library(tmp_path)
    curated = ProtoCSP(path).generate("NaCl", top_k=2)
    assert [c["id"] for c in curated] == ["mp-rocksalt", "oqmd-cscl"]
    assert curated[0]["lemat_formation_energy_per_atom"] == pytest.approx(-2.0)
    assert curated[0]["exact_candidate_selection"] == "lemat_formation_energy_per_atom_first"

    # With curation off the previous raw-energy order is unchanged.
    raw = ProtoCSP(path, lemat_curation=False).generate("NaCl", top_k=2)
    assert [c["id"] for c in raw] == ["oqmd-cscl", "mp-rocksalt"]
    assert raw[0]["exact_candidate_selection"] == "lowest_energy_per_atom_first"


def test_vacuum_cell_is_removed_even_when_lowest_in_energy(tmp_path):
    vacuum = rocksalt(5.64 * 1.6)  # ~4x the volume per atom: a cell with vacuum
    rows = elemental_rows() + [
        row(rocksalt(), "AB", "NaCl", "mp-rocksalt", -3.0),
        row(vacuum, "AB", "NaCl", "mp-vacuum", -3.2),
    ]
    path = write(tmp_path / "lemat.parquet", rows)
    ids = [e["id"] for e in ProtoCSP(path)._get_entries("AB")]
    assert ids == ["mp-rocksalt"]
    # Without curation the vacuum cell wins on raw energy.
    assert ProtoCSP(path, lemat_curation=False).generate("NaCl", top_k=1)[0]["id"] == "mp-vacuum"


def test_cross_source_outlier_is_removed(tmp_path):
    rows = elemental_rows() + [
        row(cscl(), "AB", "NaCl", "oqmd-cscl", -3.9),              # Hf -1.9
        row(rocksalt(), "AB", "NaCl", "mp-rocksalt", -3.0),        # Hf -2.0
        row(rocksalt(5.5), "AB", "NaCl", "mp-broken", -4.5),       # Hf -3.5: 1.6 below OQMD's best
    ]
    path = write(tmp_path / "lemat.parquet", rows)
    ids = [e["id"] for e in ProtoCSP(path)._get_entries("AB")]
    assert "mp-broken" not in ids
    assert set(ids) == {"oqmd-cscl", "mp-rocksalt"}
    assert LEMAT_CROSS_SOURCE_HF_MAX_GAP < 1.6


def test_single_source_is_never_outlier_filtered(tmp_path):
    rows = elemental_rows() + [
        row(rocksalt(), "AB", "NaCl", "mp-rocksalt", -3.0),
        row(rocksalt(5.5), "AB", "NaCl", "mp-deep", -4.5),
    ]
    path = write(tmp_path / "lemat.parquet", rows)
    ids = [e["id"] for e in ProtoCSP(path)._get_entries("AB")]
    assert set(ids) == {"mp-rocksalt", "mp-deep"}


def test_doping_parent_uses_curated_order(tmp_path):
    # The parent for a doped target comes from _rank_prototypes_by_similarity, whose
    # tie-breaker previously used raw energy and picked the OQMD CsCl cell.
    path = offset_library(tmp_path)
    ranked = ProtoCSP(path)._rank_prototypes_by_similarity(
        ProtoCSP(path)._get_entries("AB"), rocksalt().composition)
    assert ranked[0]["id"] == "mp-rocksalt"
