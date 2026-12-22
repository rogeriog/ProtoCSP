import json
import os
import pickle
import random
import subprocess
import sys
from collections import Counter

import numpy as np
import polars as pl
import pytest
from pymatgen.core import Composition, Element, Lattice, Structure

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from protocsp.core import ProtoCSP, _pymatgen_to_lemat_anon  # noqa: E402

PYTHON = sys.executable
FIXTURES = os.path.join(ROOT, "test", "fixtures")


def seed():
    random.seed(0)
    np.random.seed(0)


def entry(structure, entry_id="x", energy=None):
    return {
        "structure": structure,
        "id": entry_id,
        "reduced_formula": structure.composition.reduced_formula,
        "energy_per_atom": energy,
    }


def fe_bcc(a=2.87):
    return Structure(Lattice.cubic(a), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def test_single_site_base_rebalances_major_elements():
    seed()
    csp = ProtoCSP({})
    cands = csp._generate_doped_structure(
        entry(fe_bcc()), [Element("Fe"), Element("Ni")], Composition("Fe0.8Ni0.2"),
        min_atoms=10, top_k=3)
    assert cands
    for cand in cands:
        assert cand["structure"].composition.reduced_composition == Composition("Fe4Ni").reduced_composition


def test_ordered_host_ratios_are_rebalanced():
    seed()
    base = Structure(Lattice.tetragonal(2.52, 3.6), ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    csp = ProtoCSP({})
    cands = csp._generate_doped_structure(
        entry(base), [Element("Fe"), Element("Ni")], Composition("Fe0.8Ni0.2"),
        min_atoms=10, top_k=2)
    assert cands
    for cand in cands:
        assert cand["structure"].composition.reduced_composition == Composition("Fe4Ni").reduced_composition
        assert "Substitutional" in cand["method"]
        assert "Unmodified" not in cand["method"]


def test_interstitial_count_is_relative_to_final_composition():
    seed()
    csp = ProtoCSP({})
    cand = csp._generate_doped_structure(
        entry(fe_bcc()), [Element("Fe")], Composition("Fe0.9C0.1"), min_atoms=20, top_k=1)[0]
    counts = Counter(site.specie.symbol for site in cand["structure"])
    assert cand["structure"].composition.reduced_composition == Composition("Fe9C").reduced_composition
    assert counts["Fe"] == 9 * counts["C"]
    lattice_sites = cand["structure"].num_sites - counts["C"]
    assert counts["Fe"] == lattice_sites


# Real steel compositions from the matbench steels dataset (the CSV previously
# shipped in the repo is inlined here; generation does not use its targets).
MATBENCH_STEELS = [
    "Fe0.8C0.1Mn0.05Cr0.03Ni0.02",
    "Fe0.75C0.15Si0.05Mn0.03Cr0.02",
    "Fe0.7C0.2Mn0.05Ni0.03Mo0.02",
]


@pytest.mark.parametrize("composition", MATBENCH_STEELS)
def test_steel_reduced_composition_is_exact(composition):
    seed()
    csp = ProtoCSP({})
    target = Composition(composition)
    cand = csp._generate_doped_structure(
        entry(fe_bcc()), [Element("Fe")], target, min_atoms=20, top_k=1)[0]
    # the smallest fraction in all three steels is 0.02, exact at 100 lattice+interstitial atoms
    for el in target.elements:
        assert cand["structure"].composition.get_atomic_fraction(el) == pytest.approx(target.get_atomic_fraction(el), abs=1e-8)


def test_foreign_base_elements_do_not_raise_and_foreign_candidates_are_rejected():
    seed()
    csp = ProtoCSP({})
    base = Structure(Lattice.cubic(4.2), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    cands = csp._generate_doped_structure(
        entry(base), [Element("Fe")], Composition("Fe0.9Ni0.1"), min_atoms=10, top_k=1)
    assert cands

    target = Composition("Fe0.9Ni0.1")
    foreign = entry(base, "foreign")
    foreign["method"] = "Transmutation"
    assert csp._finalize_candidates([foreign], 1, target_comp=target) == []


def test_substitution_reallocates_when_preferred_host_capacity_is_exhausted():
    seed()
    base = Structure(
        Lattice.cubic(5.0), ["Fe"] * 9 + ["Ni"],
        [[i % 2 * 0.4, (i // 2) % 2 * 0.4, i // 4 * 0.2] for i in range(10)])
    cands = ProtoCSP({})._generate_doped_structure(
        entry(base), [Element("Fe")], Composition("Cu0.5Ag0.5"), min_atoms=10, top_k=1)
    assert cands[0]["structure"].composition.reduced_composition == Composition("CuAg").reduced_composition


def test_transmutation_validation_and_parent_space_group():
    csp = ProtoCSP({})
    mg6o = Structure(
        Lattice.cubic(6.0), ["O"] + ["Mg"] * 6,
        [[0, 0, 0], [0.3, 0, 0], [0.7, 0, 0], [0, 0.3, 0],
         [0, 0.7, 0], [0, 0, 0.3], [0, 0, 0.7]])
    assert csp._transmute_structure(entry(mg6o), Composition("TiO6")) is None

    nacl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    parent = entry(nacl, "nacl")
    parent["parent_space_group"] = "Fm-3m"
    out = csp._transmute_structure(parent, Composition("KBr"))
    assert out is not None
    assert out["structure"].composition.reduced_composition == Composition("KBr").reduced_composition
    assert out["parent_space_group"] == "Fm-3m"


def test_exact_match_preserves_geometry_and_library_cache():
    struct = fe_bcc()
    lib = {"A": [entry(struct, "fe", -8.0)]}
    csp = ProtoCSP(lib)
    original_volume = struct.volume
    first = csp.generate("Fe", top_k=1)
    second = csp.generate("Fe", top_k=1)
    assert first[0]["structure"].volume == pytest.approx(original_volume)
    assert second[0]["structure"].volume == pytest.approx(original_volume)
    assert lib["A"][0]["structure"].volume == pytest.approx(original_volume)
    assert "method" not in lib["A"][0]


def test_exact_candidate_energy_order_and_multiplicity_metadata():
    s1 = fe_bcc(2.87)
    s2 = fe_bcc(2.95)
    lib = {"A": [entry(s1, "zero", 0.0), entry(s2, "higher", 0.5)]}
    cands = ProtoCSP(lib).generate("Fe", top_k=2)
    assert [c["id"] for c in cands] == ["zero", "higher"]
    assert [c["exact_candidate_count"] for c in cands] == [2, 2]
    assert [c["exact_candidate_rank"] for c in cands] == [1, 2]
    assert all(c["exact_candidate_selection"] == "lowest_energy_per_atom_first" for c in cands)
    assert all("multiple_exact_database_candidates" in c["warnings"] for c in cands)


def test_sanity_check_detects_exact_overlap_but_accepts_single_site():
    csp = ProtoCSP({})
    overlap = Structure(Lattice.cubic(4.0), ["Na", "Cl", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    single = Structure(Lattice.cubic(2.5), ["Cu"], [[0, 0, 0]])
    nacl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert csp._sanity_check(overlap) is False
    assert csp._sanity_check(single) is True
    assert csp._sanity_check(nacl) is True


def test_decorated_manual_base_is_exact_match_and_preserves_geometry():
    decorated = Structure.from_file(os.path.join(FIXTURES, "Cs3Sb2I9.cif"))
    original_volume = decorated.volume
    cands = ProtoCSP({}).generate("Cs3Sb2I9", top_k=1, manual_base_struct=decorated, manual_base_id="cs3sb2i9")
    assert cands[0]["method"] == "Manual Base (Exact Match)"
    assert cands[0]["structure"].volume == pytest.approx(original_volume)
    assert cands[0]["fidelity"]["parent_geometry_preserved"] is True


def test_grouping_approximant_fidelity_and_opt_in_rejection():
    seed()
    nacl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    lib = {"AB": [entry(nacl, "nacl", -3.0)]}
    target = Composition("K0.3Na0.7Cl")
    # generate() now reads K0.3Na0.7Cl as NaCl with K on Na (exact, host route), so the
    # grouping path's approximant reporting is exercised directly.
    csp = ProtoCSP(lib)
    cands = csp._finalize_candidates(csp._attempt_generalized_grouping(target), 2, target_comp=target)
    assert cands
    fidelity = cands[0]["fidelity"]
    assert fidelity["composition_exact"] is False
    assert fidelity["composition_l1_mismatch"] > 0
    assert "generated_composition_mismatch_moderate" in cands[0]["warnings"]

    seed()
    strict = ProtoCSP(lib, max_composition_mismatch=0.01)
    assert strict._finalize_candidates(strict._attempt_generalized_grouping(target), 2, target_comp=target) == []

    seed()
    host = ProtoCSP(lib).generate("K0.3Na0.7Cl", top_k=1)[0]
    assert host["method_family"] == "host_substitution"
    assert host["fidelity"]["composition_exact"] is True


def test_verbose_controls_debug_output(capsys):
    struct = fe_bcc()
    lib = {"A": [entry(struct, "fe", -8.0)]}
    ProtoCSP(lib, verbose=False).generate("Fe", top_k=1)
    assert "[DEBUG]" not in capsys.readouterr().out
    ProtoCSP(lib, verbose=True).generate("Fe", top_k=1)
    assert "[DEBUG]" in capsys.readouterr().out


def test_symmetry_analysis_is_optional_and_centrosymmetry_is_cheap_metadata():
    nacl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    zno = Structure.from_spacegroup(
        "P63mc", Lattice.hexagonal(3.25, 5.2), ["Zn", "O"], [[1/3, 2/3, 0], [1/3, 2/3, 0.375]])

    lib = {"AB": [entry(nacl, "nacl", 0.0)]}
    cand = ProtoCSP(lib, check_symmetry=False).generate("NaCl", top_k=1)[0]
    assert cand["structural_facts"]["space_group"] == "Not analyzed"
    assert cand["structural_facts"]["is_centrosymmetric"] is None

    cand = ProtoCSP(lib).generate("NaCl", top_k=1)[0]
    assert cand["structural_facts"]["is_centrosymmetric"] is True
    lib = {"AB": [entry(zno, "zno", 0.0)]}
    cand = ProtoCSP(lib).generate("ZnO", top_k=1)[0]
    assert cand["structural_facts"]["is_centrosymmetric"] is False


def write_fe_parquet(path):
    rows = []
    for idx, (a, energy) in enumerate([(2.87, -8.0), (2.95, -7.0)]):
        struct = fe_bcc(a)
        rows.append({
            "chemical_formula_anonymous": "A",
            "chemical_formula_reduced": "Fe",
            "immutable_id": f"fe{idx}",
            "energy": energy,
            "nsites": 2,
            "lattice_vectors": struct.lattice.matrix.tolist(),
            "species_at_sites": [str(site.specie) for site in struct],
            "cartesian_site_positions": struct.cart_coords.tolist(),
        })
    pl.DataFrame(rows).write_parquet(path)


def test_parquet_lazy_hydration_and_anonymous_formula_conversion(tmp_path):
    parquet_path = tmp_path / "tiny.parquet"
    write_fe_parquet(parquet_path)
    csp = ProtoCSP(str(parquet_path))
    entries = csp._get_entries("A")
    assert len(entries) == 2
    assert all("structure" not in e for e in entries)
    base_entries, _ = csp._find_base_entries(Composition("Fe0.9Ni0.1"), num_bases=1)
    assert base_entries and isinstance(base_entries[0].get("structure"), Structure)

    cands = csp.generate("Fe", top_k=2)
    assert [c["id"] for c in cands] == ["fe0", "fe1"]
    assert cands[0]["energy_per_atom"] == pytest.approx(-4.0)
    assert cands[1]["energy_per_atom"] == pytest.approx(-3.5)
    assert _pymatgen_to_lemat_anon("AB2") == "A2B"
    assert _pymatgen_to_lemat_anon("A0.3B0.7C") == "A0.3B0.7C"


def test_cli_smoke_writes_generation_metadata(tmp_path):
    index = tmp_path / "library.parquet"
    write_fe_parquet(index)
    outdir = tmp_path / "out"
    result = subprocess.run(
        [PYTHON, os.path.join(ROOT, "protocsp", "main.py"), "Fe", "--index", str(index),
         "--output-dir", str(outdir), "--save-cif"],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout
    metadata_path = outdir / "Fe_generation_metadata.json"
    assert metadata_path.exists()
    metadata = json.loads(metadata_path.read_text())
    assert metadata["metadata_schema_version"] == 1
    assert metadata["settings"]["max_composition_mismatch"] is None
    assert metadata["candidates"]
    cand = metadata["candidates"][0]
    assert cand["fidelity"]["composition_exact"] is True
    assert cand["database_energy_per_atom_eV"] == pytest.approx(-4.0)
    assert cand["total_energy_per_atom_eV"] is None


def test_cli_site_map_manual_base_exact_composition(tmp_path):
    struct = fe_bcc()
    lib = {"A": [entry(struct, "fe", -8.0)]}
    index = tmp_path / "library.pkl"
    with open(index, "wb") as f:
        pickle.dump(lib, f)
    outdir = tmp_path / "out_site_map"
    result = subprocess.run(
        [PYTHON, os.path.join(ROOT, "protocsp", "main.py"), "Cs3SbBiI9", "--index", str(index),
         "--output-dir", str(outdir), "--base-cif", os.path.join(FIXTURES, "Cs3Sb2I9.cif"),
         "--site-map", '{"Bi": "Sb"}', "--top-k", "1"],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout
    metadata = json.loads((outdir / "Cs3SbBiI9_generation_metadata.json").read_text())
    assert metadata["candidates"]
    assert metadata["candidates"][0]["fidelity"]["composition_exact"] is True
    assert metadata["settings"]["site_map"] == {"Bi": "Sb"}


def test_grouping_approximant_is_repaired_to_the_target_composition():
    # K0.3Rb0.7Cl: the RbCl host is absent, so grouping on NaCl gives an approximant in the
    # 2-atom parent cell; generate() re-dopes it on the same framework to the exact target.
    seed()
    nacl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    lib = {"AB": [entry(nacl, "nacl", -3.0)]}
    c = ProtoCSP(lib).generate("K0.3Rb0.7Cl", top_k=1)[0]
    assert c["method_family"] == "generalized_grouping"
    assert c["method"].endswith("+ composition repair")
    assert c["composition_repair"]["l1_before"] > 0
    assert c["fidelity"]["composition_exact"] is True
