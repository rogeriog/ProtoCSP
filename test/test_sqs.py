import json
import os
import pickle
import random
import subprocess
import sys

import numpy as np
import pytest
from pymatgen.core import Composition, Element, Lattice, Structure

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from protocsp.core import ProtoCSP  # noqa: E402

try:
    import sqsgenerator  # noqa: F401
    HAVE_SQS = True
    SQS_IMPORT_ERROR = None
except Exception as exc:
    HAVE_SQS = False
    SQS_IMPORT_ERROR = exc

requires_sqs = pytest.mark.skipif(not HAVE_SQS, reason=f"sqsgenerator unavailable: {SQS_IMPORT_ERROR}")
PYTHON = sys.executable
FIXTURES = os.path.join(ROOT, "test", "fixtures")


def seed(value=0):
    random.seed(value)
    np.random.seed(value)


def entry(structure, entry_id="x", energy=None):
    return {
        "structure": structure,
        "id": entry_id,
        "reduced_formula": structure.composition.reduced_formula,
        "energy_per_atom": energy,
    }


def fe_bcc(a=2.87):
    return Structure(Lattice.cubic(a), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def cs3sb2i9_supercell():
    structure = Structure.from_file(os.path.join(FIXTURES, "Cs3Sb2I9.cif"))
    structure.remove_oxidation_states()
    structure.make_supercell([1, 1, 2])
    return structure


def species_sequence(structure):
    return tuple(site.specie.symbol for site in structure)


def positions_for(structure, symbols):
    if isinstance(symbols, str):
        symbols = (symbols,)
    return sorted(
        tuple(site.frac_coords.round(6))
        for site in structure
        if site.specie.symbol in symbols
    )


@requires_sqs
def test_sqs_single_sublattice_alloy():
    seed()
    csp = ProtoCSP({}, check_symmetry=False)
    candidates = csp.generate(
        "Fe0.8Ni0.2",
        manual_base_struct=fe_bcc(),
        manual_base_id="fe",
        top_k=2,
        min_atoms=10,
        sqs=True,
        sqs_iterations=2000,
        sqs_seed=11,
    )
    assert candidates
    for candidate in candidates:
        assert candidate["structure"].composition.reduced_composition == Composition("Fe4Ni").reduced_composition
        assert "SQS" in candidate["method"]
        assert "FPS" not in candidate["method"]
        assert candidate["structure"].is_ordered


@requires_sqs
def test_sqs_seed_deterministic():
    base_entry = entry(fe_bcc(), "fe")

    def run(sqs_seed):
        seed()
        candidates = ProtoCSP({}, check_symmetry=False)._generate_doped_structure(
            base_entry,
            [Element("Fe")],
            Composition("Fe0.8Ni0.2"),
            min_atoms=10,
            top_k=3,
            sqs=True,
            sqs_iterations=2000,
            sqs_seed=sqs_seed,
        )
        return [species_sequence(candidate["structure"]) for candidate in candidates]

    first = run(11)
    repeat = run(11)
    different = run(12)
    assert first == repeat
    assert first != different


@requires_sqs
def test_sqs_multi_species_parent_single_sublattice_pinning():
    seed()
    base = cs3sb2i9_supercell()
    candidates = ProtoCSP({}, check_symmetry=False)._generate_doped_structure(
        entry(base, "cs3sb2i9"),
        [Element("Cs"), Element("Sb"), Element("I")],
        Composition("Cs3SbBiI9"),
        min_atoms=28,
        top_k=2,
        sqs=True,
        sqs_iterations=5000,
        sqs_seed=11,
        site_map={"Bi": "Sb"},
    )
    assert candidates
    candidate = candidates[0]
    assert candidate["structure"].composition.reduced_composition == Composition("Cs3SbBiI9").reduced_composition
    assert "SQS" in candidate["method"]
    assert "FPS" not in candidate["method"]

    for symbol in ("Cs", "I"):
        assert positions_for(candidate["structure"], symbol) == positions_for(base, symbol)
    assert positions_for(candidate["structure"], ("Sb", "Bi")) == positions_for(base, "Sb")


@requires_sqs
def test_sqs_multi_sublattice():
    seed()
    base = cs3sb2i9_supercell()
    candidates = ProtoCSP({}, check_symmetry=False)._generate_doped_structure(
        entry(base, "cs3sb2i9"),
        [Element("Cs"), Element("Sb"), Element("I")],
        Composition("Cs2TlSb2I8Cl"),
        min_atoms=28,
        top_k=2,
        sqs=True,
        sqs_iterations=5000,
        sqs_seed=11,
        site_map={"Tl": "Cs", "Cl": "I"},
    )
    assert candidates
    candidate = candidates[0]
    assert candidate["structure"].composition.reduced_composition == Composition("Cs2TlSb2I8Cl").reduced_composition
    assert "SQS" in candidate["method"]
    assert "FPS" not in candidate["method"]
    assert positions_for(candidate["structure"], ("Cs", "Tl")) == positions_for(base, "Cs")
    assert positions_for(candidate["structure"], ("I", "Cl")) == positions_for(base, "I")
    assert positions_for(candidate["structure"], "Sb") == positions_for(base, "Sb")


@requires_sqs
def test_grouping_uses_sqs_when_requested():
    seed()
    nacl = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    library = {"AB": [entry(nacl, "nacl", -3.0)]}
    kwargs = dict(top_k=2, min_atoms=8, sqs_iterations=3000, sqs_seed=11)

    with_sqs = ProtoCSP(library, check_symmetry=False).generate("K0.2Na0.8Cl", sqs=True, **kwargs)
    assert with_sqs
    assert "SQS" in with_sqs[0]["method"]
    assert with_sqs[0]["fidelity"]["composition_exact"] is True
    target = Composition("K0.2Na0.8Cl")
    for element in target.elements:
        assert with_sqs[0]["structure"].composition.get_atomic_fraction(element) == pytest.approx(
            target.get_atomic_fraction(element), abs=1e-8
        )

    seed()
    without_sqs = ProtoCSP(library, check_symmetry=False).generate("K0.2Na0.8Cl", sqs=False, **kwargs)
    assert without_sqs
    assert "SQS" not in without_sqs[0]["method"]
    assert without_sqs[0]["fidelity"]["composition_exact"] is True


def test_disordered_output_manual_base():
    seed()
    candidates = ProtoCSP({}, check_symmetry=False).generate(
        "Fe0.8Ni0.2",
        manual_base_struct=fe_bcc(),
        manual_base_id="fe",
        top_k=1,
        min_atoms=10,
        output_disordered=True,
    )
    assert candidates
    candidate = candidates[0]
    structure = candidate["structure"]
    assert structure.is_ordered is False
    assert candidate["fidelity"]["composition_exact"] is True
    assert "disordered" in candidate["method"].lower()
    assert "disordered_occupancy_output" in candidate["warnings"]
    for site in structure:
        assert sum(site.species.values()) == pytest.approx(1.0)
    target = Composition("Fe0.8Ni0.2")
    for element in target.elements:
        assert structure.composition.get_atomic_fraction(element) == pytest.approx(target.get_atomic_fraction(element), abs=1e-8)


def test_disordered_output_database_path():
    seed()
    library = {"A": [entry(fe_bcc(), "fe", -8.0)]}
    candidates = ProtoCSP(library, check_symmetry=False).generate(
        "Fe0.8Ni0.2", top_k=1, min_atoms=10, output_disordered=True
    )
    assert candidates
    assert candidates[0]["structure"].is_ordered is False
    assert candidates[0]["fidelity"]["composition_exact"] is True
    assert "disordered_occupancy_output" in candidates[0]["warnings"]


def test_ordered_default_unchanged():
    seed()
    manual = ProtoCSP({}, check_symmetry=False).generate(
        "Fe0.8Ni0.2",
        manual_base_struct=fe_bcc(),
        manual_base_id="fe",
        top_k=1,
        min_atoms=10,
    )
    assert manual
    assert manual[0]["structure"].is_ordered

    seed()
    library = {"A": [entry(fe_bcc(), "fe", -8.0)]}
    database = ProtoCSP(library, check_symmetry=False).generate(
        "Fe0.8Ni0.2", top_k=1, min_atoms=10
    )
    assert database
    assert database[0]["structure"].is_ordered


def test_cli_allow_disordered_smoke(tmp_path):
    struct = fe_bcc()
    index = tmp_path / "library.parquet"
    import polars as pl
    pl.DataFrame([{
        "chemical_formula_anonymous": "A",
        "chemical_formula_reduced": "Fe",
        "immutable_id": "fe",
        "energy": -16.0,
        "nsites": 2,
        "lattice_vectors": struct.lattice.matrix.tolist(),
        "species_at_sites": [str(site.specie) for site in struct],
        "cartesian_site_positions": struct.cart_coords.tolist(),
    }]).write_parquet(index)
    outdir = tmp_path / "out_disordered"
    result = subprocess.run(
        [
            PYTHON,
            os.path.join(ROOT, "protocsp", "main.py"),
            "Fe0.8Ni0.2",
            "--index",
            str(index),
            "--output-dir",
            str(outdir),
            "--allow-disordered",
            "--top-k",
            "1",
            "--min-atoms",
            "10",
            "--skip-symmetry-analysis",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    metadata = json.loads((outdir / "Fe0.8Ni0.2_generation_metadata.json").read_text())
    assert metadata["settings"]["allow_disordered"] is True
    assert metadata["candidates"]
    assert "disordered_occupancy_output" in metadata["candidates"][0]["warnings"]
    assert metadata["candidates"][0]["structural_facts"]["is_ordered"] is False


@requires_sqs
def test_sqs_autoscales_small_primitive_base():
    """SQS on a small primitive base must scale up automatically.

    The 14-site primitive Cs3Sb2I9 cell leaves a single Bi atom on the Sb
    sublattice -- no pair correlations to optimize -- and is small enough to
    make sqsgenerator return empty packs. SQS mode must therefore raise the
    supercell floor instead of silently falling back to FPS.
    """
    seed()
    base = Structure.from_file(os.path.join(FIXTURES, "Cs3Sb2I9.cif"))
    candidates = ProtoCSP({}, check_symmetry=False).generate(
        "Cs3SbBiI9",
        manual_base_struct=base,
        manual_base_id="cs3sb2i9",
        top_k=1,
        min_atoms=8,
        sqs=True,
        sqs_iterations=2000,
        sqs_seed=5,
    )
    assert candidates
    candidate = candidates[0]
    assert "SQS Generation" in candidate["method"], f"expected real SQS, got: {candidate['method']}"
    structure = candidate["structure"]
    assert structure.num_sites >= 24
    # rarest species must have at least two atoms for non-trivial correlations
    amounts = structure.composition.get_el_amt_dict()
    assert amounts["Bi"] >= 2
    assert amounts["Sb"] >= 2
    assert candidate["fidelity"]["composition_exact"] is True


@requires_sqs
def test_sqs_autoscale_respects_larger_user_min_atoms():
    """The SQS floor must never shrink a larger user-requested cell."""
    seed()
    base = Structure.from_file(os.path.join(FIXTURES, "Cs3Sb2I9.cif"))
    small = ProtoCSP({}, check_symmetry=False).generate(
        "Cs3SbBiI9", manual_base_struct=base, manual_base_id="x",
        top_k=1, min_atoms=8, sqs=True, sqs_iterations=1500, sqs_seed=5,
    )
    seed()
    large = ProtoCSP({}, check_symmetry=False).generate(
        "Cs3SbBiI9", manual_base_struct=base, manual_base_id="x",
        top_k=1, min_atoms=40, sqs=True, sqs_iterations=1500, sqs_seed=5,
    )
    assert small and large
    assert large[0]["structure"].num_sites >= small[0]["structure"].num_sites
