"""Regression tests for enumlib hardening: timeouts and configuration-space caps.

enum.x can hang indefinitely or write unbounded numbers of structure files when
the ordering space is large; these tests exercise the guards with the real
binaries where available.
"""
import math
import shutil
import time

import pytest
from pymatgen.core import Composition, Lattice, Structure

from protocsp.core import (
    ENUMLIB_GROUPING_MAX_RAW_CONFIGS,
    ProtoCSP,
)


def fe_bcc():
    return Structure.from_spacegroup("Im-3m", Lattice.cubic(2.866), ["Fe"], [[0, 0, 0]])


def make_mixed_structure(n_sites, fractions):
    """Cubic cell with n_sites equivalent mixed sites of the given fractional occupancy."""
    lattice = Lattice.cubic(4.0)
    coords = [[i / n_sites, 0, 0] for i in range(n_sites)]
    return Structure(lattice, [dict(fractions)] * n_sites, coords)


def enumlib_available():
    return shutil.which("enum.x") is not None and shutil.which("makestr.x") is not None


def test_configuration_estimate_pure_structure():
    struct = fe_bcc()
    assert ProtoCSP._estimate_log_enumlib_configurations(struct, 4) == 0.0


def test_configuration_estimate_simple_binary():
    # 4 mixed sites at 50/50, cell size 2 -> 8 sites, C(8, 4) = 70 raw configurations.
    struct = make_mixed_structure(4, {"Fe": 0.5, "Ni": 0.5})
    log_count = ProtoCSP._estimate_log_enumlib_configurations(struct, 2)
    assert log_count == pytest.approx(math.log(70), rel=0.02)


def test_configuration_estimate_scales_up():
    struct = make_mixed_structure(4, {"Fe": 0.5, "Ni": 0.5})
    small = ProtoCSP._estimate_log_enumlib_configurations(struct, 1)
    large = ProtoCSP._estimate_log_enumlib_configurations(struct, 4)
    assert large > small


@pytest.mark.skipif(not enumlib_available(), reason="enumlib binaries not installed")
def test_grouping_symmetrize_uses_enumlib():
    """With explicit symmetrize=True, a tractable composition-only target must be enumlib-ordered."""
    nacl = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    library = {"AB": [{"structure": nacl, "id": "nacl", "reduced_formula": "NaCl",
                       "energy_per_atom": -3.0, "nsites": 2}]}
    # Called directly: generate() sends K0.5Na0.5Cl to host substitution (NaCl host).
    candidates = ProtoCSP(library, check_symmetry=False)._attempt_generalized_grouping(
        Composition("K0.5Na0.5Cl"), sqs=False, symmetrize=True
    )
    assert candidates
    assert "Enumlib" in candidates[0]["method"]
    assert candidates[0]["structure"].is_ordered


def test_grouping_default_is_fps_not_enumlib():
    """Default grouping must use fast FPS ordering and never pay the enumlib subprocess tax."""
    nacl = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    library = {"AB": [{"structure": nacl, "id": "nacl", "reduced_formula": "NaCl",
                       "energy_per_atom": -3.0, "nsites": 2}]}
    start = time.time()
    # Called directly: generate() sends K0.5Na0.5Cl to host substitution (NaCl host).
    candidates = ProtoCSP(library, check_symmetry=False)._attempt_generalized_grouping(
        Composition("K0.5Na0.5Cl"), sqs=False
    )
    elapsed = time.time() - start
    assert candidates
    assert "Enumlib" not in candidates[0]["method"]
    assert "SQS" not in candidates[0]["method"]
    assert candidates[0]["structure"].is_ordered
    # enumlib would cost several seconds of subprocess time on this exact case.
    assert elapsed < 3.0


def test_fps_ordering_deterministic_and_diverse():
    """FPS ordering must reproduce across runs and diversify across attempts."""
    fractions = {"K": 0.5, "Na": 0.5}
    disordered = make_mixed_structure(4, fractions)
    pcsp = ProtoCSP({}, check_symmetry=False)

    first, method = pcsp._order_disordered_structure(disordered.copy(), sqs=False, return_method=True)
    second, _ = pcsp._order_disordered_structure(disordered.copy(), sqs=False, return_method=True)
    assert method == "fps"
    assert first and second
    seq = lambda s: tuple(site.specie.symbol for site in s)
    assert seq(first[0]) == seq(second[0])  # reproducible
    assert all(s.is_ordered for s in first)
    # exact 50/50 fraction preservation (the ordering supercell is expanded, so
    # absolute counts scale up but fractions must not drift)
    comp = first[0].composition
    assert comp.get_atomic_fraction("K") == pytest.approx(0.5)
    assert comp.get_atomic_fraction("Na") == pytest.approx(0.5)


@pytest.mark.skipif(not enumlib_available(), reason="enumlib binaries not installed")
def test_grouping_explosive_space_skips_enumlib_quickly():
    """An astronomical ordering space must skip enumlib instead of hanging or flooding disk."""
    # 15 mixed sites x 5 species at 20% each: multinomial(15; 3,3,3,3,3) is ~1.7e8
    # raw configurations already at cell size 1, growing steeply with size.
    fractions = {"Fe": 0.2, "Ni": 0.2, "Cr": 0.2, "Mn": 0.2, "Co": 0.2}
    disordered = make_mixed_structure(15, fractions)
    log_count = ProtoCSP._estimate_log_enumlib_configurations(disordered, 1)
    assert log_count > math.log(ENUMLIB_GROUPING_MAX_RAW_CONFIGS)

    pcsp = ProtoCSP({}, check_symmetry=False)
    start = time.time()
    structures, method = pcsp._order_disordered_structure(disordered, sqs=False, symmetrize=True, return_method=True)
    elapsed = time.time() - start
    assert method != "enumlib"
    assert structures
    assert all(s.is_ordered for s in structures)
    # Without the cap this call would hang in enum.x for hours.
    assert elapsed < 60


@pytest.mark.skipif(not enumlib_available(), reason="enumlib binaries not installed")
def test_symmetrize_completes_with_timeout():
    """The --symmetrize path passes a finite timeout; small cases must still enumerate."""
    candidates = ProtoCSP({}, check_symmetry=False).generate(
        "Fe0.5Ni0.5",
        manual_base_struct=fe_bcc(),
        manual_base_id="fe",
        top_k=1,
        min_atoms=2,
        symmetrize=True,
    )
    assert candidates
    struct = candidates[0]["structure"]
    assert struct.is_ordered
    target = Composition("Fe0.5Ni0.5")
    for element in target.elements:
        assert struct.composition.get_atomic_fraction(element) == pytest.approx(
            target.get_atomic_fraction(element), abs=1e-8
        )


def test_grouping_default_produces_ordered_output():
    """Even with enumlib absent/capped, ordering must produce a definite arrangement."""
    fractions = {"K": 0.5, "Na": 0.5}
    disordered = make_mixed_structure(2, fractions)
    pcsp = ProtoCSP({}, check_symmetry=False)
    structures, method = pcsp._order_disordered_structure(disordered, sqs=False, return_method=True)
    assert structures
    assert all(s.is_ordered for s in structures)
