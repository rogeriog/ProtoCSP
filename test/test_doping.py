"""Tests for manual-base doping: commensurate supercells, site_map (single and split), FPS.

Run: python -m pytest test/test_doping.py
"""
import os
import random
import sys
from collections import Counter

import numpy as np
import pytest
from pymatgen.core import Composition, Element, Structure

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from protocsp.core import ProtoCSP  # noqa: E402


@pytest.fixture(scope="module")
def csp():
    return ProtoCSP({})


def base(name):
    s = Structure.from_file(os.path.join(ROOT, "test", "fixtures", name))
    return {"structure": s, "id": name, "reduced_formula": s.composition.reduced_formula}


def doped(csp, base_entry, formula, site_map, min_atoms=20, top_k=3):
    random.seed(0)
    return csp._generate_doped_structure(
        base_entry, list(base_entry["structure"].composition.elements), Composition(formula),
        min_atoms=min_atoms, top_k=top_k, site_map=site_map)


def host_of_each_site(base_entry, out):
    """Base species each output site replaced (doping keeps the supercell's site order)."""
    s = base_entry["structure"]
    scale = [int(round(x)) for x in np.array(out.lattice.abc) / np.array(s.lattice.abc)]
    sup = s.copy()
    sup.make_supercell(scale)
    assert len(sup) == len(out)
    return [site.specie.symbol for site in sup]


def occupancy(base_entry, out):
    """{(host, element): count}."""
    return Counter(zip(host_of_each_site(base_entry, out), (x.specie.symbol for x in out)))


# --- commensurate supercell ---------------------------------------------------------------

def test_commensurate_scaling_doubles_cell_when_base_is_incommensurate(csp):
    s = base("Cs4PbBr6.cif")["structure"]  # 66 sites, 6 B sites
    comp = Composition("Tl16Cd3NiF24")       # Cd3Ni needs a multiple of 4 B sites
    fr = {e: comp[e] / comp.num_atoms for e in comp}
    scaling = csp._commensurate_scaling(s, fr, min_sites=20)
    assert np.prod(scaling) == 2


def test_commensurate_scaling_keeps_cell_when_already_integral(csp):
    s = base("Cs4PbBr6.cif")["structure"]
    comp = Composition("Rb4PbBr6")
    fr = {e: comp[e] / comp.num_atoms for e in comp}
    assert csp._commensurate_scaling(s, fr, min_sites=20) == [1, 1, 1]


def test_commensurate_scaling_none_when_too_large(csp):
    s = base("Cs4PbBr6.cif")["structure"]
    fr = {Element("Cs"): 1 / 1201, Element("Br"): 1200 / 1201}
    assert csp._commensurate_scaling(s, fr, min_sites=20) is None


def test_doping_gives_exact_composition_on_assigned_sublattices(csp):
    b = base("Cs4PbBr6.cif")
    target = "Tl16Cd3NiF24"
    cands = doped(csp, b, target, {"Tl": "Cs", "Cd": "Pb", "Ni": "Pb", "F": "Br"})
    assert cands
    for c in cands:
        out = c["structure"]
        assert out.composition.reduced_composition == Composition(target).reduced_composition
        occ = occupancy(b, out)
        assert set(occ) == {("Cs", "Tl"), ("Pb", "Cd"), ("Pb", "Ni"), ("Br", "F")}
        assert occ[("Pb", "Cd")] == 3 * occ[("Pb", "Ni")]


# --- split site_map ------------------------------------------------------------------------

def test_split_site_map_places_element_on_both_sublattices(csp):
    b = base("Cs3Sb2I9.cif")
    target = "Tl6ScTe3Cl16Te2"  # Te: 3 on B (Sb), 2 on X (I) per formula unit
    sm = {"Tl": "Cs", "Sc": "Sb", "Te": {"Sb": 3, "I": 2}, "Cl": "I"}
    cands = doped(csp, b, target, sm)
    assert cands
    for c in cands:
        out = c["structure"]
        assert out.composition.reduced_composition == Composition(target).reduced_composition
        occ = occupancy(b, out)
        assert occ[("Sb", "Te")] * 2 == occ[("I", "Te")] * 3
        assert occ[("Sb", "Sc")] == occ[("Sb", "Te")] // 3
        assert {h for h, e in occ if e == "Tl"} == {"Cs"}


def test_split_site_map_skips_transmutation(csp):
    """Same element count as the base would normally route to transmutation, which cannot split."""
    b = base("Sr2TiO4.cif")
    target = "Tl8FeTl3Cl16"  # Tl on A (8) and B (3): 3 elements, like Sr2TiO4
    sm = {"Tl": {"Sr": 8, "Ti": 3}, "Fe": "Ti", "Cl": "O"}
    assert csp._transmute_structure(b, Composition(target), site_map=sm) is None
    cands = csp.generate(target, top_k=2, manual_base_struct=b["structure"],
                         manual_base_id="Sr2TiO4", site_map=sm)
    assert cands
    for c in cands:
        assert c["structure"].composition.reduced_composition == Composition(target).reduced_composition


# --- farthest-point sampling -----------------------------------------------------------------

def _reference_fps(dist, candidates, count):
    """The original O(N*K^2) maximin loop the vectorized version replaced (first pick: lowest index)."""
    cand = list(candidates)
    placed = []
    for _ in range(count):
        if not placed:
            chosen = cand[0]
        else:
            best, best_d = cand[0], -1
            for i in cand:
                d = min(dist[i][p] for p in placed)
                if d > best_d:
                    best, best_d = i, d
            chosen = best
        placed.append(chosen)
        cand.remove(chosen)
    return placed


def test_vectorized_fps_matches_reference(csp, monkeypatch):
    monkeypatch.setattr(random, "choice", lambda seq: seq[0])
    b = base("Cs3Sb2I9.cif")
    out = csp._generate_doped_structure(b, list(b["structure"].composition.elements),
                                        Composition("Cs3SbBiI9"), min_atoms=60, top_k=1,
                                        site_map={"Bi": "Sb"})[0]["structure"]
    # The CIF is oxidation-decorated (Sb3+), so element Sb is itself a substitution task on the
    # Sb3+ sublattice and is placed by FPS before Bi, which takes the remaining sites.
    hosts = host_of_each_site(b, out)
    placed = sorted(i for i, s in enumerate(out) if s.specie.symbol == "Sb")
    sb_sites = [i for i, h in enumerate(hosts) if h == "Sb"]
    assert placed == sorted(_reference_fps(out.distance_matrix, sb_sites, len(placed)))
