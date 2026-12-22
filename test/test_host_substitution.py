"""Tests for host-first substitution (Strategy H) and the notation rules around it.

Each library is a small in-memory dict built to reproduce a failure seen on LeMat-Bulk
before the host rule (see the HOST_* block in protocsp/core.py): a dopant's compound
winning the parent choice (SnTiO3 for Pb0.95Sn0.05TiO3, LaSrO3 for La0.5Sr0.5MnO3),
foreign chemistry winning transmutation (Cs3CuTeS9 for Cs3SbBiI9), and so on.
"""
import os

import numpy as np
import pytest
from pymatgen.core import Composition, Lattice, Structure

from protocsp.core import ProtoCSP

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def entry(struct, entry_id, energy):
    return {"structure": struct, "id": entry_id, "energy_per_atom": energy,
            "reduced_formula": struct.composition.reduced_formula, "nsites": len(struct)}


def library(*entries):
    lib = {}
    for e in entries:
        lib.setdefault(e["structure"].composition.anonymized_formula, []).append(e)
    return lib


def perovskite(a_el, b_el, x_el, a=3.9):
    return Structure(Lattice.cubic(a), [a_el, b_el, x_el, x_el, x_el],
                     [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])


def antifluorite(cation, anion, a=6.35):
    conv = Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), [anion, cation],
                                     [[0, 0, 0], [0.25, 0.25, 0.25]])
    return conv.get_primitive_structure()


def rocksalt(a_el, b_el, a=6.4):
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), [a_el, b_el],
                                     [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()


def element(symbol, spacegroup="Im-3m", a=2.87):
    return Structure.from_spacegroup(spacegroup, Lattice.cubic(a), [symbol], [[0, 0, 0]])


def relabel(struct, mapping_by_index):
    s = struct.copy()
    for i, sp in mapping_by_index.items():
        s.replace(i, sp, s[i].frac_coords)
    return s


def same(formula, expected):
    """Formula strings differ in element order between sources (TiPbO3 vs PbTiO3)."""
    return Composition(formula).reduced_composition == Composition(expected).reduced_composition


def min_distance_to(struct, index, symbol):
    return min(n.nn_distance for n in struct.get_neighbors(struct[index], 4.0) if n.specie.symbol == symbol)


# --------------------------------------------------------------------------------------
# Fractional notation: the host compound is found and substituted
# --------------------------------------------------------------------------------------

def test_doped_perovskite_uses_majority_host_and_a_site():
    # SnTiO3 has the lower energy and shares every element: before the rule it won.
    lib = library(entry(perovskite("Pb", "Ti", "O"), "pto", -5.0),
                  entry(perovskite("Sn", "Ti", "O"), "sto", -6.0))
    cands = ProtoCSP(lib, check_symmetry=False).generate("Pb0.95Sn0.05TiO3", top_k=2)
    assert cands
    for c in cands:
        assert c["method_family"] == "host_substitution"
        assert same(c["parent_formula"], "PbTiO3")
        assert c["host_plan"]["site_map"] == {"Sn": "Pb"}
        assert c["fidelity"]["composition_exact"]
    s = cands[0]["structure"]
    assert len(s) == 100  # smallest cell holding one Sn on 20 A sites
    sn = [i for i, site in enumerate(s) if site.specie.symbol == "Sn"]
    pb = [i for i, site in enumerate(s) if site.specie.symbol == "Pb"]
    ti = [i for i, site in enumerate(s) if site.specie.symbol == "Ti"]
    # Sn sits where Pb sits (12-fold A site, long A-O bond), not on the Ti site.
    assert min_distance_to(s, sn[0], "O") == pytest.approx(min_distance_to(s, pb[0], "O"), rel=0.02)
    assert min_distance_to(s, sn[0], "O") > 1.2 * min_distance_to(s, ti[0], "O")


def test_element_order_does_not_change_unequal_amounts():
    lib = library(entry(perovskite("Pb", "Ti", "O"), "pto", -5.0),
                  entry(perovskite("Sn", "Ti", "O"), "sto", -6.0))
    a = ProtoCSP(lib, check_symmetry=False).generate("Pb0.95Sn0.05TiO3", top_k=1)[0]
    b = ProtoCSP(lib, check_symmetry=False).generate("Sn0.05Pb0.95TiO3", top_k=1)[0]
    assert same(a["parent_formula"], "PbTiO3") and same(b["parent_formula"], "PbTiO3")
    assert a["host_plan"]["site_map"] == b["host_plan"]["site_map"] == {"Sn": "Pb"}


def test_equal_amounts_follow_written_order_in_smallest_cell():
    # LaSrO3 (no Mn site) has the lowest energy and was the rank-1 parent before.
    lib = library(entry(perovskite("La", "Mn", "O"), "lmo", -6.0),
                  entry(perovskite("Sr", "Mn", "O"), "smo", -6.0),
                  entry(perovskite("La", "Sr", "O"), "lso", -7.0))
    first = ProtoCSP(lib, check_symmetry=False).generate("La0.5Sr0.5MnO3", top_k=2)
    assert [same(c["parent_formula"], f) for c, f in zip(first, ["LaMnO3", "SrMnO3"])] == [True, True]
    assert len(first[0]["structure"]) == 10  # doubled cell, one La replaced by Sr
    assert first[0]["fidelity"]["composition_exact"]
    swapped = ProtoCSP(lib, check_symmetry=False).generate("Sr0.5La0.5MnO3", top_k=1)
    assert same(swapped[0]["parent_formula"], "SrMnO3")


def test_explicit_min_atoms_is_respected():
    lib = library(entry(perovskite("La", "Mn", "O"), "lmo", -6.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("La0.5Sr0.5MnO3", top_k=1, min_atoms=40)[0]
    assert len(c["structure"]) >= 40
    assert c["fidelity"]["composition_exact"]


def test_non_equiatomic_host_mg2si():
    # The old doping fallback only searched equiatomic classes and built this from Mg.
    lib = library(entry(antifluorite("Mg", "Si"), "mg2si", -3.0), entry(element("Mg"), "mg", -1.5))
    c = ProtoCSP(lib, check_symmetry=False).generate("Mg2Si0.95Bi0.05", top_k=1)[0]
    assert c["method_family"] == "host_substitution"
    assert same(c["parent_formula"], "Mg2Si")
    assert c["host_plan"]["site_map"] == {"Bi": "Si"}
    assert c["fidelity"]["composition_exact"]


@pytest.mark.parametrize("formula, expected", [
    ("Zr0.5Hf0.5NiSn0.98Sb0.02", {"Hf": "Zr", "Sb": "Sn"}),
    ("CoSb2.9Te0.1", {"Te": "Sb"}),
    ("In0.005Pb0.995Te0.998I0.002", {"In": "Pb", "I": "Te"}),
    ("Bi0.5Sb1.5Te3", {"Bi": "Sb"}),
    ("Bi2Te2.7Se0.3", {"Se": "Te"}),
    ("Ge0.55Pb0.45Te0.5Se0.5", {"Pb": "Ge", "Se": "Te"}),
    ("Na0.02Pb0.98Te", {"Na": "Pb"}),
    ("Ag0.97CuSe", {}),
])
def test_best_site_plan(formula, expected):
    csp = ProtoCSP({}, check_symmetry=False)
    plans = csp._host_plans(Composition(formula), csp._written_element_order(formula))
    assert plans and plans[0]["site_map"] == expected


def test_two_phase_nominal_composition_has_no_host_reading():
    # Cu2.5Sn0.5Sb0.5Se3.5 = Cu2SnSe3 + Cu3SbSe4: Cu2.5 and Se3.5 are half-filled sites.
    csp = ProtoCSP({}, check_symmetry=False)
    f = "Cu2.5Sn0.5Sb0.5Se3.5"
    assert csp._host_plans(Composition(f), csp._written_element_order(f)) == []


# --------------------------------------------------------------------------------------
# Vacancies and excess from the written deficit
# --------------------------------------------------------------------------------------

def test_site_deficit_becomes_vacancies():
    lib = library(entry(antifluorite("Cu", "Se", a=5.76), "cu2se", -3.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Cu1.98Se", top_k=1)[0]
    assert c["method_family"] == "host_substitution"
    assert c["host_plan"]["vacancies_placed"] == {"Cu": 1}
    assert c["structure"].composition.fractional_composition.almost_equals(
        Composition("Cu1.98Se").fractional_composition)
    assert len(c["structure"]) == 149  # 50 formula units, one Cu removed
    assert "host_site_vacancies" in c["warnings"]


def test_vacancy_count_is_whole_on_a_larger_parent_cell():
    # Conventional 12-atom Cu2Se: 15 sites would leave 0.2 Cu per formula unit unplaceable;
    # the cell must be a common multiple: 60 sites = 20 formula units, 4 vacancies (Cu36Se20).
    conv = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.76), ["Se", "Cu"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    lib = library(entry(conv, "cu2se", -3.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Cu1.8Se", top_k=1)[0]
    assert c["host_plan"]["vacancies_placed"] == {"Cu": 4}
    assert len(c["structure"]) == 56
    assert c["structure"].composition.fractional_composition.almost_equals(Composition("Cu1.8Se").fractional_composition)


def test_filler_on_whole_sites_is_interstitial():
    skutterudite = Structure.from_spacegroup("Im-3", Lattice.cubic(9.04), ["Co", "Sb"],
                                             [[0.25, 0.25, 0.25], [0, 0.335, 0.158]])
    lib = library(entry(skutterudite, "cosb3", -4.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Yb0.2Co4Sb12", top_k=1)[0]
    assert c["method_family"] == "host_substitution"
    assert same(c["parent_formula"], "CoSb3")
    assert c["host_plan"]["site_map"] == {}
    assert c["host_plan"]["interstitials_per_formula_unit"] == {"Yb": pytest.approx(0.2)}
    comp = c["structure"].composition
    assert comp["Co"] * 3 == comp["Sb"]  # no Co or Sb site was given to Yb
    assert comp.fractional_composition.almost_equals(Composition("Yb0.2Co4Sb12").fractional_composition)


def test_substituted_and_added_dopants_differ():
    csp = ProtoCSP({}, check_symmetry=False)
    sub = csp._host_plans(Composition("Na0.02Pb0.98Te"), csp._written_element_order("Na0.02Pb0.98Te"))[0]
    add = csp._host_plans(Composition("Na0.02PbTe"), csp._written_element_order("Na0.02PbTe"))[0]
    assert sub["site_map"] == {"Na": "Pb"} and not sub["interstitials"]
    assert add["site_map"] == {} and add["interstitials"] == {"Na": pytest.approx(0.02)}


def test_site_excess_is_flagged_not_modelled():
    lib = library(entry(antifluorite("Cu", "Se", a=5.76), "cu2se", -3.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Cu2.04Se", top_k=1)[0]
    assert c["method_family"] == "host_substitution"
    assert c["host_plan"]["excess_per_formula_unit"] == {"Cu": pytest.approx(0.04)}
    assert "host_site_excess_possible_interstitials" in c["warnings"]


# --------------------------------------------------------------------------------------
# Notation: whole numbers are compounds, normalized fractions are alloys
# --------------------------------------------------------------------------------------

def test_whole_number_formula_keeps_transmutation_with_charge_check():
    base = Structure.from_file(os.path.join(FIXTURES, "Cs3Sb2I9.cif"))
    sb = [i for i, s in enumerate(base) if s.specie.symbol == "Sb"]
    half = len(sb) // 2
    # Shares Cs with the target (old similarity winner) but no charge-balanced reading.
    cs3cutes9 = relabel(base, {**{i: "Cu" for i in sb[:half]}, **{i: "Te" for i in sb[half:]},
                               **{i: "S" for i, s in enumerate(base) if s.specie.symbol == "I"}})
    # No element in common, but the same charge pattern: A+ (B3+)(C3+) X-.
    rb3ingabr9 = relabel(base, {**{i: "In" for i in sb[:half]}, **{i: "Ga" for i in sb[half:]},
                                **{i: "Br" for i, s in enumerate(base) if s.specie.symbol == "I"},
                                **{i: "Rb" for i, s in enumerate(base) if s.specie.symbol == "Cs"}})
    lib = library(entry(base, "cs3sb2i9", -3.0), entry(cs3cutes9, "cs3cutes9", -4.0),
                  entry(rb3ingabr9, "rb3ingabr9", -3.0))
    cands = ProtoCSP(lib, check_symmetry=False).generate("Cs3SbBiI9", top_k=2)
    assert cands
    assert all(c["method_family"] != "host_substitution" for c in cands)
    assert cands[0]["method_family"] == "transmutation"
    assert same(cands[0]["parent_formula"], "Rb3InGaBr9")
    assert not any(w.startswith("transmutation_charge") for w in cands[0]["warnings"])
    # With only the charge-inconsistent parent available it is still used, but flagged.
    only_bad = ProtoCSP(library(entry(cs3cutes9, "cs3cutes9", -4.0)), check_symmetry=False).generate("Cs3SbBiI9", top_k=1)
    assert only_bad[0]["method_family"] == "transmutation"
    assert {"transmutation_charge_mismatch", "transmutation_charge_unverified"} & set(only_bad[0]["warnings"])


def test_oxidation_compatibility():
    csp = ProtoCSP({}, check_symmetry=False)
    assert csp._oxidation_compatible("Cu2ZnSnSe4", Composition("Cu2ZnSnS4")) is True
    assert csp._oxidation_compatible("Rb3InGaBr9", Composition("Cs3SbBiI9")) is True
    assert csp._oxidation_compatible("Cs3CuTeS9", Composition("Cs3SbBiI9")) is not True


def test_normalized_compound_formula_is_read_as_alloy():
    # Bi0.4Te0.6 is not Bi2Te3: a Bi2Te3 sample is written Bi2Te3.
    bi2te3 = Structure(Lattice.hexagonal(4.38, 30.5), ["Bi", "Bi", "Te", "Te", "Te"],
                       [[0, 0, 0.4], [0, 0, 0.6], [0, 0, 0], [0, 0, 0.21], [0, 0, 0.79]])
    lib = library(entry(bi2te3, "bi2te3", -4.0), entry(rocksalt("Bi", "Te"), "bite", -3.9),
                  entry(element("Te"), "te", -3.0), entry(element("Bi"), "bi", -3.0))
    cands = ProtoCSP(lib, check_symmetry=False).generate("Bi0.4Te0.6", top_k=1)
    assert cands
    assert cands[0]["method_family"] not in ("exact_database_match", "host_substitution")
    assert "no_host_compound_reading" in cands[0]["warnings"]
    exact = ProtoCSP(lib, check_symmetry=False).generate("Bi2Te3", top_k=1)
    assert exact[0]["method_family"] == "exact_database_match"


def test_normalized_alloy_uses_majority_element():
    si = Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]])
    ge = Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.66), ["Ge"], [[0, 0, 0]])
    lib = library(entry(si, "si", -5.4), entry(ge, "ge", -4.5))
    c = ProtoCSP(lib, check_symmetry=False).generate("Si0.8Ge0.2", top_k=1)[0]
    assert c["method_family"] == "host_substitution"
    assert c["parent_formula"] == "Si"
    assert c["structure"].composition.get_atomic_fraction("Ge") == pytest.approx(0.2)


@pytest.mark.parametrize("steel", ["Fe0.8C0.1Mn0.05Cr0.03Ni0.02", "Fe0.75C0.15Si0.05Mn0.03Cr0.02",
                                   "Fe0.7C0.2Mn0.05Ni0.03Mo0.02"])
def test_steels_keep_iron_base(steel):
    # C cannot share the metal site, so there is no host compound; the Fe-based doping
    # path (C interstitial) runs as before, with a note saying so.
    lib = library(entry(element("Fe"), "fe", -8.0))
    cands = ProtoCSP(lib, check_symmetry=False).generate(steel, top_k=1)
    assert cands
    assert cands[0]["method_family"] != "host_substitution"
    assert cands[0]["parent_formula"] == "Fe"
    assert "no_host_compound_reading" in cands[0]["warnings"]
