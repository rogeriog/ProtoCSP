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


def test_site_excess_is_inserted_as_interstitials():
    # Cu2.04Se: the Cu site keeps its whole number (Cu2Se) and the 0.04 Cu excess goes
    # into voids; before, the doping step made Cu antisites on the Se sublattice.
    lib = library(entry(antifluorite("Cu", "Se", a=5.76), "cu2se", -3.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Cu2.04Se", top_k=1)[0]
    assert c["method_family"] == "host_substitution"
    assert c["host_plan"]["excess_per_formula_unit"] == {"Cu": pytest.approx(0.04)}
    assert c["host_plan"]["excess_inserted"] == {"Cu": 1}
    assert "host_site_interstitials" in c["warnings"]
    comp = c["structure"].composition
    assert comp.fractional_composition.almost_equals(Composition("Cu2.04Se").fractional_composition)
    assert comp["Se"] == 25 and len(c["structure"]) == 76  # 25 formula units + 1 Cu


def test_filler_written_above_half_with_substituted_anion_site():
    # Tl0.7Co4Sn0.75Sb11.25: CoSb3 with Sn on Sb and Tl in the cages. Before, Tl0.7 rounded
    # to a site of its own (no host) and Co4 was merged onto Sb (elemental Sb parent).
    # (A plan with Tl also on Sb ranks earlier but needs Co4Sb13, which does not exist.)
    skutterudite = Structure.from_spacegroup("Im-3", Lattice.cubic(9.04), ["Co", "Sb"],
                                             [[0.25, 0.25, 0.25], [0, 0.335, 0.158]])
    lib = library(entry(skutterudite, "cosb3", -4.0), entry(element("Sb", "Im-3m", 3.3), "sb", 0.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Tl0.7Co4Sn0.75Sb11.25", top_k=1)[0]
    assert c["method_family"] == "host_substitution" and same(c["parent_formula"], "CoSb3")
    assert c["host_plan"]["site_map"] == {"Sn": "Sb"}
    assert c["host_plan"]["interstitials_per_formula_unit"] == {"Tl": pytest.approx(0.7)}
    comp = c["structure"].composition
    assert comp.fractional_composition.almost_equals(Composition("Tl0.7Co4Sn0.75Sb11.25").fractional_composition)
    assert len(c["structure"]) <= 1000


def test_major_constituent_is_not_merged_and_site_excess_is_added():
    # Mg3.5Gd0.03Sb2 (Mg-rich Mg3Sb2): Sb2 keeps its own sites (before: merged onto Mg,
    # an elemental Mg host with 36 % Sb); the Mg site keeps Mg3 and 0.53 Mg is added.
    csp = ProtoCSP({}, check_symmetry=False)
    q = "Mg3.5Gd0.03Sb2"
    plans = csp._host_plans(Composition(q), csp._written_element_order(q))
    assert all("Sb" not in p["site_map"] for p in plans)
    best = plans[0]
    assert best["site_map"] == {"Gd": "Mg"}
    assert best["host_key"] == (("Mg", 3), ("Sb", 2))
    assert best["excess"] == {"Mg": pytest.approx(0.53)}


@pytest.mark.parametrize("formula, host", [
    ("Cu1.02Fe0.98S2", (("Cu", 1), ("Fe", 1), ("S", 2))),
    ("Bi2Te1.95Se1.05", (("Bi", 2), ("Se", 1), ("Te", 2))),
    ("Tl8.95Bi1.05Te6", (("Bi", 1), ("Te", 6), ("Tl", 9))),
    ("Cu2.025Cd0.975SnSe4", (("Cd", 1), ("Cu", 2), ("Se", 4), ("Sn", 1))),
])
def test_compensating_off_stoichiometry_keeps_the_compound(formula, host):
    # Excess on one site and deficit on another exchange (antisites); these regressed to
    # CuS, Bi2Te3, Tl5Te3... when excess was always read as added atoms.
    csp = ProtoCSP({}, check_symmetry=False)
    best = csp._host_plans(Composition(formula), csp._written_element_order(formula))[0]
    assert best["host_key"] == host
    assert not best["vacancies"] and not best["excess"]


def test_whole_number_dopant_can_complete_a_site():
    # Cu10.5Ni0.5Zn1Sb4S13: Zn1 completes the tetrahedrite Cu12 site (the first-ranked
    # Cu11ZnSb4S13 reading has no database host and is skipped by the lookup).
    csp = ProtoCSP({}, check_symmetry=False)
    q = "Cu10.5Ni0.5Zn1Sb4S13"
    plans = csp._host_plans(Composition(q), csp._written_element_order(q))
    assert any(p["host_key"] == (("Cu", 12), ("S", 13), ("Sb", 4)) and p["site_map"] == {"Ni": "Cu", "Zn": "Cu"}
               for p in plans)


def test_compensating_off_stoichiometry_builds_exact_antisites():
    s = Structure.from_spacegroup("I-42d", Lattice.tetragonal(5.29, 10.42), ["Cu", "Fe", "S"],
                                  [[0, 0, 0], [0, 0, 0.5], [0.257, 0.25, 0.125]])
    lib = library(entry(s, "cufes2", -1.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Cu1.02Fe0.98S2", top_k=1)[0]
    assert same(c["parent_formula"], "CuFeS2")
    assert c["fidelity"]["composition_exact"] is True


def test_mg_rich_mg3sb2_builds_mg3sb2_with_mg_interstitials():
    mg3sb2 = Structure(Lattice.hexagonal(4.57, 7.23), ["Mg", "Mg", "Mg", "Sb", "Sb"],
                       [[0, 0, 0], [1 / 3, 2 / 3, 0.63], [2 / 3, 1 / 3, 0.37],
                        [1 / 3, 2 / 3, 0.23], [2 / 3, 1 / 3, 0.77]])
    lib = library(entry(mg3sb2, "mg3sb2", -1.0), entry(element("Mg", "Im-3m", 3.5), "mg", 0.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Mg3.5Sb2", top_k=1)[0]
    assert c["method_family"] == "host_substitution" and same(c["parent_formula"], "Mg3Sb2")
    comp = c["structure"].composition
    assert comp.fractional_composition.almost_equals(Composition("Mg3.5Sb2").fractional_composition)
    assert "host_site_interstitials" in c["warnings"]


def test_dilute_dopant_is_raised_not_dropped_within_atom_limit():
    # Mg2Si0.999Bi0.001 needs 3000 atoms for one Bi: within the 1000-atom limit the Bi is
    # kept as one atom (raised) instead of vanishing from a >1000-atom cell.
    lib = library(entry(antifluorite("Mg", "Si"), "mg2si", -0.5))
    c = ProtoCSP(lib, check_symmetry=False).generate("Mg2Si0.999Bi0.001", top_k=1)[0]
    assert c["method_family"] == "host_substitution"
    s = c["structure"]
    assert len(s) <= 1000 and s.composition["Bi"] == 1
    assert "dopant_concentration_raised" in c["warnings"]
    assert c["raised_concentrations"]["Bi"]["generated"] > c["raised_concentrations"]["Bi"]["target"]


def test_no_exact_cell_gives_closest_composition_not_a_tiny_cell():
    # Pb1.006S0.6Se0.4: exact needs 5030 atoms. Before, the fallback built 8 atoms (L1 0.10).
    lib = library(entry(rocksalt("Pb", "S", 5.94), "pbs", -4.0))
    c = ProtoCSP(lib, check_symmetry=False).generate("Pb1.006S0.6Se0.4", top_k=1)[0]
    assert len(c["structure"]) <= 1000
    assert c["fidelity"]["composition_l1_mismatch"] < 0.005


def test_atom_limit_is_enforced_and_can_be_raised():
    lib = library(entry(antifluorite("Mg", "Si"), "mg2si", -0.5))
    csp = ProtoCSP(lib, check_symmetry=False)
    assert len(csp.generate("Mg2Si0.9995Bi0.0005", top_k=1)[0]["structure"]) <= 1000
    csp.MAX_ATOMS = 6000
    s = csp.generate("Mg2Si0.9995Bi0.0005", top_k=1)[0]["structure"]
    assert len(s) == 6000 and s.composition["Bi"] == 1  # exact when the user allows it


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


@pytest.mark.parametrize("formula, host", [
    ("Mg3.07Sb1.5Bi0.47Se0.03", "Mg"), ("Yb13.43Ce0.44Mn1.07Sb11.07", "Yb"), ("Ba7.97Ga15.95Sn30.05", "Sn"),
])
def test_major_constituent_does_not_collapse_into_an_elemental_host(formula, host):
    # Sb1.5 on Mg3.07, Sb11.07 on Yb13.43, Ba8 on Sn30: a major constituent far in
    # electronegativity must not be merged into another element's site.
    csp = ProtoCSP({}, check_symmetry=False)
    for p in csp._host_plans(Composition(formula), csp._written_element_order(formula)):
        assert p["host_key"] != ((host, 1),)


@pytest.mark.parametrize("formula, site_map", [
    ("La0.5Sr0.5MnO3", {"Sr": "La"}), ("Zr0.5Hf0.5NiSn", {"Hf": "Zr"}), ("Ge0.55Pb0.45Te", {"Pb": "Ge"}),
    ("Mg2Si0.4Sn0.6", {"Si": "Sn"}),
])
def test_close_major_constituents_still_share_a_site(formula, site_map):
    csp = ProtoCSP({}, check_symmetry=False)
    assert csp._host_plans(Composition(formula), csp._written_element_order(formula))[0]["site_map"] == site_map


def test_fluorine_substitutes_oxygen_and_tiny_vacancy_is_kept():
    # F on O is a substitution even though F is small (before: put into voids, L1 0.0125).
    # A 0.0005 A-site deficit is part of the target: at least one vacancy is placed, in a
    # cell near the atom limit, and flagged as raised.
    lib = library(entry(perovskite("Sr", "Ti", "O"), "sto", -5.0))
    csp = ProtoCSP(lib, check_symmetry=False)
    c = csp.generate("SrTiO2.9F0.1", top_k=1)[0]
    assert c["host_plan"]["site_map"] == {"F": "O"}
    assert c["fidelity"]["composition_exact"] is True
    d = csp.generate("Sr0.999La0.0005TiO3", top_k=1)[0]
    assert d["host_plan"]["vacancies_placed"] == {"Sr": 1}
    assert "dopant_concentration_raised" in d["warnings"] and "vacancy_Sr" in d["raised_concentrations"]
    assert len(d["structure"]) > 400 and d["structure"].composition["La"] >= 1
