#!/usr/bin/env python3
"""
ProtoCSP: A tool for generating structural guesses by substituting chemical species into crystal frameworks.

This module implements the ProtoCSP class that handles complex stoichiometries,
element mapping, and physical validity checks for crystal structure prediction.
Updated to handle:
1. Complex multi-site solid solutions (e.g. La0.5Ca0.5Mn0.8Fe0.2O3) via Generalized Bucket Filling.
2. Interstitial alloys (e.g. Steel) via Atomic Radius checks and Monte Carlo insertion.
"""

import os
import sys
import re
import math
import random
import itertools
from fractions import Fraction
import time
import string
from typing import Dict, List, Any, Optional, Tuple, Union
import polars as pl
import numpy as np
from collections import defaultdict
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer # Ensure this is imported
try:
    from pymatgen.core import Structure, Composition, Element
    from pymatgen.transformations.advanced_transformations import EnumerateStructureTransformation
    from pymatgen.analysis.local_env import CrystalNN
except ImportError:
    print("Error: 'pymatgen' library not found. Please run 'pip install pymatgen'")
    sys.exit(1)

try:
    from .partition import ensure_partitioned, data_file_for
except ImportError:
    from partition import ensure_partitioned, data_file_for

# Increase CSV field size limit


# enumlib (enum.x) safeguards. Exhaustive ordering enumeration invokes external
# Fortran binaries that can hang indefinitely on large configuration spaces and
# write one file per symmetrically distinct structure; if the process is killed
# mid-run the scratch directory is never cleaned up, which is how enumlib ends up
# leaving millions of files behind. Every invocation therefore carries a timeout
# (minutes), and implicit/default paths additionally cap the raw configuration
# count (before symmetry reduction) and skip enumeration entirely beyond it.
ENUMLIB_TIMEOUT_MINUTES = 2.0            # grouping ordering: implicit, high-throughput default path
ENUMLIB_SYMMETRIZE_TIMEOUT_MINUTES = 5.0  # --symmetrize doping: explicit opt-in, larger budget acceptable
ENUMLIB_GROUPING_MAX_RAW_CONFIGS = 20_000

# SQS supercell floor. Quasirandom ordering is meaningless when a minority species
# has fewer than two atoms on its sublattice (there is nothing to optimize), and
# small low-symmetry cells can make sqsgenerator return empty result packs outright.
# In sqs mode the lattice-site target is therefore raised until the rarest lattice
# species reaches at least this many atoms. No absolute size floor is imposed:
# small cells that sqsgenerator handles fine stay small and cheap.
SQS_MINORITY_ATOM_TARGET = 2

# ---------------------------------------------------------------------------
# LeMat curation (``lemat_curation``; on by default when the index has the
# LeMat-Bulk schema, off for user libraries).
#
# Why it exists. Without curation, every database entry of the same reduced
# formula is ordered by its raw DFT ``energy / nsites``: the exact-match strategy
# returns the lowest first, and _rank_prototypes_by_similarity uses it as the
# tie-breaker that picks the parent structure for doped/substituted targets.
# LeMat-Bulk merges Materials Project, OQMD and Alexandria, and its
# "unique" subsets keep one representative per structure across those sources.
# Even entries labelled ``functional == "pbe"`` and ``cross_compatibility == True``
# are not energy-comparable across sources. A smoke test on 20 textbook
# thermoelectrics (LeMat unique_pbe, Dec 2026) found:
#   * Raw energies carry per-source offsets from different pseudopotentials: the
#     lowest elemental Zr entry is -6.73 eV/atom in MP but -8.50/-8.55 in
#     Alexandria/OQMD. ZrNiSn and TiNiSn therefore picked Alexandria Pnma/P6_3mc
#     entries 0.6-0.7 eV/atom "below" the half-Heusler ground state.
#   * Cells with vacuum are common and often the MAJORITY of a formula's entries
#     (43 of 69 Bi2Te3 entries are Alexandria 'agm2000...' cells at ~124 A^3/atom
#     vs. ~35 for the bulk; similar for PbTe, Sb2Te3, Cu2Se), all with
#     dimension_types [1, 1, 1]. Some carried the lowest energy of their formula
#     (Bi2Te3 -> mp-1182783, 71.7 A^3/atom, 3.7 g/cm^3 against ~7.7).
#   * Isolated broken entries: Sb2Te3 mp-1079094 has a formation energy of
#     -1.17 eV/atom against -0.19 for the best entry of any other source.
# Curation applies, per reduced formula: (1) a volume-per-atom filter against
# vacuum cells, (2) formation energies referenced to each source's own
# elemental entries, which cancels the per-source offsets, and (3) removal of
# entries whose formation energy is implausibly far below every other source.
# Entries are then ranked by that formation energy. Each step is documented
# where it is implemented. A symmetry-preference tie-break was tried and
# rejected: it turned the correct distorted ground states of SnSe (Pnma) and
# CaMnO3 (Pnma) into rocksalt/cubic and picked CsCl-type SnTe.
# User-supplied libraries are typically single-source and self-consistent, so
# the flag defaults to off there.
# ---------------------------------------------------------------------------
# Entries whose volume per atom exceeds this factor times the SMALLEST volume per
# atom of their reduced formula are dropped. The reference is the densest entry,
# not the median, because vacuum cells often outnumber bulk entries and would drag
# a median up to their own volume. Vacuum only ever inflates the cell, so the
# densest entry is a bulk structure; genuine polymorphs of one composition rarely
# differ by more than ~20-30% in volume per atom (open frameworks such as
# clathrates stay inside 1.5x of dense phases), whereas the artefacts sit at 2-4x.
LEMAT_VOLUME_RATIO_MAX = 1.5
# With a single entry there is nothing to compare against: the filter is skipped.
LEMAT_VOLUME_MIN_GROUP = 2
# An entry whose source-referenced formation energy is more than this (eV/atom)
# below the best formation energy that ANY OTHER source reports for the same
# formula is dropped. After referencing, sources agree on low-energy polymorphs to
# within a few tens of meV/atom (ZrNiSn half-Heusler: MP -0.553 vs OQMD -0.550),
# and because "unique" subsets deduplicate structures, a legitimate gap between
# one source's ground state and the best leftover polymorph of another source is
# typically ~0.1-0.2 eV/atom (CoSb3: 0.19). A 0.5 eV/atom margin keeps those and
# removes entries like Sb2Te3 mp-1079094 (0.98 eV/atom below the next source).
LEMAT_CROSS_SOURCE_HF_MAX_GAP = 0.5
# Column names that only the LeMat-Bulk schema carries; their presence switches
# lemat_curation on when the flag is left at its default (None = auto).
LEMAT_SCHEMA_MARKERS = ("immutable_id", "cross_compatibility", "lattice_vectors")

# --- Host-first substitution (see ProtoCSP._host_plans / _attempt_host_substitution) ---
# Why: a doped or alloyed composition such as Pb0.95Sn0.05TiO3 or La0.5Sr0.5MnO3 is a
# known compound (PbTiO3, LaMnO3) with some sites substituted. Before this rule, none
# of the strategies looked for that compound:
#   - the formula's own anonymous class (A0.05B0.95CD3) matches nothing;
#   - generalized grouping only runs when the written amounts sum to ~2,3,4,5,7 and
#     ranked parents by element overlap, not amount, so the 5 % Sn made SnTiO3 the
#     parent of Pb0.95Sn0.05TiO3 and LaSrO3 (no Mn) the parent of La0.5Sr0.5MnO3;
#   - the doping fallback only searched equiatomic classes (A, AB, ABC...), so
#     non-1:1 hosts (Mg2Si, SrTiO3) were never seen and the same compositions were
#     built from solid O or elemental Mg.
# The notation is taken as the author's statement of what the material is:
#   - Only formulas with at least one fractional amount take this route. A formula
#     written with whole numbers (Cs3SbBiI9, Cu2ZnSnS4) names a stoichiometric
#     compound, possibly ordered, and keeps exact match -> transmutation: reading
#     Cu2ZnSnS4 as "CuSnS2 with Zn on Sn" would be wrong (Zn2+/Sn4+ order in kesterite).
#   - Amounts are never rescaled. Fractional elements share sites with partners so
#     that each site adds up to a whole number at the written scale (Pb0.95+Sn0.05=1
#     -> PbTiO3). A formula normalized to 1 (Si0.8Ge0.2, Bi0.4Te0.6) is an alloy: it
#     only finds a host when the merged sites are whole at that scale (Si), otherwise
#     it keeps the previous strategies (Bi0.4Te0.6 is doped BiTe, not Bi2Te3; a
#     compound meant as Bi2Te3 is written Bi2Te3).
#
# Largest relative deficit of a merged site's written total below its whole number,
# (n - total) / n, placed as vacancies (Cu1.98Se: 1 %; digenite Cu1.8Se: 10 %). 10 %
# also rejects half-filled readings such as Cu2.5 -> Cu3 (17 %) in Cu2.5Sn0.5Sb0.5Se3.5,
# which is half Cu2SnSe3 + half Cu3SbSe4 and has no single host.
HOST_MAX_SITE_DEVIATION = 0.10
# Atoms written on top of a host are additions (interstitials): an element that has no
# site of its own (the Tl0.7 filler of Tl0.7Co4Sn0.75Sb11.25 = CoSb3 + Tl) and the amount
# of a site above its whole number (Mg3.5Sb2 = Mg3Sb2 + 0.5 Mg, the usual Mg-rich
# synthesis; Cu2.04Se). Their total may be at most this fraction of the host atoms.
# Why 15 %: the Mg-rich Mg3Sb2 compositions in sysTEm (Mg3.5 plus 0.03 Gd on Mg: 10.6 %)
# fit, while Cu2.5Sn0.5Sb0.5Se3.5 read as Cu2SnSe3 + 0.5 Cu + 0.5 Se (16.7 %), a
# two-phase nominal composition, does not. Before this rule excess on a site was turned
# into antisites by the doping step and a filler written >= 0.5 (rounding to a site of
# its own) found no host at all, so these formulas fell back to elemental parents.
HOST_MAX_ADDITION_SHARE = 0.15
# An anion-like element (O, S, Se, Te, halogens, N, P, C, B, H) may share a site with a
# non-anion only when their Pauling electronegativities are this close. This keeps
# Te on the Sb site of CoSb3 (dX 0.05) and blocks absurd merges such as K into Br.
HOST_ROLE_SWITCH_MAX_DX = 0.3
# Electronegativity credit for a dopant/host pair in the same periodic group
# (Sn->Pb, Hf->Zr, Se->Te), which are the textbook isovalent substitutions.
HOST_SAME_GROUP_CREDIT = 0.3
# A cation may sit on an anion-like site (or the reverse) only as a dilute dopant: at
# most this fraction of the host element's own amount (Te on Sb in CoSb2.9Te0.1: 0.03).
HOST_ROLE_SWITCH_MAX_SHARE = 0.25
# A dopant making up more than HOST_ROLE_SWITCH_MAX_SHARE of its host's amount is a major
# constituent; it may share the site only when chemically close to the host (Pauling dX
# at most this, or the same group): La/Sr (0.15), Zr/Hf, Ti/Zr (0.21), Bi/Sb, Ge/Pb and
# Si/Sn (same group) are solid solutions, whereas Sb1.5 on Mg3.07 (0.74), Sb11.07 on
# Yb13.43 (0.95) or Ba8 on Sn30 (1.07) erase the anion sublattice of a Zintl phase and
# produced elemental Mg/Yb/Sn hosts. (Sb is not in ANION_LIKE because in alloys and
# skutterudites it is not an anion, so this check is by amount and electronegativity.)
HOST_MAJOR_MERGE_MAX_DX = 0.5
# Number of distinct site assignments (plans) whose host exists in the database that
# feed candidates: rank 1 follows the best plan, later ranks show an equally good
# alternative host (SrMnO3 next to LaMnO3 for La0.5Sr0.5MnO3).
HOST_MAX_PLANS = 2
# Bound on database class lookups per composition (each is a parquet scan).
HOST_MAX_LOOKUPS = 40
# Transmutation parents are checked for oxidation-state compatibility only when their
# reduced formula has at most this many atoms (pymatgen's charge-balance enumeration
# grows combinatorially; larger parents are kept in their similarity order).
OXI_CHECK_MAX_FORMULA_ATOMS = 40
# Elements that occupy anion-like sites. C, B and H are included because in carbides,
# borides and hydrides (and as interstitials in steels) they never share a site with
# the metals; without them a steel was read as CFe4 with Mn/Cr/Ni on the carbon sites.
ANION_LIKE = frozenset({'O', 'F', 'S', 'Cl', 'N', 'P', 'Br', 'I', 'Se', 'Te', 'C', 'B', 'H'})

def _pymatgen_to_lemat_anon(anon: str) -> str:
    """Convert pymatgen anonymized formula to LeMat parquet format.

    pymatgen assigns A,B,C... sorted by count ASCENDING.
    LeMat assigns A,B,C... sorted by count DESCENDING.
    Both omit the count when it is 1.

    Examples:
        ABC2D6 -> A6B2CD
        AB2    -> A2B
        A2B3   -> A3B2
    """
    # LeMat anonymous-formula classes use integer stoichiometries. Fractional
    # pymatgen keys (common for solid solutions) have no exact LeMat class;
    # returning them unchanged avoids silently converting them to a wrong
    # integer prototype family (the generalized-grouping path handles them).
    if '.' in anon:
        return anon
    parts = re.findall(r'([A-Z])(\d*)', anon)
    counts = [int(num) if num else 1 for _, num in parts]
    counts.sort(reverse=True)
    letters = string.ascii_uppercase
    return ''.join(f"{letters[i]}{c if c > 1 else ''}" for i, c in enumerate(counts))


class ProtoCSP:
    """
    A class for generating structural guesses for given compositions.
    Supports Lazy Loading to avoid instantiating thousands of Pymatgen objects unnecessarily.
    Operates on Entry Dictionaries to preserve metadata.
    """

    def __init__(self, library_source: Union[Dict[str, List[Dict]], str], verbose: bool = False,
                 check_symmetry: bool = True, max_composition_mismatch: Optional[float] = None,
                 lemat_curation: Optional[bool] = None):
        """
        Args:
            lemat_curation: How entries of one reduced formula are ordered and filtered.
                None (default) = auto: enabled when the parquet index has the LeMat-Bulk
                schema (LEMAT_SCHEMA_MARKERS), disabled otherwise (in-memory libraries,
                custom parquet files). True/False force it. See the LeMat curation block
                at the top of this module for why the raw-energy order is unreliable on
                LeMat and what curation changes.
        """
        self.library_source = library_source
        self.verbose = verbose
        self.check_symmetry = check_symmetry
        self.max_composition_mismatch = max_composition_mismatch
        # Hard ceiling on generated cells (lattice sites plus interstitials). 1000 keeps a
        # generated structure usable for featurization and MLIP relaxation; a dilute or
        # many-decimal composition that would need more is built at the closest
        # representable composition instead (see _closest_supercell and the
        # 'dopant_concentration_raised' warning). Raise it explicitly (--max-atoms) to allow
        # larger cells.
        self.MAX_ATOMS = 1000

        self.is_parquet_mode = False
        self.parquet_lf = None
        self.partition_dir = None
        self._lemat_mu: Optional[Dict[Tuple[str, str], float]] = None
        self._fraction_cache: Dict[str, Optional[Dict[str, float]]] = {}
        
        if isinstance(library_source, str):
            if os.path.isdir(library_source):
                # Directories are auto-partitioned by anonymous formula on first
                # use (one-time parallel build); queries become single-file lookups.
                self.partition_dir = ensure_partitioned(library_source, verbose=True)
                if self.partition_dir is not None:
                    self.is_parquet_mode = True
                    self.partition_lf = pl.scan_parquet(data_file_for(self.partition_dir))
                    self._entries_lf = self.partition_lf
                    print(f"[INFO] ProtoCSP initialized in sorted-parquet mode: {data_file_for(self.partition_dir)}")
                else:
                    print(f"Warning: {library_source} contains no parquet shards. "
                          f"If you have not downloaded the database yet, run `protocsp-download`.")
            elif library_source.endswith('.parquet') or '*' in library_source:
                self.is_parquet_mode = True
                self.parquet_lf = pl.scan_parquet(library_source)
                self._entries_lf = self.parquet_lf
                print(f"[INFO] ProtoCSP initialized in Parquet Lazy-Scan mode: {library_source}")
            else:
                print(f"Warning: {library_source} is not a valid directory or parquet pattern. "
                      f"If you have not downloaded the database yet, run `protocsp-download`.")

        if lemat_curation is None:
            self.lemat_curation = self._index_has_lemat_schema()
        else:
            self.lemat_curation = bool(lemat_curation)
        if self.lemat_curation:
            print("[INFO] LeMat curation active: vacuum-cell filter, formation energies vs. per-source "
                  "elemental references, cross-source outlier check (disable with lemat_curation=False "
                  "or --lemat-curation off).")

    def _index_has_lemat_schema(self) -> bool:
        """Auto-detection for lemat_curation=None.

        Why: curation corrects defects of the merged LeMat-Bulk database (see module
        block). A single-source or hand-built library does not have them, and
        re-ordering its entries would silently change results users already rely on,
        so curation is only switched on automatically when the parquet index carries
        columns that only the LeMat schema has.
        """
        lf = getattr(self, '_entries_lf', None)
        if not getattr(self, 'is_parquet_mode', False) or lf is None:
            return False
        try:
            names = set(lf.collect_schema().names())
        except Exception:
            return False
        return all(col in names for col in LEMAT_SCHEMA_MARKERS)

    @staticmethod
    def _entry_source(entry_id: Optional[str]) -> str:
        """Source database of a LeMat entry from its id prefix ('mp-…', 'oqmd-…', 'agm…').

        Why: elemental references and the cross-source check must be taken per source,
        and LeMat records the origin only in the id.
        """
        m = re.match(r'[A-Za-z]+', str(entry_id or ''))
        return m.group(0).lower() if m else 'unknown'

    def _lemat_elemental_references(self) -> Dict[Tuple[str, str], float]:
        """Lowest energy per atom of each element in each source: {(element, source): eV/atom}.

        Why: formation energies need chemical potentials, and the large cross-source
        energy offsets in LeMat come from per-source pseudopotential/settings choices
        that shift an element's energy by the same amount in its compounds. Using each
        source's OWN elemental minimum cancels that offset, so formation energies from
        MP, OQMD and Alexandria become comparable. The minimum is used because vacuum
        cells and metastable allotropes only raise an elemental entry's energy.
        Computed once from the single-element class ("A") and cached.
        """
        if self._lemat_mu is not None:
            return self._lemat_mu
        mu: Dict[Tuple[str, str], float] = {}
        rows = []
        if getattr(self, 'is_parquet_mode', False) and getattr(self, '_entries_lf', None) is not None:
            try:
                df = self._entries_lf.filter(pl.col("chemical_formula_anonymous") == "A").select(
                    ["immutable_id", "chemical_formula_reduced", "energy", "nsites"]).collect()
                rows = [(r[0], r[1], r[2] / r[3] if r[2] is not None and r[3] else None)
                        for r in df.iter_rows()]
            except Exception as exc:
                print(f"[WARNING] LeMat curation: elemental references unavailable ({exc})")
        elif isinstance(self.library_source, dict):
            rows = [(e.get('id'), e.get('reduced_formula'), e.get('energy_per_atom'))
                    for e in self.library_source.get('A', [])]
        for entry_id, element, e_at in rows:
            if e_at is None or not element:
                continue
            k = (element, self._entry_source(entry_id))
            mu[k] = min(mu.get(k, math.inf), e_at)
        self._lemat_mu = mu
        return mu

    def _atomic_fractions(self, formula: str) -> Optional[Dict[str, float]]:
        """Cached {element: atomic fraction} of a reduced formula (None if unparsable)."""
        if formula in self._fraction_cache:
            return self._fraction_cache[formula]
        try:
            frac = {el.symbol: amt for el, amt in Composition(formula).fractional_composition.items()}
        except Exception:
            frac = None
        self._fraction_cache[formula] = frac
        return frac

    def _lemat_annotate_and_filter(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Per reduced formula: volume filter, source-referenced formation energy, cross-source check.

        Step 1, volume filter. Why: LeMat contains many entries whose cell volume per atom
        is 2-4x that of the dense polymorphs of the same formula (vacuum cells; e.g. 43 of
        69 Bi2Te3 entries at ~124 A^3/atom against ~35). Some carry the lowest energy of
        their formula and were returned as rank 1 or became doping parents. Entries with
        volume per atom above LEMAT_VOLUME_RATIO_MAX x the formula's smallest volume per
        atom are removed. The minimum (not the median) is the reference because the vacuum
        cells are often the majority. The densest entry always survives.

        Step 2, formation energy. Why: raw energies of different sources are offset by up
        to ~1-2 eV/atom (see _lemat_elemental_references), so the raw-energy order between
        sources is arbitrary. 'lemat_formation_energy_per_atom' = E/atom - sum_i x_i mu_i,
        with mu_i the same source's elemental reference, is comparable across sources and,
        unlike raw energy, also meaningful between different formulas (used by the
        similarity-ranking tie-breaker). Entries whose source lacks an elemental reference
        get None and rank after all others.

        Step 3, cross-source check. Why: a few entries remain implausibly stable after
        referencing (Sb2Te3 mp-1079094: -1.17 eV/atom vs. -0.19 for the best entry of any
        other source), i.e. broken calculations that would otherwise always win. When at
        least two sources report the formula, an entry more than
        LEMAT_CROSS_SOURCE_HF_MAX_GAP below the best formation energy of every OTHER
        source is dropped (never all entries).

        Returns new dicts; library entries are never mutated.
        """
        mu = self._lemat_elemental_references()
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in entries:
            groups[e.get('reduced_formula')].append(dict(e))

        kept: List[Dict[str, Any]] = []
        n_vol = n_hf = 0
        for formula, group in groups.items():
            # Step 1: vacuum / low-density cells.
            vols = [g.get('volume_per_atom') for g in group if g.get('volume_per_atom')]
            if len(vols) >= LEMAT_VOLUME_MIN_GROUP:
                vmin = float(min(vols))
                inside = [g for g in group
                          if not g.get('volume_per_atom') or g['volume_per_atom'] <= vmin * LEMAT_VOLUME_RATIO_MAX]
                if len(inside) < len(group):
                    n_vol += len(group) - len(inside)
                    for g in inside:
                        g['lemat_volume_outliers_removed'] = len(group) - len(inside)
                    group = inside

            # Step 2: formation energy against the entry's own source references.
            frac = self._atomic_fractions(formula) if formula else None
            for g in group:
                src = self._entry_source(g.get('id'))
                g['source'] = src
                ep = g.get('energy_per_atom')
                hf = None
                if ep is not None and frac:
                    refs = [mu.get((el, src)) for el in frac]
                    if all(r is not None for r in refs):
                        hf = ep - sum(x * r for x, r in zip(frac.values(), refs))
                g['lemat_formation_energy_per_atom'] = hf

            # Step 3: entries far below every other source.
            best_by_src: Dict[str, float] = {}
            for g in group:
                hf = g['lemat_formation_energy_per_atom']
                if hf is not None:
                    best_by_src[g['source']] = min(best_by_src.get(g['source'], math.inf), hf)
            if len(best_by_src) >= 2:
                keep = []
                for g in group:
                    hf = g['lemat_formation_energy_per_atom']
                    others = [v for s_, v in best_by_src.items() if s_ != g['source']]
                    if hf is not None and others and hf < min(others) - LEMAT_CROSS_SOURCE_HF_MAX_GAP:
                        self._debug(f"[DEBUG] LeMat curation: {formula}: dropping {g.get('id')} "
                                    f"(Hf {hf:.3f} vs best other source {min(others):.3f} eV/atom)")
                        continue
                    keep.append(g)
                if keep:
                    n_hf += len(group) - len(keep)
                    group = keep
            kept.extend(group)
        if n_vol or n_hf:
            self._debug(f"[DEBUG] LeMat curation: removed {n_vol} volume outliers and {n_hf} "
                        f"cross-source energy outliers from {len(entries)} entries")
        return kept

    @staticmethod
    def _lemat_hf_key(entry: Dict[str, Any]) -> Tuple[float, float]:
        """Sort key: source-referenced formation energy, entries without one last."""
        hf = entry.get('lemat_formation_energy_per_atom')
        ep = entry.get('energy_per_atom')
        return (hf if hf is not None else math.inf, ep if ep is not None else math.inf)

    def _debug(self, *args):
        if self.verbose:
            print(*args)

    def _get_entries(self, anon_formula: str) -> List[Dict[str, Any]]:
        """Helper to fetch entries without instantiation."""
        
        # --- 1. Parquet Mode (Polars) ---
        if getattr(self, 'is_parquet_mode', False):
            try:
                # Convert pymatgen anon format (ascending) to LeMat format (descending)
                lemat_anon = _pymatgen_to_lemat_anon(anon_formula)
                light_cols = ["__rowid", "immutable_id", "chemical_formula_reduced",
                              "energy", "nsites"]
                curate = getattr(self, 'lemat_curation', False)
                if curate:
                    # Volume per atom feeds the LeMat volume-outlier filter. Decoding the
                    # 3x3 lattice as a fixed-size array keeps this cheap (~0.1 s for the
                    # 380k-row ABC class) compared with hydrating structures.
                    light_cols = light_cols + [
                        pl.col("lattice_vectors").cast(pl.Array(pl.Float64, (3, 3))).alias("__lattice")]
                if getattr(self, 'partition_dir', None) is not None:
                    # Sorted file: statistics prune to the class's row groups,
                    # and only light columns are decoded here. Heavy structural
                    # columns are fetched per entry by row position in
                    # _hydrate_entry, so a 1M-row class costs a light scan.
                    df = self.partition_lf.filter(
                        pl.col("chemical_formula_anonymous") == lemat_anon
                    ).select(light_cols).collect()
                else:
                    # Raw shards fallback: full-scan filter (slow, unchanged);
                    # __rowid is file position so hydration can slice by it.
                    df = self.parquet_lf.with_row_index("__rowid").filter(
                        pl.col("chemical_formula_anonymous") == lemat_anon
                    ).select(light_cols).collect()
                
                volumes = None
                if curate and len(df):
                    volumes = np.abs(np.linalg.det(df["__lattice"].to_numpy()))
                    df = df.drop("__lattice")

                entries = []
                for i, row in enumerate(df.iter_rows(named=True)):
                    energy = row.get("energy")
                    nsites = row.get("nsites")
                    e_per_atom = energy / nsites if energy is not None and nsites else None

                    # Keep parquet rows lazy. Broad anonymous classes can contain
                    # hundreds of thousands of structures; ranking/exact-match
                    # logic only needs metadata, so constructing pymatgen objects
                    # for every row here needlessly exhausts memory. Hydration
                    # happens in _hydrate_entry only for shortlisted prototypes.
                    entry = {
                        'id': row.get("immutable_id"),
                        'reduced_formula': row.get("chemical_formula_reduced"),
                        'energy_per_atom': e_per_atom,
                        '_rowid': row.get("__rowid"),
                    }
                    if volumes is not None and nsites:
                        entry['volume_per_atom'] = float(volumes[i]) / nsites
                    entries.append(entry)
                if curate:
                    entries = self._lemat_annotate_and_filter(entries)
                return entries
            
            except Exception as e:
                print(f"[ERROR] Parquet query failed for {anon_formula}: {e}")
                return []

        # --- 2. Memory Mode (in-memory dict library) ---
        entries = self.library_source.get(anon_formula, [])
        if getattr(self, 'lemat_curation', False) and entries:
            # Only reached when a user forces lemat_curation=True on an in-memory
            # library built from LeMat rows; annotate copies, never the library itself.
            annotated = []
            for e in entries:
                c = dict(e)
                s = c.get('structure')
                if isinstance(s, Structure) and len(s):
                    c['volume_per_atom'] = s.volume / len(s)
                annotated.append(c)
            entries = self._lemat_annotate_and_filter(annotated)
        return entries

    def _hydrate_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensures the 'structure' key in a copied entry dict is a Pymatgen object.
        The library cache entry and its cached Structure are never mutated.
        """
        hydrated = dict(entry)
        if 'structure' in entry:
            try:
                if isinstance(entry['structure'], dict):
                    hydrated['structure'] = Structure.from_dict(entry['structure'])
                elif isinstance(entry['structure'], Structure):
                    hydrated['structure'] = entry['structure'].copy()
                else:
                    return None
                return hydrated
            except Exception:
                return None

        if '_rowid' in entry and getattr(self, '_entries_lf', None) is not None:
            try:
                rowid = hydrated.pop('_rowid')
                row = self._entries_lf.slice(int(rowid), 1).select(
                    ["lattice_vectors", "species_at_sites",
                     "cartesian_site_positions"]
                ).collect().to_dicts()[0]
                hydrated['structure'] = Structure(
                    lattice=row['lattice_vectors'],
                    species=row['species_at_sites'],
                    coords=row['cartesian_site_positions'],
                    coords_are_cartesian=True,
                )
                return hydrated
            except Exception:
                return None
        return None

    def generate(self, target_composition_str: str, max_bases: int = 3, top_k: int = 5, min_atoms: Optional[int] = None, 
                 randomize_scaling: bool = False, manual_base_struct: Optional[Structure] = None, manual_base_id: str = "",
                 symmetrize: bool = False, sqs: bool = False, sqs_mode: str = 'random', sqs_iterations: int = 100000,
                 sqs_seed: Optional[int] = None, output_disordered: bool = False,
                 site_map: Optional[Dict[str, Any]] = None, seed: Optional[int] = 0) -> List[Dict[str, Any]]:
        """
        Main entry point. Generates candidates.
        site_map: optional {dopant symbol: host symbol} forcing which base sublattice each
            dopant substitutes (overrides the periodic-group / electronegativity guess).
            A value may also be {host symbol: weight} to split one element over several
            sublattices in proportion to the weights (e.g. Tl on both A and B sites).
            The value 'interstitial' places the element in voids instead of on a site.
        seed: seeds the RNGs driving supercell-size multipliers, farthest-point dopant
            placement, and interstitial insertion. Defaults to 0 so generation is
            reproducible across runs; candidates within one run still differ from each
            other because the RNG sequence advances between attempts. Pass None to
            restore non-deterministic run-to-run diversity.
        min_atoms: minimum supercell size. None (default) means 20 for the manual-base and
            reduction/doping paths, and the smallest exact supercell for the host route
            (a doubled LaMnO3 for La0.5Sr0.5MnO3). An explicit value applies to all paths.
        Returns: List of Dictionaries [{'structure': S, 'id': '...', 'energy_per_atom': ...}, ...]
        """
        explicit_min_atoms = min_atoms
        if min_atoms is None:
            min_atoms = 20
        # Notes attached to every candidate of this call by _finalize_candidates
        # (e.g. 'no_host_compound_reading'); reset per call.
        self._generation_warnings = []
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed % (2 ** 31))
        t0 = time.time()
        target_comp = Composition(target_composition_str)
        target_reduced_formula = target_comp.reduced_formula
        anon_formula = target_comp.anonymized_formula
        
        self._debug(f"[DEBUG] Starting guess for {target_reduced_formula} (Anon: {anon_formula})")
        guesses = [] # List of Dicts

        # --- MANUAL BASE STRUCTURE HANDLING ---
        if manual_base_struct is not None:
            manual_base_struct = manual_base_struct.copy()
            manual_base_struct.remove_oxidation_states()
            self._debug(f"[DEBUG] Strategy: Bypassing database to use manual base structure...")
            try:
                sga = SpacegroupAnalyzer(manual_base_struct, symprec=0.1)
                sg = sga.get_space_group_symbol()
            except:
                sg = "Unknown"
                
            base_entry = {
                'structure': manual_base_struct,
                'id': 'provided_'+manual_base_id,
                'reduced_formula': manual_base_struct.composition.reduced_formula,
                'parent_space_group': sg,
                'energy_per_atom': None
            }
            
            # 1. CHECK FOR EXACT MATCH
            if manual_base_struct.composition.reduced_composition == target_comp.reduced_composition:
                self._debug("[DEBUG] Manual base is an EXACT match. Returning as is.")
                base_entry['method'] = 'Manual Base (Exact Match)'
                guesses.append(base_entry)
                return self._finalize_candidates(guesses, top_k, target_comp=target_comp)

            # 2. CHECK FOR SIMPLE TRANSMUTATION (1-to-1 element mapping; cannot split an element)
            elif (len(manual_base_struct.composition.elements) == len(target_comp.elements)
                  and not any(isinstance(v, dict) for v in (site_map or {}).values())):
                self._debug("[DEBUG] Manual base has the same number of elements. Attempting transmutation...")
                candidate = self._transmute_structure(base_entry, target_comp, site_map=site_map)
                if candidate:
                    candidate['method'] = 'Manual Base (Transmuted)'
                    guesses.append(candidate)
                    return self._finalize_candidates(guesses, top_k, target_comp=target_comp)

            # 3. FALLBACK TO DOPING
            self._debug("[DEBUG] Manual base requires complex doping/alloying...")
            major_elements = list(manual_base_struct.composition.elements)
            
            # --- MODIFIED SCALING LOGIC ---
            if symmetrize:
                # If symmetrizing, do not randomly scale up the cell to avoid enumlib explosion
                multipliers = [1.0]
                # Only do 1 attempt since enumlib returns a deterministic ranked list
                attempts = 1 
            elif sqs and not randomize_scaling:
                # Each SQS call already yields up to top_k ranked structures for a given
                # supercell size; only visit distinct target supercell sizes instead of
                # repeating identical multi-million-iteration SQS runs.
                multipliers = [1.0, 2.0, 3.0]
                attempts = len(multipliers)
            else:
                multipliers = [1.0, 1.0, 1.0, 2.0, 3.0]
                attempts = max(2, top_k * 3)

            total_target = sum(target_comp.values())
            valid_fracs = [target_comp.get(e) / total_target for e in target_comp.elements if target_comp.get(e) > 0]
            needed_atoms_est = int(math.ceil(1.0 / min(valid_fracs))) if valid_fracs else 1
            seen_sqs_sizes = set()

            for i in range(attempts):
                mult = multipliers[i] if (sqs and not randomize_scaling and not symmetrize) else random.choice(multipliers)
                current_min_atoms = int(min_atoms * mult)
                if sqs and not randomize_scaling and not symmetrize:
                    eff_size = min(max(needed_atoms_est, current_min_atoms, manual_base_struct.num_sites), self.MAX_ATOMS)
                    if eff_size in seen_sqs_sizes:
                        continue
                    seen_sqs_sizes.add(eff_size)
                try:
                    candidates = self._generate_doped_structure(
                        base_entry, 
                        major_elements, 
                        target_comp,
                        min_atoms=current_min_atoms if not symmetrize else 1,
                        randomize_scaling=randomize_scaling if not symmetrize else False,
                        symmetrize=symmetrize,
                        top_k=top_k,
                        sqs=sqs,
                        sqs_mode=sqs_mode,
                        sqs_iterations=sqs_iterations,
                        sqs_seed=sqs_seed,
                        output_disordered=output_disordered,
                        site_map=site_map,
                    )
                    if candidates:
                        # Preserve inner doping provenance inside parentheses while keeping
                        # the 'Manual Base Doping (...)' prefix for filename compatibility.
                        for cand in candidates:
                            orig_method = cand.get('method', 'Doping')
                            cand['doping_method'] = orig_method
                            cand['method'] = f'Manual Base Doping ({orig_method}; Target Size: ~{current_min_atoms})'
                        guesses.extend(candidates)
                    
                except Exception as e:
                    print(f"[WARNING] Manual Doping failed on iter {i}: {e}")
                    
            if guesses:
                self._debug(f"[DEBUG] Successfully generated {len(guesses)} structures from manual base.")
            else:
                print(f"[WARNING] Failed to generate valid structures from the manual base.")
                
            return self._finalize_candidates(guesses, top_k, target_comp=target_comp)
        
        t_load = time.time()
        entries = self._get_entries(anon_formula)
        self._debug(f"[DEBUG] Loaded {len(entries)} entries for {anon_formula} in {time.time()-t_load:.4f}s")
        
        if entries:
            # --- Strategy 0: Exact Database Match (Robust) ---
            # 1. Fast String Check
            exact_matches_entries = [
                e for e in entries 
                if e.get('reduced_formula') == target_reduced_formula
            ]
            
            # 2. Slow Composition Check (Fixes NaCl vs ClNa issue)
            if not exact_matches_entries:
                self._debug(f"[DEBUG] Exact string match failed. Trying robust chemical comparison...")
                target_reduced_comp = target_comp.reduced_composition
                for e in entries:
                    try:
                        db_form = e.get('reduced_formula', '')
                        if db_form and Composition(db_form).reduced_composition == target_reduced_comp:
                            exact_matches_entries.append(e)
                    except: continue
        
            if exact_matches_entries:
                self._debug(f"[DEBUG] Strategy 0: Found {len(exact_matches_entries)} exact matches.")
                self._debug([[entry['id'], entry['energy_per_atom']] for entry in exact_matches_entries])
                hydrated_candidates = self._exact_match_candidates(exact_matches_entries, top_k)
                self._debug(f"[DEBUG] Total time: {time.time()-t0:.4f}s")
                return self._finalize_candidates(hydrated_candidates, top_k, target_comp=target_comp)
            else:
                if len(entries) > 0:
                    examples = [e.get('reduced_formula', 'N/A') for e in entries[:5]]
                    self._debug(f"[DEBUG] Strategy 0 Failed completely. Target: '{target_reduced_formula}'. Top DB Entries: {examples}...")

        # --- Strategy H: Host-first substitution ---
        # Runs before transmutation, grouping and doping because a doped or alloyed
        # composition is best described by the known compound it substitutes (see the
        # HOST_* block at the top of this module). Falls through when no host compound
        # is in the database, e.g. metal alloys whose only host is an element are still
        # handled by the reduction/doping path, and new stoichiometries by transmutation.
        # Only fractional notation takes this route; whole-number formulas name a
        # stoichiometric (possibly ordered) compound and go on to transmutation.
        if self._is_fractional_notation(target_comp):
            host_candidates = self._attempt_host_substitution(
                target_comp, target_composition_str, top_k=top_k, max_bases=max_bases,
                min_atoms=explicit_min_atoms, randomize_scaling=randomize_scaling,
                symmetrize=symmetrize, sqs=sqs, sqs_mode=sqs_mode, sqs_iterations=sqs_iterations,
                sqs_seed=sqs_seed, output_disordered=output_disordered, site_map=site_map)
            if host_candidates:
                self._debug(f"[DEBUG] Strategy H produced {len(host_candidates)} candidates; total {time.time()-t0:.4f}s")
                return self._finalize_candidates(host_candidates, top_k, target_comp=target_comp)
            # No compound reproduces the written sites (an alloy of elements, a steel with
            # interstitial C, or a two-phase nominal composition such as
            # Cu2.5Sn0.5Sb0.5Se3.5 = Cu2SnSe3 + Cu3SbSe4). The fallback strategies still run;
            # the note tells the user the result is not a substituted known compound.
            self._generation_warnings.append('no_host_compound_reading')

        if entries:
            # --- Strategy 1: Transmutation ---
            limit_transmute = 50
            self._debug(f"[DEBUG] Strategy 1: Transmuting top {min(len(entries), limit_transmute)} chemically relevant prototypes...")
            
            ranked_entries = self._rank_prototypes_by_similarity(entries, target_comp)
            # Charge check (whole-number targets): parents whose sites keep their oxidation
            # states under the transmutation map come first, parents without a guess next,
            # incompatible ones last; the similarity order is kept within each group. Element
            # overlap alone let Cs3CuTeS9 (shares Cs) win for Cs3SbBiI9 over charge-matched
            # A+3 B3+ C3+ X-9 parents. Only the transmuted shortlist is checked (cheap).
            if not self._is_fractional_notation(target_comp):
                shortlist = ranked_entries[:limit_transmute * 4]
                verdict = {id(e): self._oxidation_compatible(e.get('reduced_formula', ''), target_comp)
                           for e in shortlist}
                shortlist.sort(key=lambda e: {True: 0, None: 1, False: 2}[verdict[id(e)]])
                ranked_entries = shortlist + ranked_entries[limit_transmute * 4:]
                charge_verdict = {e.get('id'): verdict[id(e)] for e in shortlist}
            else:
                charge_verdict = None

            t_trans = time.time()
            count_trans = 0
            for e in ranked_entries[:limit_transmute]:
                parent = self._hydrate_entry(e)
                if not parent:
                    continue
                self._debug(e['id'], e['energy_per_atom'], parent['reduced_formula'])
                
                candidate = self._transmute_structure(parent, target_comp)
                if candidate:
                    if charge_verdict is not None:
                        # Kept on the candidate so _finalize_candidates can warn when the parent's
                        # sites do not keep their charge (False) or cannot be checked (None, e.g.
                        # Cs3CuS9Te for Cs3SbBiI9: the transmutation may still be used, but the
                        # user should know it is not charge-consistent).
                        candidate['oxidation_compatible'] = charge_verdict.get(e.get('id'))
                    guesses.append(candidate)
                    count_trans += 1
            self._debug(f"[DEBUG] Strategy 1 generated {count_trans} candidates in {time.time()-t_trans:.4f}s")
            
            if guesses:
                return self._finalize_candidates(guesses, top_k, target_comp=target_comp)

        # --- Strategy 2: Generalized Grouping ---
        self._debug(f"[DEBUG] Strategy 2: Attempting generalized grouping...")
        t_group = time.time()
        mixed_candidates = self._attempt_generalized_grouping(
            target_comp, sqs=sqs, sqs_mode=sqs_mode,
            sqs_iterations=sqs_iterations, sqs_seed=sqs_seed,
            symmetrize=symmetrize)
        self._debug(f"[DEBUG] Strategy 2 generated {len(mixed_candidates)} candidates in {time.time()-t_group:.4f}s")
        
        if mixed_candidates:
            mixed_candidates = [self._repair_composition(c, target_comp, min_atoms=explicit_min_atoms)
                                for c in mixed_candidates]
            guesses.extend(mixed_candidates)
            return self._finalize_candidates(guesses, top_k, target_comp=target_comp)

        # --- Strategy 3: Recursive Reduction ---
        self._debug(f"[DEBUG] Strategy 3: Recursive Reduction/Doping...")
        t_red = time.time()
         
        base_entries, major_elements = self._find_base_entries(target_comp, num_bases=max_bases)

        if base_entries:
            doped_guesses = []
            
            # --- MODIFIED LOGIC FOR SYMMETRIZE / DETERMINISTIC SQS ---
            if symmetrize or (sqs and not randomize_scaling):
                attempts_per_base = 1
            else:
                attempts_per_base = max(2, (top_k * 3) // len(base_entries))
            # -------------------------------------
            
            for base_entry in base_entries:
                base_formula = base_entry.get('reduced_formula', 'Unknown')
                base_id = base_entry.get('id', 'Unknown')
                self._debug(f"[DEBUG] Strategy 3: Doping base structure {base_formula} ({base_id})...")
                
                for i in range(attempts_per_base):
                    try:
                        # --- UPDATED CALL ---
                        candidates_list = self._generate_doped_structure(
                            base_entry, 
                            major_elements, 
                            target_comp,
                            min_atoms=min_atoms if not symmetrize else 1,
                            randomize_scaling=randomize_scaling if not symmetrize else False,
                            symmetrize=symmetrize,
                            top_k=top_k,
                            sqs=sqs,                     
                            sqs_mode=sqs_mode,
                            sqs_iterations=sqs_iterations,
                            sqs_seed=sqs_seed,
                            output_disordered=output_disordered,
                            site_map=site_map,
                        )
                        if candidates_list:
                            # Use extend because it now returns a list
                            doped_guesses.extend(candidates_list)
                        # --------------------
                    except Exception as e:
                        print(f"[WARNING] Doping failed on iter {i} for {base_id}: {e}")
                        continue

            if doped_guesses:
                self._debug(f"[DEBUG] Strategy 3: Successfully generated {len(doped_guesses)} total doped structures")
                guesses.extend(doped_guesses)
            else:
                self._debug(f"[DEBUG] Strategy 3: WARNING - Base structures found but all doping attempts failed!")
        else:
            self._debug("[DEBUG] Strategy 3: No suitable base structure found.")

        self._debug(f"[DEBUG] Strategy 3 finished in {time.time()-t_red:.4f}s")
        self._debug(f"[DEBUG] Total time: {time.time()-t0:.4f}s")
        return self._finalize_candidates(guesses, top_k, target_comp=target_comp)
        
    def _repair_composition(self, candidate: Dict[str, Any], target_comp: Composition,
                            min_atoms: Optional[int] = None) -> Dict[str, Any]:
        """Re-dope an approximant on its own framework until the composition matches the target.

        Generalized grouping fills the parent's sites with whole atoms in the parent cell,
        so its structures are approximants (Mg3.07Sb1.5Bi0.47Se0.03 came out as Mg3BiSb
        without Se, L1 0.02; Ge0.7Te0.7Ag0.3Sn0.3Se0.6 at L1 0.08). Their framework is
        kept, and the doping routine (supercell + substitution/interstitials, same cell
        rules and atom limit) moves the counts to the target. The repaired structure
        replaces the approximant only when it is closer to the target; the method records
        the repair and the inner doping method is kept in 'doping_method'.
        """
        struct = candidate['structure']
        before = self._composition_l1_mismatch(target_comp, struct.composition)
        if before <= 1e-8:
            return candidate
        base_entry = {
            'structure': struct,
            'id': candidate.get('id'),
            'reduced_formula': candidate.get('parent_formula'),
            'parent_space_group': candidate.get('parent_space_group', 'Unknown'),
        }
        try:
            repaired = self._generate_doped_structure(
                base_entry, list(struct.composition.elements), target_comp,
                min_atoms=min_atoms if min_atoms is not None else 1, top_k=1)
        except Exception as exc:
            self._debug(f"[DEBUG] Composition repair of {candidate.get('id')} failed: {exc}")
            return candidate
        if not repaired:
            return candidate
        new_struct = repaired[0]['structure']
        if self._composition_l1_mismatch(target_comp, new_struct.composition) >= before - 1e-12:
            return candidate
        out = dict(candidate)
        out['structure'] = new_struct
        out['doping_method'] = repaired[0].get('method')
        out['method'] = f"{candidate.get('method', '')} + composition repair"
        out['composition_repair'] = {'l1_before': round(before, 6)}
        return out

    @staticmethod
    def _composition_l1_mismatch(comp_a: Composition, comp_b: Composition) -> float:
        amounts_a = comp_a.get_el_amt_dict()
        amounts_b = comp_b.get_el_amt_dict()
        total_a = sum(amounts_a.values()) or 1.0
        total_b = sum(amounts_b.values()) or 1.0
        elements = set(amounts_a) | set(amounts_b)
        return float(sum(abs(amounts_a.get(el, 0.0) / total_a - amounts_b.get(el, 0.0) / total_b) for el in elements))

    @staticmethod
    def _method_family(method: str) -> str:
        method_lower = (method or '').lower()
        if method_lower.startswith('host substitution'):
            # Checked first (before 'exact match (unmodified supercell)', 'sqs', 'doping'): the inner ordering method is kept in the
            # candidate's 'doping_method', the family records that a host compound was used.
            return 'host_substitution'
        if 'database exact match' in method_lower:
            return 'exact_database_match'
        if 'manual base (exact match)' in method_lower:
            return 'manual_exact_match'
        if 'exact match (unmodified supercell)' in method_lower:
            return 'doped_exact_composition_supercell'
        if 'sqs' in method_lower:
            return 'sqs_doping'
        if 'symmetrized enumeration' in method_lower:
            return 'enumerated_doping'
        if 'doping' in method_lower:
            return 'doping'
        if 'transmutation' in method_lower:
            return 'transmutation'
        if 'generalized grouping' in method_lower:
            return 'generalized_grouping'
        return 'unknown'

    def _finalize_candidates(self, candidates: List[Dict[str, Any]], top_k: int,
                             target_comp: Optional[Composition] = None) -> List[Dict[str, Any]]:
        """
        Scale, validate, annotate, and deduplicate results without mutating source entries.
        """
        valid_candidates = []
        seen_hashes = set()
        target_symbols = {e.symbol for e in target_comp.elements} if target_comp is not None else None
        
        self._debug(f"[DEBUG] Finalizing {len(candidates)} candidates...")
        
        for entry in candidates:
            struct = entry['structure']
            method = entry.get('method', '')

            if target_comp is not None and self.max_composition_mismatch is not None:
                pre_mismatch = self._composition_l1_mismatch(target_comp, struct.composition)
                if pre_mismatch > self.max_composition_mismatch:
                    self._debug(
                        f"[DEBUG] Rejecting {entry.get('id', 'candidate')}: composition L1 mismatch "
                        f"{pre_mismatch:.4f} exceeds {self.max_composition_mismatch:.4f}"
                    )
                    continue

            if target_symbols is not None:
                foreign = {getattr(e, 'symbol', str(e)) for e in struct.composition.elements} - target_symbols
                if foreign:
                    self._debug(f"[DEBUG] Rejecting {entry.get('id', 'candidate')}: foreign elements {sorted(foreign)}")
                    continue

            preserve_parent_geometry = method in {'Database Exact Match', 'Manual Base (Exact Match)'}
            scaled_min_dist = None
            if preserve_parent_geometry:
                scaled_struct = struct.copy()
            else:
                scaled_struct, scaled_min_dist = self._scale_lattice(struct.copy(), return_min_distance=True)
            
            if self._sanity_check(scaled_struct, min_dist=scaled_min_dist):
                is_centrosymmetric = None
                if self.check_symmetry:
                    try:
                        sga = SpacegroupAnalyzer(scaled_struct, symprec=0.1)
                        sg = sga.get_space_group_symbol()
                        dataset = sga.get_symmetry_dataset()
                        rotations = getattr(dataset, 'rotations', []) if dataset is not None else []
                        is_centrosymmetric = any(np.allclose(rot, -np.eye(3), atol=1e-5) for rot in rotations)
                    except Exception:
                        sg = "Unknown"
                else:
                    sg = "Not analyzed"
                
                try:
                    struct_fp = round(sum(site.specie.Z * sum(site.frac_coords) for site in scaled_struct), 2)
                except Exception:
                    struct_fp = 0.0
                
                comp_vol_hash = (
                    scaled_struct.composition.formula, 
                    round(scaled_struct.volume, 2), 
                    round(scaled_struct.density, 3),
                    scaled_struct.num_sites,
                    sg,
                    struct_fp
                )
                
                if comp_vol_hash not in seen_hashes:
                    final_entry = entry.copy()
                    final_entry['structure'] = scaled_struct
                    final_entry['space_group'] = sg
                    final_entry['method_family'] = self._method_family(method)

                    warnings = []
                    mismatch = None
                    fidelity_tier = None
                    composition_exact = None
                    if target_comp is not None:
                        mismatch = self._composition_l1_mismatch(target_comp, scaled_struct.composition)
                        composition_exact = (
                            scaled_struct.composition.reduced_composition == target_comp.reduced_composition
                            or mismatch <= 1e-8
                        )
                        if composition_exact:
                            fidelity_tier = 'exact'
                        elif mismatch <= 0.02:
                            fidelity_tier = 'high'
                        elif mismatch <= 0.05:
                            fidelity_tier = 'moderate'
                            warnings.append('generated_composition_mismatch_moderate')
                        else:
                            fidelity_tier = 'low'
                            warnings.append('generated_composition_mismatch_high')

                        generated_symbols = {getattr(e, 'symbol', str(e)) for e in scaled_struct.composition.elements}
                        if target_symbols - generated_symbols:
                            warnings.append('missing_target_elements')
                        # A dilute element that the atom limit could not represent is raised
                        # to one atom instead of being dropped (_generate_doped_structure,
                        # _attempt_host_substitution); say so when the generated fraction is
                        # well above the written one (>= 1.5x), and record both fractions.
                        tgt = target_comp.fractional_composition
                        gen = scaled_struct.composition.fractional_composition
                        raised = {sym: {'target': round(float(tgt[sym]), 6), 'generated': round(float(gen[sym]), 6)}
                                  for sym in target_symbols
                                  if gen[sym] > 0 and gen[sym] >= 1.5 * tgt[sym] and gen[sym] - tgt[sym] > 1e-6}
                        host_raised = (final_entry.get('host_plan') or {}).get('defects_raised') or {}
                        if raised or host_raised:
                            warnings.append('dopant_concentration_raised')
                            final_entry['raised_concentrations'] = {**raised, **host_raised}

                    if final_entry.get('disordered_occupancy'):
                        warnings.append('disordered_occupancy_output')
                    if final_entry.get('exact_candidate_count', 0) > 1:
                        warnings.append('multiple_exact_database_candidates')
                    if scaled_struct.num_sites > 500:
                        warnings.append('large_generated_supercell')
                    host_plan = final_entry.get('host_plan') or {}
                    if host_plan.get('vacancies_placed'):
                        warnings.append('host_site_vacancies')
                    if host_plan.get('excess_inserted') or host_plan.get('interstitials_per_formula_unit'):
                        warnings.append('host_site_interstitials')
                    if 'oxidation_compatible' in final_entry:
                        if final_entry['oxidation_compatible'] is False:
                            warnings.append('transmutation_charge_mismatch')
                        elif final_entry['oxidation_compatible'] is None:
                            warnings.append('transmutation_charge_unverified')
                    warnings.extend(getattr(self, '_generation_warnings', []))

                    final_entry['fidelity'] = {
                        'target_reduced_formula': target_comp.reduced_formula if target_comp is not None else None,
                        'generated_reduced_formula': scaled_struct.composition.reduced_formula,
                        'composition_exact': composition_exact,
                        'composition_l1_mismatch': mismatch,
                        'composition_fidelity': fidelity_tier,
                        'nsites': int(scaled_struct.num_sites),
                        'parent_geometry_preserved': bool(preserve_parent_geometry),
                    }
                    final_entry['structural_facts'] = {
                        'space_group': sg,
                        'is_centrosymmetric': is_centrosymmetric,
                        'is_ordered': bool(scaled_struct.is_ordered),
                    }
                    final_entry['warnings'] = warnings
                    valid_candidates.append(final_entry)
                    seen_hashes.add(comp_vol_hash)
        
        self._debug(f"[DEBUG] Returning top {min(len(valid_candidates), top_k)} unique candidates.")
        return valid_candidates[:top_k]

    def _transmute_structure(self, parent_entry: Dict[str, Any], target_comp: Composition,
                             site_map: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
        """
        Takes a parent ENTRY (dict), transmutes the structure, and returns a new ENTRY (dict)
        carrying over metadata.
        site_map: optional {target_symbol: base_symbol} from the caller's site assignment.
        """
        parent_struct = parent_entry['structure']

        parent_elements = sorted(parent_struct.composition.elements, key=lambda e: e.X)
        target_elements = sorted(target_comp.elements, key=lambda e: e.X)

        if len(parent_elements) != len(target_elements):
            return None
        if any(isinstance(v, dict) for v in (site_map or {}).values()):
            return None  # a split element needs the doping path

        if site_map:
            # site_map is {target_symbol: base_symbol}; invert to {base_symbol: target_symbol}
            base_to_target = {v: k for k, v in site_map.items()}
            mapped = {}
            for p in parent_elements:
                t_sym = base_to_target.get(getattr(p, 'symbol', str(p)))
                if t_sym:
                    try:
                        mapped[p] = Element(t_sym)
                    except ValueError:
                        pass
            # Fall back to EN sort if the map doesn't cover all elements
            species_map = mapped if len(mapped) == len(parent_elements) else {p: t for p, t in zip(parent_elements, target_elements)}
        else:
            species_map = {p: t for p, t in zip(parent_elements, target_elements)}

        try:
            new_struct = parent_struct.copy()
            new_struct.replace_species(species_map)
            if new_struct.composition.reduced_composition != target_comp.reduced_composition:
                self._debug(f"[DEBUG] Transmutation rejected: {new_struct.composition.reduced_formula} != {target_comp.reduced_formula}")
                return None
            
            # Create new wrapper
            new_entry = {
                'structure': new_struct,
                'id': f"transmuted_from_{parent_entry.get('id', 'unknown')}",
                'parent_id': parent_entry.get('id'),
                'parent_formula': parent_entry.get('reduced_formula'),
                'parent_space_group': (parent_entry.get('parent_space_group') or parent_entry.get('space_group') or parent_entry.get('spacegroup')),
                'energy_per_atom': None, # Invalidate energy
                'method': 'Transmutation'
            }
            return new_entry
        except ValueError:
            return None

    @staticmethod
    def _most_cubic_shape(struct: Structure, k: int) -> List[int]:
        """Factorization [i, j, l] of the multiplier k (i*j*l = k) with the most equal edges."""
        a, b, c = struct.lattice.abc
        shapes = [(i, j, k // (i * j)) for i in range(1, k + 1) if k % i == 0
                  for j in range(1, k // i + 1) if (k // i) % j == 0]

        def anisotropy(s):
            edges = (s[0] * a, s[1] * b, s[2] * c)
            return max(edges) / min(edges)
        return list(min(shapes, key=anisotropy))

    def _commensurate_scaling(self, struct: Structure, fractions: Dict[Any, float],
                              min_sites: int, max_sites: Optional[int] = None) -> Optional[List[int]]:
        """Smallest supercell [a, b, c] whose site count makes every element count an integer.

        Without this, a base cell larger than min_sites is kept as is and the per-element
        rounding below changes the stoichiometry (e.g. Cd3Ni on 6 B sites becomes Cd4Ni2).
        Among factorizations of the chosen multiplier, the most nearly cubic one is returned.
        Cells above max_sites (default MAX_ATOMS) are not considered.
        """
        n = struct.num_sites
        cap = self.MAX_ATOMS if max_sites is None else max_sites
        k_min = max(1, math.ceil(min_sites / n))
        for k in range(k_min, cap // n + 1):
            sites = n * k
            if any(abs(f * sites - round(f * sites)) > 1e-6 for f in fractions.values()):
                continue
            return self._most_cubic_shape(struct, k)
        return None

    def _closest_supercell(self, struct: Structure, fractions: Dict[Any, float],
                           min_sites: int, max_sites: int) -> Optional[List[int]]:
        """Supercell up to max_sites whose integer counts come closest to the fractions.

        Used when no cell within the atom limit makes the composition exact (a dopant at
        0.1 % in Mg2Si0.999Bi0.001, or amounts with many decimals). Before this, the
        fallback built a cell of only ~1/(smallest fraction) atoms and rounded, so Pb1.006
        S0.6Se0.4 became an 8-atom PbS cell (L1 error 0.10) and trace dopants rounded to
        zero and disappeared. Every element present gets at least one atom, as the counts
        are built in _generate_doped_structure; the error is the summed |count - f*sites|
        per site, and ties go to the smaller cell.
        """
        n = struct.num_sites
        k_min = max(1, math.ceil(min_sites / n))
        k_max = max_sites // n
        if k_max < k_min:
            return None
        best = None
        for k in range(k_min, k_max + 1):
            sites = n * k
            err = sum(abs(max(1, round(f * sites)) - f * sites) for f in fractions.values() if f > 0) / sites
            if best is None or err < best[0] - 1e-12:
                best = (err, k)
        return self._most_cubic_shape(struct, best[1])

    @staticmethod
    def _integer_counts_from_fractions(fractions: Dict[str, float], n_sites: int) -> Dict[str, int]:
        """Largest-remainder conversion of fractional occupancies to integer counts."""
        positive = {str(sym): max(0.0, float(frac)) for sym, frac in fractions.items() if float(frac) > 0.0}
        if n_sites <= 0 or not positive:
            raise ValueError("Cannot convert occupancies to counts for an empty sublattice.")
        total_fraction = sum(positive.values())
        if total_fraction <= 0:
            raise ValueError("Occupancy fractions sum to zero.")

        raw = {}
        for sym, frac in positive.items():
            value = frac / total_fraction * n_sites
            nearest = round(value)
            raw[sym] = float(nearest) if abs(value - nearest) < 1e-8 else value

        counts = {sym: int(math.floor(value)) for sym, value in raw.items()}
        remaining = n_sites - sum(counts.values())
        by_remainder = sorted(raw, key=lambda sym: (-(raw[sym] - math.floor(raw[sym])), sym))
        while remaining > 0:
            progressed = False
            for sym in by_remainder:
                if remaining == 0:
                    break
                counts[sym] += 1
                remaining -= 1
                progressed = True
            if not progressed:
                raise ValueError("Could not allocate integer occupancy counts.")
        while remaining < 0:
            progressed = False
            for sym in reversed(by_remainder):
                if remaining == 0:
                    break
                if counts[sym] > 0:
                    counts[sym] -= 1
                    remaining += 1
                    progressed = True
            if not progressed:
                raise ValueError("Could not reconcile integer occupancy counts.")
        return {sym: count for sym, count in counts.items() if count > 0}

    def _run_sqs_ordering(self, template_struct: Structure, composition: Union[Dict[str, int], List[Dict[str, Any]]],
                          sqs_mode: str = 'random', sqs_iterations: int = 100000,
                          sqs_seed: Optional[int] = None, max_results: int = 1) -> List[Tuple[Structure, float]]:
        """Run sqsgenerator on an ordered template and return unique ``(structure, objective)`` pairs.

        SQS (special quasirandom structures) optimize atomic arrangements so that
        short-range pair correlations mimic those of an ideal random solid solution
        within a small periodic cell. This is physically meaningful only when the
        target material really is a disordered alloy; SQS is not a substitute for
        exhaustive ordering enumeration (enumlib), which finds ordered ground-state
        approximants instead. The objective value measures deviation from ideal
        random correlations -- zero is perfect, and small cells often cannot reach it.

        Caveats of the conda-forge 0.4.9 pre-release this is tested against: the
        documented seed is silently ignored in random iteration mode, so seeded
        determinism is instead provided by deterministic template initialization
        plus bounded systematic traversal for small permutation spaces; multi-
        sublattice compositions must use the list-of-dicts form and are run in
        'split' sublattice mode, with untouched host sublattices pinned through
        explicit identity entries.
        """
        import hashlib
        from sqsgenerator import parse_config, optimize, to_pymatgen

        def composition_entries():
            if isinstance(composition, dict):
                entry = {'sites': list(range(template_struct.num_sites))}
                entry.update(composition)
                return [entry]
            return composition

        def resolve_indices(entry, species_template):
            sites = entry.get('sites')
            if isinstance(sites, str):
                return [i for i, site in enumerate(species_template) if site.specie.symbol == sites]
            if isinstance(sites, (list, tuple)):
                if all(isinstance(i, (int, np.integer)) for i in sites):
                    return [int(i) for i in sites]
                labels = set(str(s) for s in sites)
                return [i for i, site in enumerate(species_template) if site.specie.symbol in labels]
            raise ValueError(f"Unsupported sqsgenerator sites specification: {sites!r}")

        # This 0.4.9 pre-release silently accepts but does not honor a seed for
        # random shuffling. For seeded single-sublattice runs, use a bounded
        # systematic traversal instead: deterministic, still sqsgenerator, and
        # capped at sqs_iterations through the callback below.
        entries = composition_entries()
        iter_mode = sqs_mode if sqs_mode in ('random', 'systematic') else 'random'

        # Resolve species-based sublattice selectors against the pristine template
        # before any seeded redistribution. Explicit indices are necessary once the
        # template already contains dopants (otherwise "sites": "Cs" would select
        # only the still-Cs positions rather than the original Cs sublattice).
        resolved_entries = []
        for entry in entries:
            indices = resolve_indices(entry, template_struct)
            counts = {str(k): int(v) for k, v in entry.items() if k != 'sites' and int(v) > 0}
            if sum(counts.values()) != len(indices):
                raise ValueError(
                    f"SQS composition supplies {sum(counts.values())} atoms for {len(indices)} selected sites."
                )
            resolved_entries.append((indices, counts))

        total_permutations = None
        seeded_systematic = False
        if sqs_seed is not None and len(resolved_entries) == 1:
            indices, seed_counts = resolved_entries[0]
            total_permutations = math.factorial(len(indices))
            for count in seed_counts.values():
                total_permutations //= math.factorial(count)
            # Systematic mode materializes the permutation space in this
            # pre-release, so use it only for small spaces where deterministic
            # seeded behavior is affordable.
            seeded_systematic = total_permutations <= 100_000
            if seeded_systematic:
                iter_mode = 'systematic'

        normalized_entries = []
        for indices, counts in resolved_entries:
            normalized = {'sites': indices}
            normalized.update(counts)
            normalized_entries.append(normalized)
        config_composition = composition if isinstance(composition, dict) else normalized_entries

        if sqs_seed is not None:
            rng = random.Random(int(sqs_seed))
            seeded_template = template_struct.copy()
            for indices, counts in resolved_entries:
                atom_pool = []
                for symbol, count in counts.items():
                    atom_pool.extend([symbol] * count)
                rng.shuffle(atom_pool)
                for index, symbol in zip(indices, atom_pool):
                    seeded_template.replace(index, symbol)
            template_struct = seeded_template

        config_dict = {
            'structure': {
                'lattice': template_struct.lattice.matrix.tolist(),
                'coords': [site.frac_coords.tolist() for site in template_struct.sites],
                'species': [site.specie.symbol for site in template_struct.sites],
            },
            'iterations': int(sqs_iterations),
            'max_results_per_objective': max(int(max_results), 10),
            'iteration_mode': iter_mode,
            'shell_weights': {1: 1.0},
            'composition': config_composition,
        }
        if isinstance(config_composition, list) and len(config_composition) > 1:
            config_dict['sublattice_mode'] = 'split'
        if sqs_seed is not None:
            config_dict['seed'] = int(sqs_seed)
            config_dict['thread_config'] = [1]

        callback = None
        if seeded_systematic:
            # Systematic mode otherwise ignores ``iterations`` and scans the full
            # combinatorial space. Small chunks let us stop deterministically at
            # the requested work budget (with at most one chunk of overshoot).
            chunk_size = max(1, min(256, int(sqs_iterations), int(total_permutations)))
            config_dict['chunk_size'] = chunk_size

            def stop_at_iteration_budget(ctx):
                if ctx.statistics.finished >= int(sqs_iterations):
                    ctx.stop()

            callback = stop_at_iteration_budget

        parsed = parse_config(config_dict)
        if hasattr(parsed, 'msg'):
            raise ValueError(f"sqsgenerator parse error on key '{parsed.key}': {parsed.msg}")

        result_pack = optimize(parsed, callback=callback) if callback is not None else optimize(parsed)
        results = []
        seen_sequences = set()
        for obj_val, solutions in result_pack:
            objective_results = []
            for solution in solutions:
                struct_raw = solution.structure() if callable(solution.structure) else solution.structure
                struct = to_pymatgen(struct_raw)
                sequence = tuple(site.specie.symbol for site in struct)
                if sequence in seen_sequences:
                    continue
                seen_sequences.add(sequence)
                objective = getattr(solution, 'objective', obj_val)
                if sqs_seed is not None:
                    sequence_key = hashlib.sha256(
                        (str(int(sqs_seed)) + ':' + repr(sequence)).encode('utf-8')
                    ).hexdigest()
                else:
                    sequence_key = ''
                objective_results.append((sequence_key, struct, float(objective)))

            if sqs_seed is not None:
                objective_results.sort(key=lambda item: item[0])
            for _sequence_key, struct, objective in objective_results:
                results.append((struct, objective))
                if len(results) >= max_results:
                    return results

        if not results:
            raise ValueError("SQS optimization returned an empty result pack.")
        return results

    def _generate_doped_structure(self, base_entry: Dict[str, Any], major_elements: List[Element], target_comp: Composition,
                                  min_atoms: int = 20, randomize_scaling: bool = False, symmetrize: bool = False, top_k: int = 1,
                                  sqs: bool = False, sqs_mode: str = 'random', sqs_iterations: int = 100000,
                                  sqs_seed: Optional[int] = None, output_disordered: bool = False,
                                  site_map: Optional[Dict[str, Any]] = None,
                                  max_atoms: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
        """
        Generates doped supercell. Handles 1->N element mapping (Solid Solution Base).

        Cell size: the smallest cell that makes the composition exact, up to max_atoms
        (default MAX_ATOMS, counting interstitials too); if none exists, the cell up to that
        limit with the closest composition, where every target element keeps at least one
        atom (a dopant too dilute for the cell is raised to one atom and flagged by
        _finalize_candidates as 'dopant_concentration_raised' instead of being dropped).

        Ordering of the mixed (substituted) sublattices is controlled by mutually
        exclusive options that produce physically different objects:

        - ``symmetrize``: enumlib enumeration per host sublattice, ranked by Ewald
          energy. Exhaustive and deterministic; yields ordered ground-state-like
          arrangements. Combinatorially explosive, so it is capped upfront
          (MAX_COMBINATIONS raw configurations) and time-bounded
          (ENUMLIB_SYMMETRIZE_TIMEOUT_MINUTES).
        - ``sqs``: sqsgenerator quasirandom ordering. Models a random solid
          solution's short-range correlations; appropriate only for disordered
          alloys. Iteration budget via ``sqs_iterations``.
        - neither: Farthest-Point Sampling spreads dopants as far apart as possible.
          Fast and deterministic, but neither ordered nor random -- it is an
          artificially anti-clustered arrangement and should be read as such.
        - ``output_disordered``: skips ordering entirely and writes fractional site
          occupancies matching the target composition exactly. Partially occupied
          sites are not valid input for relaxation or DFT; use for statistics,
          featurization, or as input to external ordering workflows.
        """
        base_struct = base_entry['structure']
        
        # 1. Base Structure Transmutation
        base_elements = sorted(base_struct.composition.elements, key=lambda e: e.X)
        major_elements_sorted = sorted(major_elements, key=lambda e: e.X)
        species_map = {}
        
        self._debug(f"[DEBUG] Doping: Mapping Target Major {major_elements_sorted} -> Base Sites {base_elements}")

        if len(base_elements) == len(major_elements_sorted):
            species_map = {p: t for p, t in zip(base_elements, major_elements_sorted)}
        elif len(base_elements) == 1:
            target_amounts = target_comp.get_el_amt_dict()
            target_majors = [el for el in major_elements_sorted if target_amounts.get(getattr(el, 'symbol', str(el)), 0) > 0]
            primary = max(target_majors or major_elements_sorted,
                          key=lambda el: target_amounts.get(getattr(el, 'symbol', str(el)), 0.0))
            self._debug(f"[DEBUG] Doping: Single-site base mapped to majority element {primary.symbol}.")
            species_map = {base_elements[0]: primary}
        else:
            self._debug(f"[DEBUG] Doping: Complex mismatch. Attempting naive mapping.")
            for i, base_el in enumerate(base_elements):
                if i < len(major_elements_sorted):
                    species_map[base_el] = major_elements_sorted[i]
        
        try:
            transmuted_base = base_struct.copy()
            transmuted_base.replace_species(species_map)
        except ValueError:
            self._debug(f"[DEBUG] Doping: Transmutation failed.")
            return None

        def majority_species(site):
            if len(site.species) == 1:
                return next(iter(site.species))
            return max(site.species, key=site.species.get)

        host_elements = sorted(transmuted_base.composition.elements, key=lambda e: e.X)
        hosts_by_symbol = {getattr(h, 'symbol', str(h)): h for h in host_elements}
        host_radii = [float(e.atomic_radius) for e in host_elements if e.atomic_radius]
        host_radius = float(np.mean(host_radii)) if host_radii else 1.5

        def is_interstitial_element(dopant):
            if dopant.symbol in hosts_by_symbol:
                return False
            assignment = (site_map or {}).get(dopant.symbol)
            # Explicit request (used by the host route for elements written on top of whole
            # host sites, e.g. the Yb filler in Yb0.2Co4Sb12, whose large radius would
            # otherwise make the radius test below choose substitution).
            if assignment == 'interstitial':
                return True
            if isinstance(assignment, str) and assignment in hosts_by_symbol:
                return False
            if isinstance(assignment, dict) and all(s in hosts_by_symbol for s in assignment):
                return False
            if any(getattr(h, 'group', -1) == getattr(dopant, 'group', -2) for h in host_elements):
                return False
            d_radius = float(dopant.atomic_radius or host_radius)
            return d_radius / host_radius < 0.65

        total_atoms_target = sum(target_comp.values())
        fractions = {e: target_comp.get(e)/total_atoms_target for e in target_comp.elements}
        interstitial_elements = {e for e in target_comp.elements if is_interstitial_element(e)}
        f_int = sum(fractions[e] for e in interstitial_elements)
        if f_int >= 1.0:
            interstitial_elements = set()
            f_int = 0.0
        lattice_scale = 1.0 - f_int
        lattice_fractions = {e: fractions[e] / lattice_scale for e in target_comp.elements}
        lattice_elements = [e for e in target_comp.elements if e not in interstitial_elements]

        # 2. Scaling Logic. Interstitials are counted relative to the final lattice-site
        # population, so use lattice-normalized fractions throughout.
        valid_fractions = [f for f in lattice_fractions.values() if f > 0]
        min_fraction = min(valid_fractions) if valid_fractions else 1.0
        needed_atoms = int(math.ceil(1.0 / min_fraction))
        # Lattice sites allowed so that lattice + interstitials stays within the atom limit.
        atom_cap = self.MAX_ATOMS if max_atoms is None else max_atoms
        lattice_cap = max(1, int(math.floor(atom_cap / (1.0 + sum(lattice_fractions[e] for e in interstitial_elements)))))
        if sqs:
            # A single minority atom per sublattice leaves no pair correlations to
            # optimize, and tiny cells can fail inside sqsgenerator outright, so
            # scale up until the rarest lattice species is non-trivial. This only
            # raises the floor; larger user min_atoms still win, and MAX_ATOMS caps it.
            sqs_needed = int(math.ceil(SQS_MINORITY_ATOM_TARGET / min_fraction))
            if sqs_needed > lattice_cap:
                print(f"[WARNING] SQS minority target would require {sqs_needed} lattice atoms, "
                      f"beyond --max-atoms ({atom_cap}); correlations will be underresolved.")
                sqs_needed = lattice_cap
            needed_atoms = max(needed_atoms, sqs_needed)
        target_cluster_size = max(needed_atoms, min_atoms)
        target_cluster_size = min(target_cluster_size, lattice_cap)

        current_size = transmuted_base.num_sites
        pieces = dict(lattice_fractions)
        for el in target_comp.elements:
            split = (site_map or {}).get(el.symbol)
            if isinstance(split, dict):
                total_w = sum(split.values())
                pieces.update({(el, h): lattice_fractions[el] * w / total_w for h, w in split.items()})
        commensurate = None
        if not randomize_scaling:
            # Exact cell from the requested floor upward; if a min_atoms floor above the
            # exact sizes or the atom limit leaves none, the closest composition within
            # the limit (every element kept, dilute ones raised to one atom).
            commensurate = (self._commensurate_scaling(transmuted_base, pieces, target_cluster_size, lattice_cap)
                            or self._closest_supercell(transmuted_base, pieces, target_cluster_size, lattice_cap))

        if commensurate:
            scaling_matrix = commensurate
        elif target_cluster_size > current_size:
            # --- SMART CUBIC SCALING WITH RANDOMIZATION ---
            a, b, c = transmuted_base.lattice.abc
            target_volume = (target_cluster_size / current_size) * transmuted_base.volume
            ideal_edge = target_volume ** (1/3)
            
            scale_a = max(1, int(round(ideal_edge / a)))
            scale_b = max(1, int(round(ideal_edge / b)))
            scale_c = max(1, int(round(ideal_edge / c)))
            
            while (scale_a * scale_b * scale_c * current_size) < target_cluster_size:
                current_edges = [scale_a * a, scale_b * b, scale_c * c]
                min_idx = current_edges.index(min(current_edges))
                if min_idx == 0: scale_a += 1
                elif min_idx == 1: scale_b += 1
                else: scale_c += 1
                
            if randomize_scaling:
                scale_a += random.randint(0, 1)
                scale_b += random.randint(0, 1)
                scale_c += random.randint(0, 1)
            # Rounding the edges up can overshoot the atom limit (a 1,536-atom cell for a
            # 1,200 limit); shrink the longest repeated edge until the cell fits.
            scales = [scale_a, scale_b, scale_c]
            while scales[0] * scales[1] * scales[2] * current_size > lattice_cap and max(scales) > 1:
                longest = max((i for i in range(3) if scales[i] > 1), key=lambda i: scales[i] * (a, b, c)[i])
                scales[longest] -= 1
            scaling_matrix = scales
        else:
            scaling_matrix = [1, 1, 1]
            
        self._debug(f"[DEBUG] Doping: Scaling base {scaling_matrix} to approx {target_cluster_size} lattice atoms.")
        
        supercell = transmuted_base.copy()
        supercell.make_supercell(scaling_matrix)

        if supercell.composition.reduced_composition == target_comp.reduced_composition:
            self._debug("[DEBUG] Exact composition match detected. Bypassing targeted substitution.")
            return [{
                'structure': supercell,
                'id': f"doped_from_{base_entry.get('id', 'unknown')}",
                'parent_id': base_entry.get('id'),
                'parent_formula': base_entry.get('reduced_formula'),
                'parent_space_group': base_entry.get('parent_space_group', 'Unknown'),
                'energy_per_atom': None,
                'method': 'Exact Match (Unmodified Supercell)'
            }]
        
        # 3. Targeted Doping & Substitution Logic
        total_sites = supercell.num_sites
        goal_counts = {e: int(round(lattice_fractions[e] * total_sites)) for e in target_comp.elements}
        # Every element of the target keeps at least one atom: when the cell (capped by the
        # atom limit) is too small for a dilute dopant, the dopant is raised to one atom
        # rather than silently dropped (Bi0.001 in Mg2Si0.999Bi0.001 used to vanish from a
        # 1,344-atom cell). The raise is reported by _finalize_candidates.
        for e in target_comp.elements:
            if lattice_fractions[e] > 0 and goal_counts[e] == 0:
                goal_counts[e] = 1

        lattice_goal_sum = sum(goal_counts[e] for e in lattice_elements)
        diff = total_sites - lattice_goal_sum
        if diff and lattice_elements:
            most_abundant = max(lattice_elements, key=lambda e: lattice_fractions[e])
            goal_counts[most_abundant] += diff

        site_hosts = [majority_species(site) for site in supercell]
        host_totals = {h: 0 for h in host_elements}
        exact_counts = {e: 0 for e in target_comp.elements}
        target_by_symbol = {e.symbol: e for e in target_comp.elements}
        target_objects = set(target_comp.elements)
        for host in site_hosts:
            host_totals[host] = host_totals.get(host, 0) + 1
            if host in target_objects:
                exact_counts[host] += 1

        # Sites already occupied by the right ordered element are not available for
        # substitution. Oxidation-decorated species are not exact target elements, so
        # those sites remain available and are rewritten as ordered Elements.
        excess_hosts = {}
        for host in host_elements:
            total = host_totals.get(host, 0)
            target_el = target_by_symbol.get(getattr(host, 'symbol', str(host)))
            correct = 0
            if target_el is not None and host == target_el:
                correct = min(total, goal_counts.get(target_el, 0))
            excess = total - correct
            if excess > 0:
                excess_hosts[host] = excess

        substitution_tasks = []
        interstitial_tasks = []

        def positive_excess_hosts():
            return [h for h in host_elements if excess_hosts.get(h, 0) > 0]

        for dopant in target_comp.elements:
            count = goal_counts.get(dopant, 0) - exact_counts.get(dopant, 0)
            if count <= 0:
                continue
            if dopant in interstitial_elements:
                d_radius = float(dopant.atomic_radius or host_radius)
                self._debug(f"[DEBUG] Doping: Element {dopant.symbol} (r={d_radius:.3f} Å) is INTERSTITIAL (Ratio: {d_radius / host_radius:.2f})")
                interstitial_tasks.extend([dopant] * count)
                continue

            split = (site_map or {}).get(dopant.symbol)
            if isinstance(split, dict) and all(s in hosts_by_symbol for s in split):
                total_w = sum(split.values())
                left = count
                for j, (sym, w) in enumerate(split.items()):
                    n = left if j == len(split) - 1 else int(round(count * w / total_w))
                    left -= n
                    if n <= 0:
                        continue
                    host = hosts_by_symbol[sym]
                    excess_hosts[host] = excess_hosts.get(host, 0) - n
                    substitution_tasks.append((dopant, host, n))
                    self._debug(f"[DEBUG] Doping: {n} {dopant.symbol} -> {sym} (split site_map).")
                continue

            forced = [h for h in host_elements if isinstance(split, str) and split == getattr(h, 'symbol', str(h))]
            available = positive_excess_hosts()
            same_group_hosts = [h for h in available if getattr(h, 'group', -1) == getattr(dopant, 'group', -2)]
            
            if forced:
                target_host = forced[0]
                excess_hosts.setdefault(target_host, 0)
                self._debug(f"[DEBUG] Doping: {dopant.symbol} -> {target_host} (site_map).")
            elif same_group_hosts:
                target_host = same_group_hosts[0]
                self._debug(f"[DEBUG] Doping: {dopant.symbol} shares a group with {target_host.symbol}. Forcing SUBSTITUTIONAL.")
            elif available:
                target_host = min(available, key=lambda h: abs(h.X - dopant.X))
                self._debug(f"[DEBUG] Doping: Element {dopant.symbol} is SUBSTITUTIONAL. Target: {target_host.symbol} (closest electronegativity).")
            else:
                target_host = min(host_elements, key=lambda h: abs(h.X - dopant.X))
                excess_hosts.setdefault(target_host, 0)
                print(f"[WARNING] No excess host sites remain for {dopant.symbol}; using {target_host.symbol} as a fallback.")

            if forced:
                excess_hosts[target_host] -= count
                substitution_tasks.append((dopant, target_host, count))
            else:
                remaining = count
                fallback_hosts = sorted(
                    [h for h in positive_excess_hosts() if h != target_host],
                    key=lambda h: (getattr(h, 'group', -1) != getattr(dopant, 'group', -2), abs(h.X - dopant.X))
                )
                for host in [target_host] + fallback_hosts:
                    capacity = max(0, excess_hosts.get(host, 0))
                    n = min(remaining, capacity)
                    if n <= 0:
                        continue
                    excess_hosts[host] -= n
                    substitution_tasks.append((dopant, host, n))
                    remaining -= n
                    if n != count:
                        self._debug(f"[DEBUG] Doping: {n} {dopant.symbol} -> {host.symbol} (capacity-limited).")
                    if remaining == 0:
                        break
                if remaining:
                    excess_hosts[target_host] -= remaining
                    substitution_tasks.append((dopant, target_host, remaining))
                    print(f"[WARNING] Insufficient excess host capacity for {dopant.symbol}; composition may be approximate.")

        # 5. Targeted Substitution (Symmetrized, SQS, or Farthest-Point)
        if substitution_tasks:
            symmetrize_success = False
            sqs_success = False
            
            # Group substitutions by host to handle multiple dopants on the same site type
            host_to_mix = defaultdict(dict)
            for dopant, host, count in substitution_tasks:
                host_to_mix[host][dopant] = count

            if output_disordered:
                self._debug("[DEBUG] Doping: Returning fractional-occupancy structure (output_disordered=True)...")
                disordered_supercell = supercell.copy()
                for host, dopant_counts in host_to_mix.items():
                    candidate_sites = [i for i, site_host in enumerate(site_hosts) if site_host == host]
                    n_host_sites = len(candidate_sites)
                    total_dopants = sum(dopant_counts.values())
                    remaining_host = n_host_sites - total_dopants
                    if n_host_sites == 0 or remaining_host < 0:
                        raise ValueError(
                            f"Cannot represent {total_dopants} dopants on {n_host_sites} {host.symbol} sites."
                        )

                    mix_dict = {}
                    if remaining_host > 0:
                        mix_dict[host.symbol] = remaining_host / n_host_sites
                    for dopant, count in dopant_counts.items():
                        if count > 0:
                            mix_dict[dopant.symbol] = count / n_host_sites
                    occupancy_sum = sum(mix_dict.values())
                    if abs(occupancy_sum - 1.0) > 1e-8:
                        raise ValueError(f"Fractional occupancies on {host.symbol} sum to {occupancy_sum}, not 1.")
                    for site_idx in candidate_sites:
                        disordered_supercell.replace(site_idx, mix_dict)

                if interstitial_tasks:
                    disordered_supercell = self._insert_interstitials(disordered_supercell, interstitial_tasks)

                mismatch = self._composition_l1_mismatch(target_comp, disordered_supercell.composition)
                if mismatch > 1e-8:
                    print(f"[WARNING] Disordered-output composition differs from target (L1 mismatch: {mismatch:.4f}).")

                method = 'Doping (Disordered Occupancy)'
                if interstitial_tasks:
                    method += '; Interstitials Ordered'
                return [{
                    'structure': disordered_supercell,
                    'id': f"doped_from_{base_entry.get('id', 'unknown')}_disordered",
                    'parent_id': base_entry.get('id'),
                    'parent_formula': base_entry.get('reduced_formula'),
                    'parent_space_group': base_entry.get('parent_space_group', 'Unknown'),
                    'energy_per_atom': None,
                    'method': method,
                    'disordered_occupancy': True,
                }]

            if symmetrize:
                self._debug(f"[DEBUG] Doping: Applying sequential symmetry-preserving enumeration (symmetrize=True)...")
                
                # --- UPFRONT COMBINATORIAL CHECK ---
                # Skip enumeration when the raw configuration count is explosive;
                # the timeout passed to EnumerateStructureTransformation bounds the rest.
                MAX_COMBINATIONS = 200_000 
                space_too_large = False
                
                for host, dopant_counts in host_to_mix.items():
                    # Count how many sites this host occupies in the pristine supercell
                    n_sites = sum(1 for site in supercell if max(site.species, key=site.species.get) == host)
                    
                    # Calculate the multinomial combinations
                    comb = 1
                    n_rem = n_sites
                    for dopant, count in dopant_counts.items():
                        if count > 0 and n_rem >= count:
                            comb *= math.comb(n_rem, count)
                            n_rem -= count
                            
                    self._debug(f"[DEBUG] Doping: Sublattice {host.symbol} has ~{comb:,} theoretical combinations.")
                    
                    if comb > MAX_COMBINATIONS:
                        print(f"[WARNING] Sublattice {host.symbol} exceeds enumeration threshold ({comb:,} > {MAX_COMBINATIONS:,}).")
                        space_too_large = True
                        break
                
                # Decide whether to enumerate or immediately bail to FPS
                if space_too_large:
                    self._debug("[DEBUG] Bypassing enumlib to prevent hanging. Forcing Farthest-Point Sampling fallback.")
                    symmetrize_success = False
                else:
                    # Start with a list containing just the pristine ordered supercell
                    current_candidates = [supercell.copy()]
                    
                    try:
                        # Process one host sublattice at a time (Sequential Doping)
                        for host_idx, (host, dopant_counts) in enumerate(host_to_mix.items()):
                            self._debug(f"[DEBUG] Doping: Enumerating substitutions for host {host.symbol}...")
                            next_candidates = []

                            # Keep a small beam width for intermediate steps to prevent branching explosion.
                            # Only expand to the full top_k on the final sublattice.
                            is_last_host = (host_idx == len(host_to_mix) - 1)
                            beam_width = top_k if is_last_host else min(3, top_k)

                            for current_struct in current_candidates:
                                disordered_step = current_struct.copy()

                                # 1. Gather sites for the CURRENT host only
                                candidate_sites = [
                                    i for i, site in enumerate(disordered_step) 
                                    if max(site.species, key=site.species.get) == host
                                ]
                                total_sites = len(candidate_sites)

                                if total_sites == 0:
                                    next_candidates.append(current_struct)
                                    continue

                                total_dopants = sum(dopant_counts.values())
                                remaining_host = max(0, total_sites - total_dopants)

                                # 2. Create fractional composition for these specific sites
                                mix_dict = {host.symbol: remaining_host / total_sites}
                                for dopant, count in dopant_counts.items():
                                    mix_dict[dopant.symbol] = count / total_sites

                                # 3. Apply fractions ONLY to the current host's sites
                                for site_idx in candidate_sites:
                                    disordered_step.replace(site_idx, mix_dict)

                                # 4. Enumerate this specific sublattice
                                est = EnumerateStructureTransformation(max_cell_size=1, min_cell_size=1,
                                                                       timeout=ENUMLIB_SYMMETRIZE_TIMEOUT_MINUTES)
                                ordered_list = est.apply_transformation(disordered_step, return_ranked_list=beam_width)

                                if ordered_list:
                                    for d in ordered_list:
                                        next_candidates.append(d['structure'])
                                else:
                                    next_candidates.append(current_struct)

                            # Keep only the best structures for the next sublattice step
                            current_candidates = next_candidates[:top_k]

                        # Finalize the sequentially enumerated candidates
                        if current_candidates:
                            symmetrize_success = True
                            enumerated_candidates = []
                            for rank, struct in enumerate(current_candidates):
                                enumerated_candidates.append({
                                    'structure': struct,
                                    'id': f"doped_from_{base_entry.get('id', 'unknown')}_enum_{rank+1}",
                                    'parent_id': base_entry.get('id'),
                                    'parent_formula': base_entry.get('reduced_formula'),
                                    'parent_space_group': base_entry.get('parent_space_group', 'Unknown'),
                                    'energy_per_atom': None,
                                    'method': 'Sequential Symmetrized Enumeration'
                                })
                            return enumerated_candidates
                        else:
                            raise ValueError("Sequential enumeration returned an empty list.")

                    except Exception as e:
                        print(f"[WARNING] Sequential enumeration failed: {e}. Falling back to Farthest-Point Sampling.")
                        symmetrize_success = False
            # 
            elif sqs:
                self._debug(f"[DEBUG] Doping: Applying SQS generation ({sqs_iterations:,} iterations)...")
                try:
                    # 1. Clean the supercell so it only has 100% pure sites
                    clean_supercell = supercell.copy()
                    for i, site in enumerate(clean_supercell):
                        host_el = max(site.species, key=site.species.get)
                        clean_supercell.replace(i, host_el)

                    site_species = [site.specie.symbol for site in clean_supercell.sites]
                    unique_parent_species = set(site_species)

                    # 2. Build the sqsgenerator composition. Multi-sublattice parents use
                    # the 0.5-style list-of-dicts format; identity entries pin untouched
                    # sublattices and enable split-mode optimization.
                    if len(host_to_mix) == 1 and len(unique_parent_species) == 1:
                        host = list(host_to_mix.keys())[0]
                        dopant_counts = host_to_mix[host]
                        n_sites = len(site_species)
                        total_dopants = sum(dopant_counts.values())
                        rem_host = n_sites - total_dopants
                        if rem_host < 0:
                            raise ValueError(
                                f"SQS composition invalid: {total_dopants} dopants for {n_sites} {host.symbol} sites."
                            )
                        sqs_composition = {}
                        if rem_host > 0:
                            sqs_composition[host.symbol] = int(rem_host)
                        for dopant, count in dopant_counts.items():
                            if count > 0:
                                sqs_composition[dopant.symbol] = int(count)
                    else:
                        sqs_composition = []
                        for host in host_elements:
                            n_sites = sum(1 for sym in site_species if sym == host.symbol)
                            if n_sites == 0:
                                continue
                            dopant_counts = host_to_mix.get(host, {})
                            total_dopants = sum(dopant_counts.values())
                            rem_host = n_sites - total_dopants
                            if rem_host < 0:
                                raise ValueError(
                                    f"SQS composition invalid: {total_dopants} dopants for {n_sites} {host.symbol} sites."
                                )
                            sublattice_comp = {'sites': host.symbol}
                            if rem_host > 0:
                                sublattice_comp[host.symbol] = int(rem_host)
                            for dopant, count in dopant_counts.items():
                                if count > 0:
                                    sublattice_comp[dopant.symbol] = int(count)
                            entry_total = sum(v for k, v in sublattice_comp.items() if k != 'sites')
                            if entry_total != n_sites:
                                raise ValueError(
                                    f"SQS composition invalid on {host.symbol}: {entry_total} atoms for {n_sites} sites."
                                )
                            sqs_composition.append(sublattice_comp)

                    sqs_results = self._run_sqs_ordering(
                        clean_supercell,
                        sqs_composition,
                        sqs_mode=sqs_mode,
                        sqs_iterations=sqs_iterations,
                        sqs_seed=sqs_seed,
                        max_results=top_k,
                    )

                    sqs_candidates = []
                    for rank, (struct, obj_val) in enumerate(sqs_results, start=1):
                        # Handle Interstitials sequentially AFTER SQS maps the substitutional lattice
                        if interstitial_tasks:
                            struct = self._insert_interstitials(struct, interstitial_tasks)

                        sqs_candidates.append({
                            'structure': struct,
                            'id': f"doped_from_{base_entry.get('id', 'unknown')}_sqs_{rank}",
                            'parent_id': base_entry.get('id'),
                            'parent_formula': base_entry.get('reduced_formula'),
                            'parent_space_group': base_entry.get('parent_space_group', 'Unknown'),
                            'energy_per_atom': None,
                            'method': f'SQS Generation (Obj: {obj_val:.4f})' + (' + Interstitials' if interstitial_tasks else '')
                        })

                    sqs_success = True
                    return sqs_candidates

                except Exception as e:
                    print(f"[WARNING] SQS generation failed ({type(e).__name__}: {e}). Falling back to Farthest-Point Sampling.")
                    sqs_success = False

            # Farthest-Point Sampling Fallback (runs if --symmetrize/sqs omitted OR if they fail)
            if not symmetrize_success and not sqs_success:
                self._debug(f"[DEBUG] Doping: Applying targeted farthest-point substitution to generate {top_k} candidates...")
                fps_candidates = []
                
                # Generate 'top_k' distinct structures
                for attempt in range(top_k):
                    # ALWAYS START WITH A FRESH COPY OF THE PRISTINE SUPERCELL
                    current_supercell = supercell.copy()
                    dist_matrix = current_supercell.distance_matrix
                    replaced_sites = set()
                    
                    for dopant, host, count in substitution_tasks:
                        candidate_sites = [
                            i for i, site_host in enumerate(site_hosts)
                            if site_host == host and i not in replaced_sites
                        ]

                        # INTENTIONAL pseudo-randomness for MLIP diversity:
                        # By resetting placed_sites for each new dopant species, we force atoms of the 
                        # *same* element to maximize distance (preventing unphysical mono-element clumps), 
                        # while allowing *different* elements to randomly cluster. This creates diverse 
                        # local coordination environments across the top_k structures for the MLIP to evaluate.
                        placed_sites = []
                        cand_mask = np.zeros(len(current_supercell), dtype=bool)
                        cand_mask[candidate_sites] = True
                        min_dists = np.full(len(current_supercell), np.inf, dtype=float)
                        
                        for _ in range(count):
                            avail = np.flatnonzero(cand_mask)
                            if avail.size == 0:
                                print(f"[WARNING] Not enough {host.symbol} sites to substitute with {dopant.symbol}!")
                                break
                                
                            if not placed_sites:
                                # Randomizing the first site ensures every 'attempt' yields a totally different overall configuration
                                chosen_site = int(random.choice(avail.tolist()))
                            else:
                                chosen_site = int(avail[int(np.argmax(min_dists[avail]))])
                                
                            current_supercell.replace(chosen_site, dopant)
                            placed_sites.append(chosen_site)
                            replaced_sites.add(chosen_site)
                            cand_mask[chosen_site] = False
                            np.minimum(min_dists, dist_matrix[:, chosen_site], out=min_dists)        

                    # Handle Interstitials if they exist
                    if interstitial_tasks:
                        current_supercell = self._insert_interstitials(current_supercell, interstitial_tasks)

                    # Save the candidate
                    fps_candidates.append({
                        'structure': current_supercell,
                        'id': f"doped_from_{base_entry.get('id', 'unknown')}_fps_{attempt+1}",
                        'parent_id': base_entry.get('id'),
                        'parent_formula': base_entry.get('reduced_formula'),
                        'parent_space_group': base_entry.get('parent_space_group', 'Unknown'),
                        'energy_per_atom': None,
                        'method': 'Doping (Interstitial FPS)' if interstitial_tasks else 'Doping (Substitutional FPS)'
                    })
                    
                return fps_candidates
        # 6. Interstitial-Only Insertion (Runs if there were NO substitution tasks)
        if interstitial_tasks:
            self._debug(f"[DEBUG] Doping: Applying interstitial insertion to generate {top_k} candidates...")
            interstitial_candidates = []
            
            for attempt in range(top_k):
                current_supercell = supercell.copy()
                current_supercell = self._insert_interstitials(current_supercell, interstitial_tasks)
                
                interstitial_candidates.append({
                    'structure': current_supercell,
                    'id': f"doped_from_{base_entry.get('id', 'unknown')}_interstitial_{attempt+1}",
                    'parent_id': base_entry.get('id'),
                    'parent_formula': base_entry.get('reduced_formula'),
                    'parent_space_group': base_entry.get('parent_space_group', 'Unknown'),
                    'energy_per_atom': None,
                    'method': 'Doping (Interstitial Only)'
                })
            return interstitial_candidates
            
        # 7. Failsafe Return (If no dopants or interstitials were somehow processed)
        return [{
            'structure': supercell,
            'id': f"doped_from_{base_entry.get('id', 'unknown')}",
            'parent_id': base_entry.get('id'),
            'parent_formula': base_entry.get('reduced_formula'),
            'parent_space_group': base_entry.get('parent_space_group', 'Unknown'),
            'energy_per_atom': None,
            'method': 'Doping (Unmodified)'
        }] 
    
    def _insert_interstitials(self, struct: Structure, species_list: List[Element]) -> Structure:
        """
        Inserts atoms into voids using Monte Carlo sampling with decaying distance thresholds.
        
        This method attempts to place interstitial atoms in void spaces within the crystal structure.
        It uses a hierarchical approach with progressively smaller distance thresholds to find suitable
        insertion points, falling back to random placement if no void is found.
        
        Args:
            struct: The pymatgen Structure object to modify
            species_list: List of Element objects to insert as interstitials
            
        Returns:
            The modified Structure with interstitial atoms added
            
        Raises:
            No explicit exceptions raised, but may propagate pymatgen errors
        """
        self._debug(f"[DEBUG] Interstitial Insertion: Starting with {len(species_list)} species to insert into structure with {struct.num_sites} sites.")
        
        # Input validation
        if not species_list:
            self._debug("[DEBUG] Interstitial Insertion: No species to insert, returning original structure.")
            return struct
        
        if struct.num_sites == 0:
            print("[WARNING] Interstitial Insertion: Structure has no sites, cannot determine voids.")
            # Still proceed with fallback insertion
        
        matrix = struct.lattice.matrix
        if matrix is None:
            raise ValueError("Structure lattice matrix is None")
        
        # Thresholds: Ideal -> Tight -> Forced (progressively smaller voids)
        THRESHOLDS = [1.1, 0.9, 0.7, 0.5]
        MAX_ATTEMPTS_PER_THRESHOLD = 100
        
        self._debug(f"[DEBUG] Interstitial Insertion: Using thresholds {THRESHOLDS} for void detection.")
        
        for i, specie in enumerate(species_list):
            self._debug(f"[DEBUG] Interstitial Insertion: Attempting to insert specie {specie.symbol} ({i+1}/{len(species_list)})")
            inserted = False
            
            for threshold in THRESHOLDS:
                self._debug(f"[DEBUG] Interstitial Insertion: Trying threshold {threshold} Å for {specie.symbol}")
                attempts = 0
                for _ in range(MAX_ATTEMPTS_PER_THRESHOLD):
                    attempts += 1
                    rand_frac = np.random.rand(3)
                    cart_point = np.dot(rand_frac, matrix)
                    
                    try:
                        neighbors = struct.get_sites_in_sphere(cart_point, threshold)
                        if not neighbors:
                            struct.append(specie, rand_frac)
                            inserted = True
                            self._debug(f"[DEBUG] Interstitial Insertion: Successfully inserted {specie.symbol} at fractional coords {rand_frac} after {attempts} attempts with threshold {threshold} Å.")
                            break
                    except Exception as e:
                        print(f"[WARNING] Interstitial Insertion: Error during neighbor search: {e}")
                        continue
                        
                if inserted:
                    break
                else:
                    self._debug(f"[DEBUG] Interstitial Insertion: Failed to insert {specie.symbol} with threshold {threshold} Å after {MAX_ATTEMPTS_PER_THRESHOLD} attempts.")
            
            if not inserted:
                # Absolute fallback - random placement regardless of neighbors
                fallback_frac = np.random.rand(3)
                try:
                    struct.append(specie, fallback_frac)
                    self._debug(f"[DEBUG] Interstitial Insertion: Absolute fallback - inserted {specie.symbol} at random fractional coords {fallback_frac}.")
                except Exception as e:
                    print(f"[ERROR] Interstitial Insertion: Failed to append {specie.symbol}: {e}")
                    raise
        
        self._debug(f"[DEBUG] Interstitial Insertion: Completed. Structure now has {struct.num_sites} sites.")
        return struct

    # ------------------------------------------------------------------
    # Exact-match hydration (shared by Strategy 0 and the host route)
    # ------------------------------------------------------------------
    def _sort_database_entries(self, entries: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
        """Order database entries of one formula, best first, and name the rule used.

        LeMat: raw energies are not comparable across sources (see the LeMat block at the
        top of this module); vacuum cells and cross-source outliers were already removed in
        _get_entries, so rank by source-referenced formation energy. Any other library is
        assumed self-consistent: lowest energy per atom first, entries without energy last.
        """
        if getattr(self, 'lemat_curation', False):
            return sorted(entries, key=self._lemat_hf_key), 'lemat_formation_energy_per_atom_first'
        return (sorted(entries, key=lambda x: x.get('energy_per_atom')
                       if x.get('energy_per_atom') is not None else math.inf),
                'lowest_energy_per_atom_first')

    def _exact_match_candidates(self, exact_entries: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """Hydrate the best database entries whose formula equals the target.

        Factored out of Strategy 0 so the host route returns the same objects, with the same
        provenance fields, when a composition written as fractions (Bi0.4Te0.6) turns out to
        be a database compound (Bi2Te3) whose anonymous class the fractional formula misses.
        """
        ordered, selection_label = self._sort_database_entries(exact_entries)
        hydrated_candidates = []
        for rank, e in enumerate(ordered[:top_k * 2], start=1):
            hydrated = self._hydrate_entry(e)
            if hydrated:
                hydrated['method'] = 'Database Exact Match'
                hydrated['exact_candidate_count'] = len(ordered)
                hydrated['exact_candidate_rank'] = rank
                hydrated['exact_candidate_selection'] = selection_label
                hydrated_candidates.append(hydrated)
        return hydrated_candidates

    # ------------------------------------------------------------------
    # Host-first substitution (Strategy H). Rationale: HOST_* block at module top.
    # ------------------------------------------------------------------
    @staticmethod
    def _written_element_order(composition_str: str) -> Dict[str, int]:
        """Position of each element's first appearance in the composition as written.

        pymatgen's Composition discards the order of the input string. When two elements
        that can share a site have exactly equal amounts (Sb1 Bi1 in Cs3SbBiI9, La0.5 Sr0.5
        in La0.5Sr0.5MnO3) nothing in the amounts says which is the host; the order the
        author wrote them in is the only signal, so the first-written element is taken as
        the host. Used only to break such ties; unequal amounts always decide.
        """
        order: Dict[str, int] = {}
        for sym in re.findall(r'[A-Z][a-z]?', composition_str or ''):
            order.setdefault(sym, len(order))
        return order

    @staticmethod
    def _formula_key(formula: Optional[str]) -> Optional[Tuple[Tuple[str, int], ...]]:
        """Order-independent key of an integer formula string ('Cs3I9Sb2' == 'Cs3Sb2I9').

        The host lookup scans whole anonymous classes (ABC3 has ~320k LeMat entries);
        parsing each formula with pymatgen's Composition there costs seconds, a regex
        parse costs microseconds. Returns None for formulas it cannot parse exactly
        (parentheses, fractional amounts), which are then simply not matched.
        """
        if not formula or '(' in formula or '.' in formula:
            return None
        parts = re.findall(r'([A-Z][a-z]?)(\d*)', formula)
        if not parts or ''.join(s + n for s, n in parts) != formula:
            return None
        counts: Dict[str, int] = defaultdict(int)
        for sym, num in parts:
            counts[sym] += int(num) if num else 1
        g = 0
        for v in counts.values():
            g = math.gcd(g, v)
        return tuple(sorted((s, v // g) for s, v in counts.items()))

    @staticmethod
    def _host_merge_penalty(dopant: Element, host: Element) -> Optional[float]:
        """Chemical cost of placing `dopant` on the sites of `host`; None if not allowed.

        Isovalent and similar-electronegativity substitutions are the physically common
        ones (Sn->Pb, Bi->Sb, Se->Te, Nb->Ti), so the cost is the Pauling electronegativity
        difference, minus a credit for the same periodic group. Cations and anion-like
        elements may only swap roles when their electronegativities are nearly equal
        (Te on the Sb site of CoSb3); otherwise the merge is refused, which keeps the
        rule from inventing hosts such as K on a Br site.
        """
        xd, xh = getattr(dopant, 'X', None), getattr(host, 'X', None)
        dx = abs(xd - xh) if (xd is not None and xh is not None
                              and not math.isnan(xd) and not math.isnan(xh)) else 1.0
        if (dopant.symbol in ANION_LIKE) != (host.symbol in ANION_LIKE) and dx > HOST_ROLE_SWITCH_MAX_DX:
            return None
        same_group = getattr(dopant, 'group', -1) == getattr(host, 'group', -2)
        return dx - (HOST_SAME_GROUP_CREDIT if same_group else 0.0)

    @staticmethod
    def _is_fractional_notation(target_comp: Composition) -> bool:
        """True when at least one amount is written as a non-integer (Pb0.95Sn0.05TiO3).

        This is the trigger for the host route: fractional amounts state that elements
        share sites (a doped compound or an alloy). Whole-number formulas name a
        stoichiometric compound and keep the exact-match / transmutation path.
        """
        return any(abs(a - round(a)) > 1e-8 for a in target_comp.values())

    def _host_plans(self, target_comp: Composition, order: Dict[str, int]) -> List[Dict[str, Any]]:
        """All ways of reading a fractional formula as a host with substituted sites, best first.

        A plan maps each dopant element to the host element whose sites it occupies. An
        element can only go on the sites of an element written with at least the same
        amount (Sn0.05 goes on Pb0.95, never the reverse); hosts cannot themselves be
        dopants. After merging, every site total must be a whole number at the written
        scale within HOST_MAX_SITE_DEVIATION; amounts are never rescaled, because the
        written scale is what says which elements share a site (Pb0.95+Sn0.05 = 1 ->
        PbTiO3; Zr0.5+Hf0.5 = 1 -> ZrNiSn). A plan with no merges is allowed and means an
        off-stoichiometric compound (Cu1.98Se -> Cu2Se with Cu vacancies).

        A dopant only goes onto a host whose own written amount is fractional (the host gave
        part of its site up). A dopant above HOST_ROLE_SWITCH_MAX_SHARE of the host amount
        must also be chemically close to it (HOST_MAJOR_MERGE_MAX_DX): otherwise Sb2 was
        merged onto Mg3.5 and Sb1.5 onto Mg3.07, giving elemental Mg hosts.

        Additions (interstitials), at most HOST_MAX_ADDITION_SHARE of the host atoms in
        total and never together with vacancies (a normalized steel Fe0.8 ... C0.1 would
        otherwise read as an Fe site 10 % empty with C on top):
          - an unmerged fractional element may be read as an addition instead of a site of
            its own (Yb0.2Co4Sb12 -> CoSb3 with Yb in the cages; Tl0.7Co4Sn0.75Sb11.25 ->
            CoSb3 with Sn on Sb and Tl added; Na0.02PbTe -> PbTe with added Na, whereas
            Na0.02Pb0.98Te -> Na on Pb);
          - sites written above their whole numbers, beyond what other sites lack, keep the
            whole numbers and the net extra is added (Cu2.04Se -> Cu2Se + 0.04 Cu;
            Mg3.5Sb2 -> Mg3Sb2 + 0.5 Mg). Both the nearest whole number and the one below
            are tried, so an excess beyond HOST_MAX_SITE_DEVIATION is still a reading when
            the deficit to the next whole number is too large to be vacancies. Excess and
            deficit on different sites first compensate each other (antisites).

        Plans are ranked by (1) fewest dopant or addition elements (net added atoms of the
        sites count as one), so a compound that already
        contains every element wins (Ag0.97CuSe -> AgCuSe, not Cu2Se with Ag on Cu);
        (2) fewest additions, so a substitution is preferred to an interstitial reading of
        the same dopant (Gd on Mg in Mg3.5Gd0.03Sb2); (3) smallest total site deviation,
        i.e. fewest vacancies/added atoms (Sn on Pb fills the A site exactly; Sn on Ti would
        leave Pb0.95 and Ti1.05); (4) chemical cost of the merges (_host_merge_penalty);
        (5) written order, for exactly equal amounts only (La0.5Sr0.5MnO3 -> LaMnO3 first,
        SrMnO3 second).
        """
        symbols = [el.symbol for el in target_comp.elements]
        written = {el.symbol: float(target_comp[el]) for el in target_comp.elements}
        elems = {s: Element(s) for s in symbols}

        def is_fractional(s):
            return abs(written[s] - round(written[s])) > 1e-8

        options = {}
        for d in symbols:
            opts = [(None, 0.0, 0)]
            for h in symbols:
                if h == d:
                    continue
                # Substitution means the host gave up part of its site: Pb0.95 + Sn0.05.
                # A host written as a whole number (Co4 in Yb0.2Co4Sb12) gave nothing up, so
                # an element written on top of it is an addition (interstitial/filler), not
                # a substituent; see the interstitial reading below.
                if abs(written[h] - round(written[h])) <= 1e-8:
                    continue
                tie = abs(written[h] - written[d]) <= 1e-9 * max(written[h], written[d])
                if not (written[h] > written[d] or tie):
                    continue
                pen = self._host_merge_penalty(elems[d], elems[h])
                if pen is None:
                    continue
                if ((d in ANION_LIKE) != (h in ANION_LIKE)
                        and written[d] > HOST_ROLE_SWITCH_MAX_SHARE * written[h]):
                    continue
                if written[d] > HOST_ROLE_SWITCH_MAX_SHARE * written[h]:
                    xd, xh = getattr(elems[d], 'X', None), getattr(elems[h], 'X', None)
                    dx = abs(xd - xh) if (xd is not None and xh is not None
                                          and not math.isnan(xd) and not math.isnan(xh)) else 1.0
                    same_group = getattr(elems[d], 'group', -1) == getattr(elems[h], 'group', -2)
                    if dx > HOST_MAJOR_MERGE_MAX_DX and not same_group:
                        continue
                # Equal amounts: either element could be the host; the one written later
                # is the dopant in the preferred reading.
                order_pen = 1 if tie and order.get(h, 10 ** 6) > order.get(d, 10 ** 6) else 0
                opts.append((h, pen, order_pen))
            options[d] = opts

        plans = []
        seen = set()
        for combo in itertools.product(*(options[s] for s in symbols)):
            mapping = {d: h for d, (h, _, _) in zip(symbols, combo) if h is not None}
            if any(h in mapping for h in mapping.values()):
                continue
            totals: Dict[str, float] = defaultdict(float)
            for s in symbols:
                totals[mapping.get(s, s)] += written[s]
            # Unmerged fractional elements may be additions instead of sites of their own.
            addable = [el for el in totals if el not in mapping.values() and is_fractional(el)]
            for n_add in range(len(addable) + 1):
                for added in itertools.combinations(addable, n_add):
                    sites = {el: a for el, a in totals.items() if el not in added}
                    if not sites:
                        continue
                    # Whole number per site: the nearest one, or the one below (rest added).
                    choices = []
                    for el, a in sites.items():
                        near, low = int(math.floor(a + 0.5)), int(math.floor(a + 1e-9))
                        choices.append(sorted({v for v in (near, low) if v >= 1}))
                    if any(not c for c in choices):
                        continue
                    for picked in itertools.product(*choices):
                        ints = dict(zip(sites, picked))
                        site_vac = {el: ints[el] - a for el, a in sites.items() if ints[el] - a > 1e-9}
                        site_exc = {el: a - ints[el] for el, a in sites.items() if a - ints[el] > 1e-9}
                        if any(v / ints[el] > HOST_MAX_SITE_DEVIATION + 1e-12 for el, v in site_vac.items()):
                            continue
                        big_excess = any(v / ints[el] > HOST_MAX_SITE_DEVIATION + 1e-12 for el, v in site_exc.items())
                        if big_excess and site_vac:
                            # An excess beyond the site tolerance is only read as added atoms,
                            # never traded against a deficit elsewhere.
                            continue
                        # Off-stoichiometry on two sites compensates (Cu1.02Fe0.98S2: the
                        # extra Cu fills the missing Fe; Bi2Te1.95Se1.05; Tl8.95Bi1.05Te6):
                        # the exchanged part stays in the composition and the doping step
                        # puts it on the deficient sites as antisites, exactly. Only the net
                        # imbalance is modelled: vacancies if the sites are under-filled
                        # overall, interstitial atoms if over-filled, spread over the sites
                        # in proportion to their own deficit/excess.
                        net = sum(sites.values()) - sum(ints.values())
                        vacancies, excess = {}, {}
                        if net < -1e-9:
                            tot = sum(site_vac.values())
                            vacancies = {el: v * (-net) / tot for el, v in site_vac.items()}
                        elif net > 1e-9:
                            tot = sum(site_exc.values())
                            excess = {el: v * net / tot for el, v in site_exc.items()}
                        interstitials = {el: totals[el] for el in added}
                        additions = sum(interstitials.values()) + sum(excess.values())
                        host_atoms = sum(ints.values())
                        if additions > 1e-9:
                            if vacancies or additions > HOST_MAX_ADDITION_SHARE * host_atoms + 1e-9:
                                continue
                        g = 0
                        for v in ints.values():
                            g = math.gcd(g, v)
                        counts = {el: v // g for el, v in ints.items()}
                        key = (tuple(sorted(mapping.items())), tuple(sorted(added)), tuple(sorted(ints.items())))
                        if key in seen:
                            continue
                        seen.add(key)
                        plans.append({
                            'site_map': mapping,
                            'interstitials': interstitials,
                            'site_totals': dict(sites),
                            'site_integers': ints,
                            'vacancies': vacancies,
                            'excess': excess,
                            'host_counts': counts,
                            'host_key': tuple(sorted(counts.items())),
                            'n_additions': len(interstitials) + (1 if excess else 0),
                            'deviation': sum(site_vac.values()) + sum(site_exc.values()) + sum(interstitials.values()),
                            'penalty': sum(p for _, p, _ in combo),
                            'order_penalty': sum(o for _, _, o in combo),
                        })
        plans.sort(key=lambda p: (len(p['site_map']) + p['n_additions'], p['n_additions'],
                                  round(p['deviation'], 6), round(p['penalty'], 2), p['order_penalty']))
        return plans

    @staticmethod
    def _place_vacancies(struct: Structure, element: str, count: int) -> Optional[Structure]:
        """Remove `count` atoms of `element`, spread as far apart as possible.

        Farthest-point selection, as for dopants, so the vacancies do not cluster. The
        first vacancy is the lowest-index site, which keeps the result deterministic.
        """
        idx = [i for i, site in enumerate(struct) if site.specie.symbol == element]
        if count <= 0:
            return struct
        if count > len(idx):
            return None
        frac = np.array([struct[i].frac_coords for i in idx])
        dist = struct.lattice.get_all_distances(frac, frac)
        chosen = [0]
        min_d = dist[0].copy()
        while len(chosen) < count:
            nxt = int(np.argmax(min_d))
            chosen.append(nxt)
            min_d = np.minimum(min_d, dist[nxt])
        out = struct.copy()
        out.remove_sites(sorted(idx[c] for c in chosen))
        return out

    def _attempt_host_substitution(self, target_comp: Composition, target_composition_str: str,
                                   top_k: int = 5, max_bases: int = 3, min_atoms: Optional[int] = None,
                                   randomize_scaling: bool = False, symmetrize: bool = False,
                                   sqs: bool = False, sqs_mode: str = 'random', sqs_iterations: int = 100000,
                                   sqs_seed: Optional[int] = None, output_disordered: bool = False,
                                   site_map: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Strategy H: substitute a fractional formula into the known compound it is a variant of.

        Walks the plans from _host_plans and looks each host formula up in the database
        (one class scan per anonymous formula, cached for this call, at most HOST_MAX_LOOKUPS).
        The first HOST_MAX_PLANS plans whose host exists are kept; a runner-up only if it
        substitutes as many elements and deviates no more than the best plan, so it is an
        equally good reading with another host (SrMnO3 next to LaMnO3), never a worse one.

        Each host entry (best formation energy first) goes through _generate_doped_structure
        with the plan's site assignment forced via site_map. The cell is the smallest
        supercell that makes the composition exact, unless the caller set min_atoms
        explicitly: the commensurate search already guarantees exactness, so the generic
        20-atom floor of the doping fallback would only inflate e.g. La0.5Sr0.5MnO3.

        Vacancies: when a site's written total is below its whole number (Cu1.98 on the Cu2
        site of Cu2Se), the structure is built for the filled site and the missing amount is
        removed from that sublattice by _place_vacancies, in a cell large enough for the
        vacancy count to be whole. Without this the doping routine keeps every site filled
        and puts the other elements on the empty sites (Se antisites in Cu1.98Se). Excess
        above the whole number (Cu2.04Se, Mg3.5Sb2) is handled the same way in reverse: the
        lattice is built for the whole number and the excess atoms of the site's own element
        are inserted into voids by _insert_interstitials (previously the doping step turned
        them into antisites on the other sublattice). If the atom limit leaves no cell where
        a vacancy or excess count is whole, a cell near the limit is used and the count is
        rounded, but never to zero: an implied vacancy is part of the target, so at least
        one is placed and the candidate is flagged 'dopant_concentration_raised'.

        Candidates alternate between plans. Returns [] when no host is in the database, so
        the previous strategies run unchanged. A user site_map overrides the plan.
        """
        order = self._written_element_order(target_composition_str)
        plans = self._host_plans(target_comp, order)
        if not plans:
            return []
        self._debug(f"[DEBUG] Host: {len(plans)} site-merge plans; best: "
                    f"{[(Composition(p['host_counts']).reduced_formula, p['site_map']) for p in plans[:4]]}")

        cache: Dict[str, List[Dict[str, Any]]] = {}
        chosen = []
        for plan in plans:
            if chosen and (plan['deviation'] > chosen[0][0]['deviation'] + 1e-9
                           or len(plan['site_map']) != len(chosen[0][0]['site_map'])
                           or plan['n_additions'] != chosen[0][0]['n_additions']):
                continue
            anon = Composition(plan['host_counts']).anonymized_formula
            if anon not in cache:
                if len(cache) >= HOST_MAX_LOOKUPS:
                    break
                cache[anon] = self._get_entries(anon)
            matches = [e for e in cache[anon] if self._formula_key(e.get('reduced_formula')) == plan['host_key']]
            if not matches:
                continue
            host_formula = Composition(plan['host_counts']).reduced_formula
            ordered, _ = self._sort_database_entries(matches)
            chosen.append((plan, host_formula, ordered))
            self._debug(f"[DEBUG] Host: plan {plan['site_map']} -> {host_formula} ({len(matches)} entries, "
                        f"vacancies {plan['vacancies']}, excess {plan['excess']})")
            if len(chosen) >= HOST_MAX_PLANS:
                break
        if not chosen:
            return []

        per_plan = []
        for plan, host_formula, ordered in chosen:
            host_elements = [Element(s) for s in plan['site_totals']]
            host_radii = [float(e.atomic_radius) for e in host_elements if e.atomic_radius]
            mean_radius = float(np.mean(host_radii)) if host_radii else 1.5
            forced = {}
            for d, h in plan['site_map'].items():
                de = Element(d)
                # Small atoms with no same-group host (C, H, B in metals) are left to the
                # doping routine's interstitial test instead of being forced onto a site.
                # An anion-like dopant merged onto an anion-like site is always forced: F on
                # O in Bi0.9Na0.1CuSeO0.9F0.1 is a substitution, but F is small next to the
                # mean host radius and was put into voids (composition off by 0.0125 L1).
                same_group = any(getattr(he, 'group', -1) == getattr(de, 'group', -2) for he in host_elements)
                anion_on_anion = d in ANION_LIKE and h in ANION_LIKE
                if (not same_group and not anion_on_anion and de.atomic_radius
                        and float(de.atomic_radius) / mean_radius < 0.65):
                    continue
                forced[d] = h
            for el in plan['interstitials']:
                forced[el] = 'interstitial'
            forced.update(site_map or {})

            # Composition with vacant sites filled by their host element and excess atoms
            # taken off; the vacancies are cut out and the excess inserted afterwards.
            # Amounts that set the cell size: every written amount and every vacancy and
            # excess amount must be whole in the final cell.
            filled = {el.symbol: float(target_comp[el]) for el in target_comp.elements}
            for h, v in plan['vacancies'].items():
                filled[h] = filled.get(h, 0.0) + v
            for h, v in plan['excess'].items():
                filled[h] = max(0.0, filled.get(h, 0.0) - v)
            fill_comp = Composition({el: a for el, a in filled.items() if a > 1e-12})
            per_fu = sum(plan['site_integers'].values())
            denom = 1
            for amount in (list(filled.values()) + list(plan['vacancies'].values())
                           + list(plan['excess'].values())):
                denom = denom * Fraction(amount).limit_denominator(10 ** 6).denominator // math.gcd(
                    denom, Fraction(amount).limit_denominator(10 ** 6).denominator)
            exact_sites = per_fu * denom
            # Room left for the excess atoms inserted after the lattice is built.
            excess_share = sum(plan['excess'].values()) / per_fu
            lattice_limit = int(math.floor(self.MAX_ATOMS / (1.0 + excess_share)))

            cands = []
            for base in ordered[:max_bases]:
                hydrated = self._hydrate_entry(base)
                if not hydrated:
                    continue
                try:
                    hydrated['parent_space_group'] = SpacegroupAnalyzer(
                        hydrated['structure'], symprec=0.1).get_space_group_symbol()
                except Exception:
                    hydrated['parent_space_group'] = 'Unknown'
                cell_floor = min_atoms if min_atoms is not None else 1
                if plan['vacancies'] or plan['excess']:
                    # The vacancy/excess counts are only whole when the cell holds a multiple
                    # of exact_sites host atoms; the doping routine only makes the filled
                    # composition whole, so ask for a common multiple with the parent cell
                    # (Cu1.8Se on a 6-atom Cu2Se cell: 30 sites, 3 vacancies) unless it
                    # exceeds the atom limit, where the counts are rounded (at least one).
                    n_base = len(hydrated['structure'])
                    common = n_base * exact_sites // math.gcd(n_base, exact_sites)
                    if common <= lattice_limit:
                        cell_floor = max(cell_floor, common)
                    else:
                        # No cell within the limit makes the vacancy/excess counts whole:
                        # take the largest cell in which the lattice composition is still
                        # exact, so the rounded counts come closest (Pb1.006S0.6Se0.4: 990
                        # lattice atoms + 3 Pb, instead of 10 atoms + 1 Pb).
                        fill_denom = 1
                        for amount in list(filled.values()):
                            d = Fraction(amount).limit_denominator(10 ** 6).denominator
                            fill_denom = fill_denom * d // math.gcd(fill_denom, d)
                        fill_sites = per_fu * fill_denom
                        fill_common = n_base * fill_sites // math.gcd(n_base, fill_sites)
                        if fill_common <= lattice_limit:
                            cell_floor = max(cell_floor, (lattice_limit // fill_common) * fill_common)
                        else:
                            # Not even the lattice is exact within the limit: search the
                            # upper half of the allowed sizes, where the smallest defect
                            # counts are closest (Cu5.133Sn1.866S7 was built in 59 atoms).
                            cell_floor = max(cell_floor, lattice_limit // 2)
                try:
                    doped = self._generate_doped_structure(
                        hydrated, host_elements, fill_comp, min_atoms=cell_floor,
                        randomize_scaling=randomize_scaling, symmetrize=symmetrize, top_k=top_k,
                        sqs=sqs, sqs_mode=sqs_mode, sqs_iterations=sqs_iterations, sqs_seed=sqs_seed,
                        output_disordered=output_disordered, site_map=forced,
                        max_atoms=lattice_limit) or []
                except Exception as exc:
                    self._debug(f"[DEBUG] Host: substitution into {base.get('id')} failed: {exc}")
                    continue
                for c in doped:
                    inner = c.get('method', 'Doping')
                    removed, added, raised = {}, {}, {}
                    if (plan['vacancies'] or plan['excess']) and not c.get('disordered_occupancy'):
                        struct = c['structure']
                        # Formula units from the lattice sites only (forced interstitials of
                        # unmerged elements are already in the structure).
                        n_lattice = sum(1 for site in struct if site.specie.symbol in plan['site_totals']
                                        or site.specie.symbol in plan['site_map'])
                        n_fu = n_lattice / per_fu
                        # Counts are rounded to the nearest whole number. A vacancy or net
                        # excess that the formula implies is a defect of the target just like
                        # a dopant element, so it is never rounded away: if the cell is too
                        # small for it, one vacancy / one extra atom is placed and flagged
                        # ('dopant_concentration_raised'), and the cell is the largest within
                        # the atom limit (see cell_floor above) to keep that raise small.
                        for h, v in plan['vacancies'].items():
                            n = int(round(v * n_fu))
                            if n == 0:
                                n = 1
                                raised[f"vacancy_{h}"] = {'target_per_formula_unit': round(v, 6),
                                                          'generated_per_formula_unit': round(1 / n_fu, 6)}
                            removed[h] = n
                            struct = self._place_vacancies(struct, h, n)
                            if struct is None:
                                break
                        if struct is None:
                            continue
                        for h, v in plan['excess'].items():
                            n = int(round(v * n_fu))
                            if n == 0:
                                n = 1
                                raised[f"interstitial_{h}"] = {'target_per_formula_unit': round(v, 6),
                                                               'generated_per_formula_unit': round(1 / n_fu, 6)}
                            added[h] = n
                            struct = self._insert_interstitials(struct, [Element(h)] * n)
                        c['structure'] = struct
                    c['doping_method'] = inner
                    vac_txt = (f"; Vacancies: {', '.join(f'{n} {h}' for h, n in removed.items())}"
                               if removed else '')
                    add_txt = (f"; Interstitial excess: {', '.join(f'{n} {h}' for h, n in added.items())}"
                               if added else '')
                    c['method'] = f"Host Substitution ({inner}; Base: {host_formula}{vac_txt}{add_txt})"
                    c['host_plan'] = {
                        'host_formula': host_formula,
                        'site_map': dict(plan['site_map']),
                        'vacancies_per_formula_unit': {h: round(v, 6) for h, v in plan['vacancies'].items()},
                        'vacancies_placed': removed,
                        'excess_per_formula_unit': {h: round(v, 6) for h, v in plan['excess'].items()},
                        'excess_inserted': added,
                        'interstitials_per_formula_unit': {el: round(v, 6) for el, v in plan['interstitials'].items()},
                        'defects_raised': raised,
                    }
                    cands.append(c)
            if cands:
                per_plan.append(cands)

        interleaved = []
        for i in range(max((len(c) for c in per_plan), default=0)):
            for cands in per_plan:
                if i < len(cands):
                    interleaved.append(cands[i])
        return interleaved

    def _oxidation_states(self, formula: str) -> Optional[Dict[str, int]]:
        """Most likely oxidation state per element for an integer formula, cached.

        Used to rank transmutation parents (see _oxidation_compatible). pymatgen's
        charge-balance guess only works for whole-number formulas, which is exactly the
        case where transmutation runs. Returns None when no charge-balanced guess exists,
        the formula is fractional, or it is larger than OXI_CHECK_MAX_FORMULA_ATOMS.
        """
        cache = self.__dict__.setdefault('_oxi_cache', {})
        if formula in cache:
            return cache[formula]
        result = None
        try:
            comp = Composition(formula)
            if (not self._is_fractional_notation(comp)
                    and comp.reduced_composition.num_atoms <= OXI_CHECK_MAX_FORMULA_ATOMS):
                guesses = comp.reduced_composition.oxi_state_guesses()
                if guesses:
                    result = {el: int(round(v)) for el, v in guesses[0].items()}
        except Exception:
            result = None
        cache[formula] = result
        return result

    def _oxidation_compatible(self, parent_formula: str, target_comp: Composition) -> Optional[bool]:
        """Whether transmuting `parent_formula` into the target keeps every site's charge.

        Transmutation replaces the parent's elements by the target's in electronegativity
        order (_transmute_structure). The result is chemically sensible only if each
        replaced element carries the same oxidation state as its replacement: Cu2ZnSnSe4
        (Cu+, Zn2+, Sn4+, Se2-) is a valid parent for Cu2ZnSnS4, whereas Cs3CuTeS9 is not a
        valid parent for Cs3SbBiI9 (Sb3+/Bi3+ would sit on Cu/Te sites, I- on S2- sites).
        Returns None when either side has no oxidation-state guess.
        """
        t_ox = self._oxidation_states(target_comp.reduced_formula)
        p_ox = self._oxidation_states(parent_formula)
        if t_ox is None or p_ox is None:
            return None
        try:
            p_els = sorted(Composition(parent_formula).elements, key=lambda e: e.X)
        except Exception:
            return None
        t_els = sorted(target_comp.elements, key=lambda e: e.X)
        if len(p_els) != len(t_els):
            return False
        return all(p_ox.get(p.symbol) == t_ox.get(t.symbol) for p, t in zip(p_els, t_els))

    def _find_base_entry(self, target_comp: Composition) -> Tuple[Optional[Dict[str, Any]], List[Element]]:
        """
        Finds chemically relevant base entry by stripping minority elements.
        Enhanced for steel compositions with better hierarchical reduction.
        Includes logic to prioritize mass coverage to prevent over-stripping.
        """
        elements_sorted = sorted(target_comp.elements, key=lambda e: target_comp.get_atomic_fraction(e))
        amounts = {e: target_comp.get(e) for e in target_comp.elements}

        # Get total atoms for mass coverage calculation
        total_atoms_initial = sum(amounts.values())
        element_fractions = {e.symbol: amounts[e]/total_atoms_initial for e in amounts.keys()}

        best_entry = None
        best_elements = []
        min_rmsd = float('inf')
        best_mass_coverage = 0.0

        self._debug(f"[DEBUG] Reduction: Starting with composition {target_comp.reduced_formula}")
        self._debug(f"[DEBUG] Reduction: Element fractions: {', '.join([f'{sym}={frac:.3f}' for sym, frac in sorted(element_fractions.items(), key=lambda x: -x[1])])}")
        self._debug(f"[DEBUG] Reduction: Hierarchical reduction order (smallest first): {[e.symbol for e in elements_sorted]}")

        # Try removing elements one by one (smallest first)
        for i in range(len(elements_sorted) + 1):
            if not amounts: break

            # Current State
            current_elements = list(amounts.keys())
            current_subset_comp = Composition(amounts)
            
            # Calculate how much of the original alloy is represented here
            current_total = sum(amounts.values())
            current_coverage = current_total / total_atoms_initial

            # Create dummy to get Anonymous Formula (e.g. "AB")
            dummy_comp = Composition({e: 1.0 for e in amounts.keys()})
            anon_formula = dummy_comp.anonymized_formula

            self._debug(f"[DEBUG] Reduction Step {i}: Testing subset {current_subset_comp.reduced_formula} -> Class {anon_formula} (Coverage: {current_coverage:.1%})")

            entries = self._get_entries(anon_formula)

            if entries:
                self._debug(f"[DEBUG]   -> Found {len(entries)} prototypes for class {anon_formula}")

                # Rank by chemical similarity to the CURRENT SUBSET
                ranked = self._rank_prototypes_by_similarity(entries, current_subset_comp)

                # Check top 5 for RMSD
                prototypes_to_check = []
                for e in ranked[:5]:
                    s = self._hydrate_entry(e)
                    if s: prototypes_to_check.append((e, s))

                if prototypes_to_check:
                    proto_ratios = self._get_ratios_from_anon(anon_formula)
                    current_values = list(amounts.values())
                    rmsd = self._calculate_rmsd(sorted(proto_ratios), sorted(current_values))

                    top_formula = prototypes_to_check[0][0].get('reduced_formula')
                    
                    # --- NEW DECISION LOGIC ---
                    # We update the best entry if:
                    # 1. First valid match found
                    # 2. OR RMSD is significantly better (improved by > 0.1)
                    # 3. OR RMSD is effectively better (lower) AND we haven't lost too much mass (< 10% loss)
                    
                    # Heuristics
                    is_significant_improvement = (rmsd < min_rmsd - 0.1)
                    # We allow a small coverage drop (0.1) for a better RMSD, but prevent huge drops (e.g. 0.98 -> 0.50)
                    is_acceptable_mass_loss = (best_mass_coverage - current_coverage < 0.1)
                    
                    update = False
                    
                    if best_entry is None:
                         update = True
                         self._debug(f"[DEBUG]   -> First match: {top_formula} (RMSD: {rmsd:.3f}). Setting as baseline.")
                    elif is_significant_improvement:
                         update = True
                         self._debug(f"[DEBUG]   -> Significant RMSD improvement ({min_rmsd:.3f} -> {rmsd:.3f}). Updating despite coverage change.")
                    elif (rmsd < min_rmsd) and is_acceptable_mass_loss:
                         update = True
                         self._debug(f"[DEBUG]   -> Better RMSD ({rmsd:.3f}) with acceptable mass loss. Updating.")
                    elif (rmsd < min_rmsd) and not is_acceptable_mass_loss:
                         update = False
                         self._debug(f"[DEBUG]   -> Lower RMSD found ({rmsd:.3f}), but mass coverage dropped too much ({best_mass_coverage:.1%} -> {current_coverage:.1%}). Keeping previous base.")
                    else:
                         self._debug(f"[DEBUG]   -> RMSD {rmsd:.3f} not better than current best {min_rmsd:.3f}, skipping")

                    if update:
                        min_rmsd = rmsd
                        best_elements = list(amounts.keys())
                        best_mass_coverage = current_coverage
                        best_entry = prototypes_to_check[0][1].copy()

                        try:
                            # Get the hydrated structure we just checked
                            base_struct = prototypes_to_check[0][1]['structure']
                            # Calculate the initial space group 
                            # Symprec to match MP classifications
                            sga = SpacegroupAnalyzer(base_struct, symprec=0.1)
                            parent_sg = sga.get_space_group_symbol()
                            
                            best_entry['parent_space_group'] = parent_sg
                        except:
                            best_entry['parent_space_group'] = "Unknown"

                        self._debug(f"[DEBUG]   -> *** New Best Base Found! {best_entry.get('reduced_formula')} ***")
                else:
                    self._debug(f"[DEBUG]   -> No valid prototypes could be hydrated")
            else:
                self._debug(f"[DEBUG]   -> No prototypes found for class {anon_formula}")

            # Remove smallest element for next iteration
            remaining = [e for e in elements_sorted if e in amounts]
            if not remaining: break

            removed_el = remaining[0]
            removed_fraction = amounts[removed_el] / sum(amounts.values())
            del amounts[removed_el]
            self._debug(f"[DEBUG]   -> Removing minority element: {removed_el.symbol} (fraction: {removed_fraction:.3f})")

        if best_entry:
            self._debug(f"[DEBUG] Reduction: Final best base structure: {best_entry.get('reduced_formula')} with elements {[e.symbol for e in best_elements]}")
        else:
            self._debug(f"[DEBUG] Reduction: WARNING - No suitable base structure found after trying all reduction paths!")
            self._debug(f"[DEBUG] Reduction: This likely means the database lacks simple structures for these elements.")

        return best_entry, best_elements
    
    def _find_base_entries(self, target_comp: Composition, num_bases: int = 3) -> Tuple[List[Dict[str, Any]], List[Element]]:
        """
        Finds multiple chemically relevant base entries by stripping minority elements.
        Returns a list of the top `num_bases` entries and the major elements used.
        """
        elements_sorted = sorted(target_comp.elements, key=lambda e: target_comp.get_atomic_fraction(e))
        amounts = {e: target_comp.get(e) for e in target_comp.elements}

        total_atoms_initial = sum(amounts.values())
        element_fractions = {e.symbol: amounts[e]/total_atoms_initial for e in amounts.keys()}

        best_entries = []
        best_elements = []
        min_rmsd = float('inf')
        best_mass_coverage = 0.0

        self._debug(f"[DEBUG] Reduction: Starting with composition {target_comp.reduced_formula}")

        for i in range(len(elements_sorted) + 1):
            if not amounts: break

            current_subset_comp = Composition(amounts)
            current_coverage = sum(amounts.values()) / total_atoms_initial

            dummy_comp = Composition({e: 1.0 for e in amounts.keys()})
            anon_formula = dummy_comp.anonymized_formula

            self._debug(f"[DEBUG] Reduction Step {i}: Testing subset {current_subset_comp.reduced_formula} -> Class {anon_formula} (Coverage: {current_coverage:.1%})")

            entries = self._get_entries(anon_formula)

            if entries:
                ranked = self._rank_prototypes_by_similarity(entries, current_subset_comp)
                
                # Check top N for RMSD and hydration
                prototypes_to_check = []
                for e in ranked[:num_bases * 2]: # Look at a slightly larger pool to ensure we get enough hydrated ones
                    s = self._hydrate_entry(e)
                    if s: prototypes_to_check.append((e, s))

                if prototypes_to_check:
                    proto_ratios = self._get_ratios_from_anon(anon_formula)
                    current_values = list(amounts.values())
                    rmsd = self._calculate_rmsd(sorted(proto_ratios), sorted(current_values))
                    
                    is_significant_improvement = (rmsd < min_rmsd - 0.1)
                    is_acceptable_mass_loss = (best_mass_coverage - current_coverage < 0.1)
                    
                    update = False
                    
                    if not best_entries:
                         update = True
                         self._debug(f"[DEBUG]   -> First match found (RMSD: {rmsd:.3f}). Setting as baseline.")
                    elif is_significant_improvement:
                         update = True
                         self._debug(f"[DEBUG]   -> Significant RMSD improvement ({min_rmsd:.3f} -> {rmsd:.3f}). Updating.")
                    elif (rmsd < min_rmsd) and is_acceptable_mass_loss:
                         update = True
                         self._debug(f"[DEBUG]   -> Better RMSD ({rmsd:.3f}) with acceptable mass loss. Updating.")

                    if update:
                        min_rmsd = rmsd
                        best_elements = list(amounts.keys())
                        best_mass_coverage = current_coverage
                        
                        # Collect the top N valid entries
                        best_entries = []
                        for entry_dict, hydrated_dict in prototypes_to_check[:num_bases]:
                            entry = hydrated_dict.copy()
                            try:
                                sga = SpacegroupAnalyzer(hydrated_dict['structure'], symprec=0.1)
                                entry['parent_space_group'] = sga.get_space_group_symbol()
                            except:
                                entry['parent_space_group'] = "Unknown"
                            best_entries.append(entry)
                            
                        formulas = [e.get('reduced_formula') for e in best_entries]
                        self._debug(f"[DEBUG]   -> *** New Best Bases Found! {formulas} ***")

            # Remove smallest element for next iteration
            remaining = [e for e in elements_sorted if e in amounts]
            if not remaining: break
            del amounts[remaining[0]]

        return best_entries, best_elements
    def _attempt_generalized_grouping(self, target_comp: Composition, sqs: bool = False,
                                      sqs_mode: str = 'random', sqs_iterations: int = 100000,
                                      sqs_seed: Optional[int] = None,
                                      symmetrize: bool = False) -> List[Dict[str, Any]]:
        """Handles complex mixing. Returns list of hydrated entries with METADATA."""
        
        total_atoms = sum(target_comp.values())
        target_num_sites = round(total_atoms)
        
        self._debug(f"[DEBUG] Grouping: Target sums to {total_atoms:.2f} atoms (~{target_num_sites} sites).")
        
        search_keys = []
        if 1.9 < target_num_sites < 2.1: search_keys = ["AB"]
        elif 2.9 < target_num_sites < 3.1: search_keys = ["AB2", "ABC"]
        elif 3.9 < target_num_sites < 4.1: search_keys = ["ABC2", "AB3"]
        elif 4.9 < target_num_sites < 5.1: search_keys = ["ABC3", "A2B3", "AB2C2"]
        elif 6.9 < target_num_sites < 7.1: search_keys = ["AB2C4", "A2B2C3", "ABC5"]
        
        candidates = []
        target_elements_sorted = sorted(target_comp.elements, key=lambda e: e.X)

        for key in search_keys:
            entries = self._get_entries(key)
            if not entries: continue
            
            # --- NEW: RANK BY SIMILARITY ---
            ranked = self._rank_prototypes_by_similarity(entries, target_comp)
            prototypes_to_try = ranked[:3]
            
            if prototypes_to_try:
                self._debug(f"[DEBUG] Grouping: Selected top 3 parents for {key}: {[p.get('reduced_formula') for p in prototypes_to_try]}")

            for e in prototypes_to_try:
                proto_entry = self._hydrate_entry(e)
                if not proto_entry: continue
                proto = proto_entry['structure']
                # Calculate the scaling factor between Parent and Target
                parent_num_sites = proto.num_sites
                target_total_atoms = sum(target_comp.values())
                
                if target_total_atoms == 0: continue
                scale_factor = parent_num_sites / target_total_atoms
                
                # Create local counts scaled to fill THIS specific parent
                # e.g., if Parent=20 atoms and Target=5 atoms, we multiply all target counts by 4.
                local_target_counts = {
                    el: target_comp.get(el) * scale_factor 
                    for el in target_elements_sorted
                }
                # Capture Parent Metadata
                parent_id = proto_entry.get('id', 'unknown')
                parent_form = proto_entry.get('reduced_formula', 'unknown')
                try:
                    sga = SpacegroupAnalyzer(proto, symprec=0.1)
                    parent_sg = sga.get_space_group_symbol()
                except Exception:
                    parent_sg = "Unknown"
                self._debug(f"[DEBUG] Grouping: Trying parent {parent_form} (ID: {parent_id})")
                # BUCKET FILL
                proto_unique_elements = sorted(proto.composition.elements, key=lambda e: e.X)
                mapping = {}
                t_idx = 0
                current_target_el = target_elements_sorted[t_idx]
                current_target_rem = local_target_counts[current_target_el]
                success = True
                
                for p_el in proto_unique_elements:
                    p_amt = proto.composition.get(p_el)
                    bucket_content = defaultdict(float)
                    filled = 0.0
                    while filled < p_amt - 0.001:
                        if current_target_rem <= 0.001:
                            t_idx += 1
                            if t_idx >= len(target_elements_sorted):
                                success = False; break
                            current_target_el = target_elements_sorted[t_idx]
                            current_target_rem = local_target_counts[current_target_el]
                        take = min(p_amt - filled, current_target_rem)
                        bucket_content[current_target_el] += take
                        filled += take
                        current_target_rem -= take
                    final_mix = {el: amt/p_amt for el, amt in bucket_content.items()}
                    mapping[p_el] = final_mix
                    if not success: 
                        self._debug(f"[DEBUG] Grouping: Failed to fill bucket for {p_el} in {parent_form}")
                        break
                
                if success:
                    new_struct = proto.copy()
                    sublattice_labels = [max(site.species, key=site.species.get).symbol for site in new_struct]
                    for site in new_struct:
                        site.species = mapping[max(site.species, key=site.species.get)]

                    ordered_list, ordering_method = self._order_disordered_structure(
                        new_struct,
                        sqs=sqs,
                        sqs_mode=sqs_mode,
                        sqs_iterations=sqs_iterations,
                        sqs_seed=sqs_seed,
                        sublattice_labels=sublattice_labels,
                        symmetrize=symmetrize,
                        return_method=True,
                    )
                    ordering_labels = {'sqs': '; SQS', 'enumlib': '; Enumlib'}
                    method_suffix = ordering_labels.get(ordering_method, '')

                    for s in ordered_list:
                        candidates.append({
                            'structure': s,
                            'id': f"grouped_from_{proto_entry.get('id')}",
                            'parent_id': parent_id,
                            'parent_formula': parent_form, 
                            'parent_space_group': parent_sg,
                            'energy_per_atom': None,
                            'method': f'Generalized Grouping (Base: {parent_form}{method_suffix})'
                        })
                        if len(candidates) >= 5: return candidates
        return candidates
   
    def _rank_prototypes_by_similarity(self, entries: List[Dict], target_comp: Composition) -> List[Dict]:
        """
        Sorts entries by chemical relevance.
        UPDATED:
        1. Treats targets with < 10% anions as Alloys (Metal Path).
        2. Prioritizes chemical compatibility (element overlap) over energy.
        3. Strongly binds matching anions (Fluorides with Fluorides).
        4. Rewards Periodic Group similarity for structural cousins.
        """
        target_elements = set(target_comp.elements)
        target_symbols = {e.symbol for e in target_elements}

        # Define common anions
        common_anions = {'O', 'F', 'S', 'Cl', 'N', 'P', 'Br', 'I', 'Se', 'Te'}
        target_anions = {e.symbol for e in target_elements if e.symbol in common_anions}
        target_cations = {e.symbol for e in target_elements if e.symbol not in common_anions}
        
        # Pre-calculate groups for structural cousin matching
        target_cation_groups = {e.group for e in target_elements if e.symbol not in common_anions and e.group}

        # Calculate Anion Fraction
        total_atoms = sum(target_comp.values())
        anion_atoms = sum(target_comp.get(e) for e in target_elements if e.symbol in common_anions)
        anion_fraction = anion_atoms / total_atoms if total_atoms > 0 else 0

        # DECISION: Metal Path vs Oxide Path
        is_target_oxide_or_salt = (len(target_anions) > 0) and (anion_fraction >= 0.10)

        path_str = "OXIDE/SALT" if is_target_oxide_or_salt else "METAL/ALLOY"
        if len(entries) > 10:
            self._debug(f"[DEBUG] Ranking: Target is {path_str} (Anion Fraction: {anion_fraction:.2%})")

        scored_entries = []

        for entry in entries:
            f_str = entry.get('reduced_formula', '')
            energy = entry.get('energy_per_atom')
            if energy is None: energy = float('inf')

            try:
                proto_comp = Composition(f_str)
                proto_elements = set(proto_comp.elements)
                proto_cations = {e.symbol for e in proto_elements if e.symbol not in common_anions}
                proto_anions = {e.symbol for e in proto_elements if e.symbol in common_anions}
                proto_cation_groups = {e.group for e in proto_elements if e.symbol not in common_anions and e.group}
            except:
                proto_elements, proto_cations, proto_anions, proto_cation_groups = set(), set(), set(), set()

            proto_has_anion = len(proto_anions) > 0
            score = 0

            # --- CRITERIA 1: CHEMICAL COMPATIBILITY ---
            if is_target_oxide_or_salt:
                
                # 1. Anion Matching (Boosted priority to preserve framework topology)
                target_main_anion = list(target_anions)[0] if target_anions else ''
                if target_main_anion and target_main_anion in proto_anions:
                    score += 1000  # Fluorides map to Fluorides, Oxides to Oxides
                elif proto_has_anion:
                    score += 50
                else:
                    score -= 2000  # Penalize purely metallic frameworks

                # 2. Exact Cation Matches
                cation_overlap = len(target_cations & proto_cations)
                score += (cation_overlap * 500)

                # 3. Periodic Group Matches (The missing link for transmutations)
                group_overlap = len(target_cation_groups & proto_cation_groups)
                score += (group_overlap * 200)

                # 4. Subset and Extra Penalties
                if target_cations and target_cations.issubset(proto_cations):
                    score += 1000
                extra_cations = len(proto_cations - target_cations)
                score -= (extra_cations * 100)

            else:
                # Metal Path
                if proto_has_anion:
                    score -= 2000
                else:
                    score += 200

                metal_overlap = len(target_cations & proto_cations)
                score += (metal_overlap * 500)
                
                group_overlap = len(target_cation_groups & proto_cation_groups)
                score += (group_overlap * 200)

                if target_cations and target_cations.issubset(proto_cations):
                    score += 1000

            if getattr(self, 'lemat_curation', False):
                # LeMat: the tie-breaker uses the source-referenced formation energy
                # instead of the raw energy. The raw value decided which polymorph of a
                # formula became the doping/transmutation parent, and it is offset per
                # source (see module block); formation energy is comparable across
                # sources and, unlike raw total energy, between different formulas too.
                hf = entry.get('lemat_formation_energy_per_atom')
                energy = hf if hf is not None else float('inf')

            # --- CRITERIA 2: ENERGY TIE-BREAKER ---
            # If energy is negative, subtracting it adds to the score.
            # Multiplied by 5 to give it a slightly stronger pull among chemically identical prototypes.
            if energy != float('inf'):
                score -= (energy * 5.0)

            scored_entries.append((score, entry))

        # Sort descending
        scored_entries.sort(key=lambda x: x[0], reverse=True)

        if len(scored_entries) > 0:
            top_3 = scored_entries[:3]
            debug_strs = [f"{x[1].get('reduced_formula')}-{x[1].get('id')}(Score={x[0]:.1f})" for x in top_3]
            self._debug(f"[DEBUG] Ranking: Top candidates -> {', '.join(debug_strs)}")

        return [x[1] for x in scored_entries]
        
    
    def _fps_order_supercell(self, s_super: Structure, site_groups: Dict, n_results: int = 3) -> List[Structure]:
        """Order a supercell in-place style using farthest-point sampling per sublattice.

        Within each mixed site group, species are assigned in ascending count order
        (minorities first, since spreading matters most for them). Each atom is
        placed at the not-yet-assigned site maximizing the minimum distance to
        same-species atoms already placed, matching the doping path's FPS logic.
        The first site of each species is chosen with a per-attempt seeded RNG so
        the returned arrangements are diverse but reproducible across runs.
        """
        dist_matrix = s_super.distance_matrix
        results = []
        for attempt in range(max(1, n_results)):
            rng = random.Random(1000 + attempt)
            s_ordered = s_super.copy()
            for (_label, comp_key), indices in site_groups.items():
                if len(comp_key) == 1:
                    continue

                fractions = {el_sym: occ for el_sym, occ in comp_key}
                counts = self._integer_counts_from_fractions(fractions, len(indices))
                available = set(indices)

                for el_sym, count in sorted(counts.items(), key=lambda kv: (kv[1], kv[0])):
                    # Vectorized max-min placement: min_dists tracks each site's
                    # minimum distance to the atoms of this species placed so far.
                    min_dists = np.full(s_ordered.num_sites, np.inf)
                    placed_any = False
                    for _ in range(count):
                        avail = sorted(available)
                        if not avail:
                            break
                        if not placed_any:
                            chosen = avail[rng.randrange(len(avail))]
                        else:
                            avail_arr = np.array(avail)
                            chosen = int(avail_arr[int(np.argmax(min_dists[avail_arr]))])
                        s_ordered.replace(chosen, el_sym)
                        np.minimum(min_dists, dist_matrix[:, chosen], out=min_dists)
                        placed_any = True
                        available.discard(chosen)
            results.append(s_ordered)

        # Deduplicate: small cells can collapse to identical arrangements across attempts.
        unique = []
        seen = set()
        for struct in results:
            sequence = tuple(site.specie.symbol for site in struct)
            if sequence not in seen:
                seen.add(sequence)
                unique.append(struct)
        return unique

    @staticmethod
    def _estimate_log_enumlib_configurations(disordered_struct: Structure, cell_size: int) -> float:
        """Estimate the log of the raw ordering-configuration count enumlib would face.

        enumlib groups sites by their species/occupancy signature and enumerates
        arrangements independently within each group, so the raw count (before
        symmetry reduction) is the product over mixed groups of the multinomial
        coefficient n! / prod(counts!), with n scaling linearly with cell size.
        Pure single-species groups contribute a factor of 1. Computed in log space
        because the counts overflow machine integers almost immediately.
        """
        groups = {}
        for site in disordered_struct:
            if len(site.species) <= 1:
                continue
            key = tuple(sorted((el.symbol, round(float(occ), 6)) for el, occ in site.species.items()))
            groups.setdefault(key, []).append(site.species)
        total_log = 0.0
        for key, species_list in groups.items():
            n = len(species_list) * cell_size
            log_multinomial = math.lgamma(n + 1)
            for occ in species_list[0].values():
                log_multinomial -= math.lgamma(float(occ) * n + 1)
            total_log += log_multinomial
        return total_log

    def _order_disordered_structure(self, disordered_struct: Structure,
                                    sqs: bool = False, sqs_mode: str = 'random',
                                    sqs_iterations: int = 100000, sqs_seed: Optional[int] = None,
                                    sublattice_labels: Optional[List[str]] = None,
                                    symmetrize: bool = False,
                                    return_method: bool = False):
        """Order a disordered (fractional-occupancy) structure into an ordered supercell.

        Ordering methods solve different physical problems; which one runs is
        deliberate user choice, not an implementation detail:

        1. Farthest-Point Sampling (DEFAULT, no flags): spreads each species as far
           apart as possible within its sublattice. Milliseconds, deterministic,
           but neither ordered nor random -- an artificially anti-clustered
           arrangement. Appropriate default for high-throughput generation because
           it is fast and unbiased toward any particular physical model.
        2. enumlib enumeration (only when ``symmetrize=True``): exhaustive,
           deterministic enumeration of symmetrically distinct arrangements, ranked
           by point-charge electrostatic (Ewald) energy. Produces *ordered*
           ground-state approximants, physically meaningful mainly for ionic solids
           -- the point-charge model is nearly meaningless for metallic alloys.
           Costs seconds per invocation even for trivial cells (subprocess floor),
           which is why it is NOT the default: in batch generation over thousands
           of compositions the fixed overhead dominates runtime. Bounded by
           ENUMLIB_GROUPING_MAX_RAW_CONFIGS and ENUMLIB_TIMEOUT_MINUTES because
           enum.x can otherwise hang for hours or write millions of structure
           files (and if killed mid-run, its scratch directory is never cleaned up).
        3. SQS ordering (only when ``sqs=True``): special quasirandom structures
           approximate the short-range pair correlations of a *random* solid
           solution inside a small periodic cell. A different physical object, not
           a cheaper enumeration: the right approximant only when the real material
           is a disordered alloy, hence opt-in.

        Precedence when several flags are given: symmetrize first, then sqs, with
        FPS as the final fallback in all failure cases. None of these methods
        validate the result against experiment. Which method produced a candidate
        is recorded in its method string (``enumlib``/``sqs``/``fps``/``disordered``)
        via ``return_method``.
        """
        def pack(structures, method):
            return (structures, method) if return_method else structures

        # Cap the multiplier so we don't accidentally expand massive base structures
        max_multiplier = max(1, min(4, 80 // disordered_struct.num_sites))

        # --- Attempt 1: Rigorous Enumeration (opt-in via symmetrize only) ---
        # Try finding the smallest possible supercell that satisfies the fractions.
        # Skipped entirely by default: each enumlib invocation costs seconds of
        # subprocess overhead even when trivial, which dominates batch runtime.
        for test_size in (range(1, max_multiplier + 1) if symmetrize else ()):
            # The configuration count only grows with cell size, so once it exceeds
            # the cap there is no point trying larger multipliers.
            log_configs = self._estimate_log_enumlib_configurations(disordered_struct, test_size)
            if log_configs > math.log(ENUMLIB_GROUPING_MAX_RAW_CONFIGS):
                print(f"[WARNING] Ordering space too large for exhaustive enumeration at cell size {test_size} "
                      f"(~10^{int(log_configs / math.log(10)):,} raw configurations > {ENUMLIB_GROUPING_MAX_RAW_CONFIGS:,} cap). "
                      f"Skipping enumlib.")
                break
            try:
                est = EnumerateStructureTransformation(
                    min_cell_size=test_size,
                    max_cell_size=test_size,
                    timeout=ENUMLIB_TIMEOUT_MINUTES
                )
                ordered_list = est.apply_transformation(disordered_struct, return_ranked_list=3)

                if ordered_list:
                    return pack([d['structure'] for d in ordered_list], 'enumlib')
            except Exception:
                # Enumlib throws an error if this test_size does not yield integer atom counts,
                # when enum.x times out, or when the binaries are missing entirely.
                continue

        if symmetrize:
            print("[WARNING] Rigorous enumeration failed at all test sizes. Falling back.")

        # Construct the ordering supercell exactly as the historical manual fallback did.
        try:
            min_fraction = 1.0
            for site in disordered_struct:
                for occ in site.species.values():
                    if occ < 0.999:
                        min_fraction = min(min_fraction, occ)

            if min_fraction > 0.99:
                return pack([disordered_struct], 'already_ordered')

            expansion = int(round(1.0 / min_fraction))
            expansion = min(expansion, 8)

            scaling_matrix = [expansion, 1, 1]
            if expansion == 4:
                scaling_matrix = [2, 2, 1]
            elif expansion >= 8:
                scaling_matrix = [2, 2, 2]

            s_super = disordered_struct.copy()
            s_super.make_supercell(scaling_matrix)

            labels_super = None
            if sublattice_labels is not None and len(sublattice_labels) == disordered_struct.num_sites:
                n_images = int(np.prod(scaling_matrix))
                labels_super = []
                for label in sublattice_labels:
                    labels_super.extend([label] * n_images)
                if len(labels_super) != s_super.num_sites:
                    labels_super = None

            site_groups = defaultdict(list)
            for i, site in enumerate(s_super):
                comp_key = tuple(sorted((el.symbol, float(occ)) for el, occ in site.species.items()))
                label = labels_super[i] if labels_super is not None else None
                site_groups[(label, comp_key)].append(i)
        except Exception as e:
            print(f"[ERROR] Could not construct ordering supercell: {e}. Returning disordered structure.")
            return pack([disordered_struct], 'disordered')

        # --- Attempt 2: SQS ordering on the same supercell size as the manual fallback ---
        if sqs:
            try:
                sqs_template = s_super.copy()
                composition_entries = []

                for (_label, comp_key), indices in site_groups.items():
                    fractions = {el_sym: occ for el_sym, occ in comp_key}
                    counts = self._integer_counts_from_fractions(fractions, len(indices))
                    if sum(counts.values()) != len(indices):
                        raise ValueError("SQS sublattice counts do not sum to the number of sites.")

                    entry = {'sites': [int(i) for i in indices]}
                    entry.update(counts)
                    composition_entries.append(entry)

                    # sqsgenerator requires an ordered input template. The placeholder species
                    # is redistributed according to the composition entry above; explicit site
                    # indices keep distinct parent sublattices isolated.
                    placeholder = comp_key[0][0]
                    for i in indices:
                        sqs_template.replace(i, placeholder)

                covered_sites = sorted(i for entry in composition_entries for i in entry['sites'])
                if covered_sites != list(range(s_super.num_sites)):
                    raise ValueError("SQS sublattice composition entries do not partition the ordering supercell.")

                sqs_results = self._run_sqs_ordering(
                    sqs_template,
                    composition_entries,
                    sqs_mode=sqs_mode,
                    sqs_iterations=sqs_iterations,
                    sqs_seed=sqs_seed,
                    max_results=3,
                )
                return pack([struct for struct, _obj in sqs_results], 'sqs')
            except Exception as e:
                print(f"[WARNING] SQS ordering failed ({type(e).__name__}: {e}). Falling back to manual ordering.")

        # --- Attempt 3: Farthest-Point Sampling (default and final fallback) ---
        try:
            return pack(self._fps_order_supercell(s_super, site_groups, n_results=3), 'fps')
        except Exception as e:
            print(f"[ERROR] FPS ordering failed: {e}. Returning disordered structure.")
            return pack([disordered_struct], 'disordered')

    def _scale_lattice(self, struct: Structure, return_min_distance: bool = False):
        """Scales lattice using average atomic radius. Handles disordered structures safely."""
        radii = []
        for s in struct:
            if s.is_ordered:
                if s.specie.atomic_radius: radii.append(float(s.specie.atomic_radius))
            else:
                try:
                    avg_r = sum(float(el.atomic_radius) * amt for el, amt in s.species.items() if el.atomic_radius)
                    total_occ = sum(s.species.values())
                    if total_occ > 0: radii.append(avg_r / total_occ)
                except Exception: continue

        if not radii:
            return (struct, None) if return_min_distance else struct
        
        avg_radius = np.mean(radii)
        estimated_packing = 0.60 
        ideal_vol_per_atom = (4/3 * np.pi * (avg_radius ** 3)) / estimated_packing
        ideal_total_vol = ideal_vol_per_atom * struct.num_sites
        
        if ideal_total_vol > struct.volume:
            struct.scale_lattice(ideal_total_vol)
            
        final_min_dist = None
        if struct.num_sites > 1:
            distances = struct.distance_matrix
            off_diagonal = distances[~np.eye(struct.num_sites, dtype=bool)]
            if len(off_diagonal):
                min_dist = float(np.min(off_diagonal))
                final_min_dist = min_dist
                min_allowed_dist = max(0.8, avg_radius * 0.5)
                if 1e-12 < min_dist < min_allowed_dist:
                    scale_factor = min_allowed_dist / min_dist
                    scale_factor = min(scale_factor, 2.0)
                    new_volume = struct.volume * (scale_factor ** 3)
                    struct.scale_lattice(new_volume)
                    final_min_dist = min_dist * scale_factor
        if return_min_distance:
            return struct, final_min_dist
        return struct

    def _sanity_check(self, struct: Structure, min_dist: Optional[float] = None) -> bool:
        """Checks for density and atomic overlaps."""
        if struct.density < 0.1: 
            self._debug(f"[DEBUG] Sanity Fail: Density too low ({struct.density:.2f})")
            return False
        if struct.density > 60:
            self._debug(f"[DEBUG] Sanity Fail: Density too high ({struct.density:.2f})")
            return False
        
        if struct.num_sites <= 1:
            return True

        if min_dist is None:
            distances = struct.distance_matrix
            off_diagonal = distances[~np.eye(struct.num_sites, dtype=bool)]
            if len(off_diagonal) == 0:
                return True
            min_dist = float(np.min(off_diagonal))
        
        if min_dist < 0.5: 
            self._debug(f"[DEBUG] Sanity Fail: Atoms overlap too closely ({min_dist:.3f} < 0.5A)")
            return False
        
        return True

    def _get_ratios_from_anon(self, anon_str: str) -> List[float]:
        matches = re.findall(r'([A-Z])(\d*)', anon_str)
        counts = []
        for _, count in matches:
            counts.append(float(count) if count else 1.0)
        total = sum(counts)
        return [c / total for c in counts]

    def _calculate_rmsd(self, list1: List[float], list2: List[float]) -> float:
        total2 = sum(list2)
        norm2 = [x / total2 for x in list2]
        if len(list1) != len(norm2): return 999.0
        sq_diff = [(a - b)**2 for a, b in zip(list1, norm2)]
        return math.sqrt(sum(sq_diff) / len(list1))

    def _select_best_prototype(self, prototypes: List[Dict[str, Any]], current_comp: Composition) -> Optional[Dict[str, Any]]:
        for proto in prototypes:
            return proto 
        return prototypes[0] if prototypes else None
# Helper functions for data loading

