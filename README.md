# ProtoCSP

<p align="center">
  <img src="https://raw.githubusercontent.com/rogeriog/ProtoCSP/master/imgs/ProtoCSP_logo.png" alt="ProtoCSP Logo" width="200"/>
</p>

**An automated toolkit for the accelerated discovery of solid solutions, high-entropy alloys, and complex crystals through prototype transmutation, combinatorial superstructure generation, and machine learning interatomic potential (MLIP) validation.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-black.svg)](https://github.com/rogeriog/ProtoCSP)

---

## Overview

ProtoCSP (Prototype-based Crystal Structure Prediction) is an open-source Python framework designed to seamlessly integrate with [VibroML](https://github.com/rogeriog/VibroML) for advanced materials discovery. It navigates the complex chemical spaces of novel solid solutions and alloying by generating initial structural guesses and combinatorial ordered superstructures.

When investigating materials that suffer from geometric frustration or dynamical instability, ProtoCSP and VibroML operate iteratively. While VibroML maps competing lower-symmetry polymorphs, ProtoCSP systematically models targeted alloying across these phases to evaluate thermodynamic stability, allowing researchers to chemically engineer away lattice instabilities.

The tool operates in two primary modes:
1. **Combinatorial Superstructure Generation** for exploring solid solutions and fractional stoichiometries.
2. **Prototype Retrieval and Substitution** for "cold start" discovery of entirely novel compounds leveraging the LeMat-Bulk dataset.

---

## Features

### Core Capabilities
* **Combinatorial Superstructure Generation:** For targeted fractional compositions (e.g., Cs₂(K₀.₈Na₀.₂)In(I₀.₆₇Br₀.₃₃)₆), ProtoCSP generates exact integer-ratio supercells and enumerates all symmetrically distinct atomic orderings.
* **Exact Stoichiometry Matching:** Queries an indexed library of anonymized stoichiometries (e.g., ABC₃) to retrieve parent structures that match the target composition exactly.
* **Intelligent Chemical Substitution:** Maps target elements ($T$) to prototype species ($P$) by ranking both according to their Pauling electronegativity ($\chi$). The mapping $f: T \to P$ ensures electropositive target elements occupy electropositive sites, minimizing the risk of placing cations in anion positions.
* **Physical Validity Checks:** Isotropicaly scales unit cell lattice vectors based on the sum of covalent radii to prevent atomic overlap, followed by rigorous density checks to filter out unphysical configurations.
* **Complex Alloy Support:** For compositions with $>4$ elements where exact matches are rare, ProtoCSP employs a fuzzy matching algorithm identifying prototypes with overlapping element sets, followed by random substitution and decorrelation of site occupancy.

### MLIP Integration
Generated configurations can be immediately evaluated and relaxed to pinpoint the lowest-energy atomic ordering. ProtoCSP supports multiple equivariant and graph-based MLIP engines:
* **MACE (Message Passing Atomic Cluster Expansion):** Medium-omat and other MACE-MP models (Highly recommended for high-frequency mode accuracy).
* **eSEN (equivariant Smooth Energy Network):** Equivariant Transformer from the Open Catalyst Project (eSEN-30M-OMA).
* **UMA (Universal Models for Atoms):** Meta FAIR's universal machine-learning models (UMA-m-1p1).
* **M3GNet (Materials 3-body Graph Network):** Invariant graph neural network architecture incorporating 3-body interactions.

---

## Installation

### Prerequisites
* Python 3.8 or higher
* pip package manager

### Step 1: Clone the Repository
```bash
git clone [https://github.com/rogeriog/ProtoCSP.git](https://github.com/rogeriog/ProtoCSP.git)
cd ProtoCSP
````

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install ProtoCSP itself as a package (provides the `protocsp` command):

```bash
pip install protocsp            # core
pip install "protocsp[sqs]"     # + SQS generation support
pip install "protocsp[mace]"    # + MACE MLIP engine
pip install -e .                # editable install from this repo
```

`sqsgenerator` is optional and is needed only for `--sqs`. Pip wheels require glibc >= 2.34. On older-glibc clusters, install the conda-forge build instead (`conda install -c conda-forge sqsgenerator`); the tested 0.4.9 conda-forge package exposes the 0.5-style API used by ProtoCSP.

### Optional MLIP Dependencies

For MLIP evaluation and structural relaxation, install the corresponding packages:

```bash
# MACE (recommended)
pip install mace-torch

# FairChem (eSEN/UMA)
pip install fairchem

# M3GNet
pip install m3gnet
```

-----

## Loading the LeMat Database

ProtoCSP requires the LeMat-Bulk dataset for prototype retrieval and structure generation. The database is hosted on HuggingFace and can be downloaded as parquet files for efficient loading.

### Prerequisites

* **Disk Space:** ~3.2GB for the parquet files
* **Dependencies:** `huggingface_hub` (included in requirements.txt)

### Download Instructions

If you installed ProtoCSP from PyPI (or `pip install -e .`), use the bundled
command from wherever you want the data:

```bash
protocsp-download                        # -> ./lemat_parquet_files/compatible_pbe/ (~3 GB)
protocsp-download --subset unique_pbe    # previous default (LeMat-BulkUnique), not recommended
protocsp-download --output-dir /path     # custom location
```

Alternatively, run the repo script directly:

```bash
python lemat_database_scripts/lemat_parquet_download.py
```

Either downloads the LeMat-Bulk dataset (`compatible_pbe` configuration, 5.3M structures) and saves the parquet files to `lemat_parquet_files/compatible_pbe/`.

**Why LeMat-Bulk and not LeMat-BulkUnique (the default up to 1.3.x).** LeMat-BulkUnique is a
de-duplicated subset of LeMat-Bulk, but the de-duplication dropped many experimentally reported
phases without keeping an equivalent structure: 44% of Materials Project entries are missing,
including R-3m Bi2Te3 (mp-34202), antifluorite Mg2Si (mp-1367), P-3m1 Mg3Sb2 (mp-2646) and the
correctly ordered half-Heusler ZrNiSn (mp-924129). On 19 textbook thermoelectrics ProtoCSP returned
the reported space group for 14 with `compatible_pbe` versus 7 with `unique_pbe`. Including LeMat's
`non_compatible` configuration made results worse (12/19), so it is not downloaded.

### Configuration

ProtoCSP is configured to use the parquet files by default:

* The `--index` parameter (of `protocsp` / `main.py`) defaults to `lemat_parquet_files/compatible_pbe/`
* No additional configuration is needed if you use the default download location

### Automatic partitioning (first use)

The raw shards order rows arbitrarily, so every formula lookup would
decompress large parts of the dataset. The first time ProtoCSP is pointed at
a shard directory it therefore rewrites the data automatically into a single
parquet file sorted by anonymous formula and energy per atom (in a sibling
`*_by_anon/sorted_by_anon/data.parquet`). Each formula class then occupies a
contiguous byte range, so parquet row-group statistics let queries skip
straight to it — typical lookups are sub-second even for classes with ~1M
rows (measured: ~1.4s worst case vs ~40s on raw shards).

* Fully automatic and parallel (uses available cores, memory-bounded at
  ~10GB peak, so run it on a compute node on shared clusters); a one-time cost
  of ~2-5 minutes (measured: 4m50s and 9.5GB peak for the 5.3M-structure
  `compatible_pbe`, 8 cores)
* After the build is validated, the original shards are deleted — the sorted
  file contains identical data, keeping both would double disk usage
* Re-running the download script later (new shards) triggers an automatic rebuild
* Set `PROTOCSP_KEEP_SOURCE=1` to keep the raw shards after the build
  (before 1.4.0 this made every start-up rebuild the database; fixed)
* To use a custom path, specify it with the `--index` flag:
```bash
python main.py SrTiO3 --index /path/to/your/parquet/files
```

### Verification

To verify the database is loaded correctly, run a simple test:

```bash
cd ..
python main.py SrTiO3 --top-k 1 --verbose
```

If successful, you should see output indicating that ProtoCSP built the sorted-parquet layout and retrieving structures from the database.

-----

## Quick Start

### Basic Structure Generation

Generate structural guesses for a simple oxide using cold-start prototype retrieval:

```bash
python main.py SrTiO3 --top-k 10 --save-cif
```

Generate combinatorial guesses for a doped perovskite:

```bash
python main.py La0.5Sr0.5MnO3 --top-k 5 --verbose
```

Generate complex alloy structure candidates using fuzzy matching:

```bash
python main.py Fe0.8C0.1Mn0.05Cr0.03Ni0.02 --top-k 5 --verbose
```

### With MLIP Evaluation

Evaluate candidates with MACE and compute formation energies:

```bash
python main.py SrTiO3 --mlip --engine mace --top-k 5
```

Relax candidates with an MLIP to find the lowest-energy ordering:

```bash
python main.py La0.5Sr0.5MnO3 --mlip --engine mace --fmax 0.01 --save-cif
```

### Fast Tensor Generation Mode (--fast)

For high-throughput screening of **fixed-topology** structures, use the `--fast` flag with a JSON configuration. This bypasses pymatgen overhead and generates batched tensor arrays directly (100+ configs in milliseconds).

**Two substitution models are supported:**

#### 1. Partial Substitution (HEA / Alloys)
For single-site alloying where the host fraction represents the percentage of sites to substitute.

```bash
python main.py example_hea_config.json --fast --output-dir ./output
```

Example config (`example_hea_config.json`):
```json
{
  "experiment_name": "FeCrNiCo_HEA",
  "base_structure": "Fe_bcc.cif",
  "supercell_target_atoms": 128,
  "composition_ranges": {
    "host": {"Fe": [0.20, 0.50, 0.10]},
    "substitutional": {"Cr": [0.30, 0.50, 0.10], "Ni": [0.30, 0.50, 0.10], "Co": [0.20, 0.40, 0.10]}
  },
  "samples_per_composition": 5
}
```
- `host` fraction = % of total sites to substitute (not final composition)
- `substitutional` ratios must sum to 1.0 (they fill the substituted sites)
- Uses **global shuffling** (all sites equivalent)

#### 2. Site-Specific Substitution (Perovskites / Multi-sublattice)
For structures with multiple Wyckoff positions, where each elemental site substitutes independently.

```bash
python main.py example_perovskite_sites.json --fast --output-dir ./output
```

Example config (`example_perovskite_sites.json`):
```json
{
  "experiment_name": "Perovskite_Sublattice_Alloying",
  "base_structure": "base_K2NaAlF6.cif",
  "supercell_target_atoms": 160,
  "site_substitutions": {
    "K": {"substitution_fraction": [0.0, 0.5, 1.0], "substituents": {"Cs": 0.4, "Rb": 0.3, "Na": 0.3}},
    "Al": {"substitution_fraction": [0.0, 0.5], "substituents": {"Ti": 0.5, "Mn": 0.5}},
    "F": {"substitution_fraction": [0.0, 0.2], "substituents": {"Cl": 0.8, "Br": 0.2}}
  },
  "samples_per_composition": 5
}
```
- Each site type (K, Al, F) substitutes independently
- Uses **sublattice-restricted shuffling** (e.g. Cs only on K sites, Ti only on Al sites, etc.)


#### Converting NPZ to CIF

The fast mode outputs tensors as NPZ files. Convert to CIF for visualization:

```bash
python protocsp/tensor_generator.py convert output/tensor_data.npz \
  --output-dir ./cif --metadata output/tensor_metadata.json --max-structures 10
```

-----

## Command-Line Options

### Main Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `composition` | Target chemical composition (required) OR path to JSON config for `--fast` mode | - |
| `--output-dir` | Output directory for generated structures | `./generated_structures` |
| `--top-k` | Number of candidates to generate | 5 |
| `--max-bases` | Maximum different parent structures to use | 3 |
| `--fast` | Use fast tensor generation pipeline (requires JSON config) | - |

### Generation Options

| Argument | Description |
|----------|-------------|
| `--min-atoms` | Minimum atoms in supercell (default: 20 for the doping paths; the smallest exact supercell for host substitution) |
| `--max-atoms` | Maximum atoms in generated supercells, interstitials included (default: 1000). When no cell within the limit reproduces the composition exactly, the closest composition within it is built and every element keeps at least one atom (`dopant_concentration_raised`); larger cells only when this is raised explicitly |
| `--max-composition-mismatch` | Optional maximum allowed target/generated atomic-fraction L1 mismatch; unset by default so approximate candidates are still returned with fidelity warnings |
| `--randomize-scaling` | Randomize supercell dimensions for diversity |
| `--symmetrize` | Use enumlib exhaustive enumeration (ordered, Ewald-ranked arrangements) in both doping and grouping paths instead of the default farthest-point sampling. Costs seconds per structure even when trivial, so it is intended for small careful batches rather than high-throughput generation |
| `--sqs` | Use sqsgenerator special-quasirandom ordering for substitutional solid solutions, including grouping-based ordering for composition-only fractional targets. Models a random alloy; use only when the real material is disordered |
| `--allow-disordered` | Permit fractional-occupancy output from the doping path instead of ordering substitutions. Such structures are useful for analysis or ordering workflows, but are not valid relaxation/DFT inputs |
| `--site-map` | JSON assignment of target elements to host sublattices, e.g. `'{"Ni": "Fe"}'`; values may be weighted objects such as `'{"Te": {"Sb": 3, "I": 2}}'` to split one element over sublattices |
| `--base-cif` | Use a manual CIF file as structural base |
| `--save-cif` | Save generated structures as CIF files |
| `--lemat-curation {auto,on,off}` | LeMat-specific ranking of database entries (default `auto`: on when `--index` has the LeMat-Bulk schema, off for other libraries). See [LeMat curation](#lemat-curation) |
| `--skip-symmetry-analysis` | Skip final spglib symmetry analysis for faster high-throughput generation; space-group and centrosymmetry metadata will then be unavailable |
| `--verbose` | Print detailed progress information |

### MLIP Options

| Argument | Description |
|----------|-------------|
| `--mlip` | Activate MLIP energy evaluation |
| `--no-relax` | Skip relaxation, only compute single-point energies |
| `--engine` | MLIP engine: `mace`, `esen`, `uma`, `m3gnet` |
| `--fmax` | Force tolerance for relaxation (eV/Å) |
| `--checkpoint-model` | Path to checkpoint file (required for eSEN/UMA) |

-----

## How It Works

ProtoCSP effectively translates theoretical discovery into computable structures through two main pathways:

### I. Combinatorial Superstructure Generation for Alloying

When exploring solid solutions to relieve geometric frustration, ProtoCSP takes a base crystal structure (e.g., a specific polymorph mapped by VibroML) and a target fractional composition. It automatically scales exact integer-ratio supercells, enumerates all symmetrically distinct atomic orderings using Pymatgen/ASE algorithms, and interfaces directly with an MLIP engine to perform rapid relaxations. This isolates the lowest-energy atomic ordering, which can then be fed back into VibroML for rigorous thermal stability tracking.

### II. Prototype Retrieval and Substitution (Cold Start)

To explore new chemical spaces without known starting structures, ProtoCSP queries the LeMat-Bulk dataset:

1.  **Retrieval:** Searches an indexed library of anonymized stoichiometries.
2.  **Chemical Substitution:** Uses fast heuristic element mapping (largely Pauling electronegativity and prototype-family similarity) to construct candidate substitutions. This is a speed-oriented hypothesis-generation step, not proof of oxidation-state or crystallographic-site correctness.
3.  **Scaling & Validation:** Scales substituted lattice vectors isotropically using atomic-radius heuristics and applies density/overlap sanity checks. Exact unmodified database matches are not rescaled.

### How the formula is read (host substitution)

ProtoCSP takes the way a formula is written as the author's statement of what the
material is:

* **Whole numbers** (`Bi2Te3`, `Cs3SbBiI9`, `Cu2ZnSnS4`) name a stoichiometric,
  possibly ordered compound: exact database match, then transmutation of a parent of
  the same stoichiometry class. Transmutation parents whose sites keep their
  oxidation states (pymatgen charge-balance guess) are tried first, so a missing
  Cu2ZnSnS4 comes from a Cu⁺₂M²⁺Sn⁴⁺X²⁻₄ analogue rather than from whatever shares
  the most elements. A transmutation whose parent fails this check is still returned
  when nothing better exists, but carries `transmutation_charge_mismatch` or
  `transmutation_charge_unverified`.
* **Fractional amounts** (`Pb0.95Sn0.05TiO3`, `Bi2Te2.7Se0.3`, `La0.5Sr0.5MnO3`)
  describe substituted sites. ProtoCSP merges each fractional element into the site
  of a more abundant, chemically similar element so that every site adds up to a
  whole number **at the written scale** (Pb0.95 + Sn0.05 = 1 → PbTiO3), looks that
  host compound up, and substitutes in the smallest supercell that reproduces the
  composition exactly (100 atoms for Pb0.95Sn0.05TiO3, a doubled LaMnO3 for
  La0.5Sr0.5MnO3). Equal amounts are resolved by the order they are written in
  (La first → LaMnO3; the SrMnO3 reading is offered as the next candidate).
  Metadata: `method_family: host_substitution` and a `host_plan` record.
* **Amounts are never rescaled.** A formula normalized to 1 is read as an alloy:
  `Si0.8Ge0.2` → Si with Ge; `Bi0.4Te0.6` is *not* Bi2Te3 (write `Bi2Te3` for that)
  and is built by the doping path. Steels (`Fe0.8C0.1Mn0.05Cr0.03Ni0.02`) have no
  host compound because C does not share the metal site, so the Fe-based doping path
  with interstitial C runs as before.
* **Off-stoichiometry.** A site written below its whole number becomes vacancies on
  that sublattice (`Cu1.98Se` → Cu2Se with 1 Cu removed per 50 formula units), up to
  10 % per site. A site written above its whole number keeps the whole number and the
  excess atoms of that element are inserted into voids (`Cu2.04Se` → Cu2Se + Cu;
  `Mg3.5Sb2`, the usual Mg-rich synthesis → Mg3Sb2 + 0.5 Mg), recorded as
  `excess_inserted` and flagged `host_site_interstitials`.
* **Substituted vs. added.** An element only substitutes into a site whose own amount
  is fractional (`Na0.02Pb0.98Te`: Na on Pb), and only if it is itself written with a
  fractional amount (`Sb2` in `Mg3.5Sb2` has its own sites). Otherwise it may be an
  addition that goes into voids (`Yb0.2Co4Sb12`: CoSb3 with Yb in the cages;
  `Tl0.7Co4Sn0.75Sb11.25`: CoSb3 with Sn on Sb and Tl added; `Na0.02PbTe`: PbTe with
  added Na), recorded as `interstitials_per_formula_unit`. All additions together are
  at most 15 % of the host atoms and are never combined with vacancies.
* **Atom limit.** The cell is the smallest one that makes the composition exact, up to
  `--max-atoms` (1000). If none exists, the closest composition within the limit is
  built; an element too dilute for it is raised to one atom rather than dropped, and the
  candidate carries `dopant_concentration_raised` with the target and generated
  fractions in `raised_concentrations`. Vacancies and interstitial excess implied by
  the formula are treated the same way: never rounded away, raised to one if the cell
  is too small, and flagged.
* **No host reading.** When no compound reproduces the written sites (e.g.
  `Cu2.5Sn0.5Sb0.5Se3.5` = Cu2SnSe3 + Cu3SbSe4, a two-phase nominal composition), the
  earlier strategies run and the candidates carry `no_host_compound_reading`.

Site choice uses amounts, cation/anion role and electronegativity only; it does not
consider coordination, so dopants whose preferred site differs from the one these
rules suggest should be given explicitly with `--site-map`.

### LeMat curation

LeMat-Bulk merges Materials Project, OQMD and Alexandria. Ranking its entries by
raw DFT energy per atom, as ProtoCSP did up to 1.3.x for exact matches and for
the choice of doping/transmutation parents, selects artefacts:

* **Per-source energy offsets.** Even entries labelled PBE and
  `cross_compatibility=True` carry source-dependent offsets (the lowest Zr entry
  is -6.73 eV/atom in MP vs. -8.50 in Alexandria), so ZrNiSn and TiNiSn were
  assigned non-Heusler polymorphs 0.6-0.7 eV/atom "below" the half-Heusler.
* **Cells with vacuum.** For formulas such as Bi2Te3, PbTe, Sb2Te3 and Cu2Se most
  entries are cells at 2-4x the bulk volume per atom; some had the lowest energy
  (Bi2Te3 was returned at 3.7 g/cm³ instead of ~7.7).
* **Broken entries.** Sb2Te3 `mp-1079094` sits ~1 eV/atom below every other source.

With curation on (default for LeMat), entries of each reduced formula are:

1. filtered: volume per atom above 1.5x the formula's densest entry is dropped;
2. scored by formation energy against the **same source's** elemental
   references, which cancels the per-source offsets;
3. checked across sources: an entry more than 0.5 eV/atom below the best
   formation energy of every other source is dropped;
4. ranked by that formation energy (exact matches and parent selection alike).

On 20 textbook thermoelectrics this removes all vacuum and broken picks and
fixes e.g. ZrNiSn, while keeping correct distorted ground states (SnSe Pnma,
CaMnO3 Pnma). It cannot recover structures absent from LeMat-Bulk "unique"
(e.g. R-3m Sb2Te3, antifluorite Mg2Si), which is one reason the default
database is now LeMat-Bulk `compatible_pbe` (see *Loading the LeMat Database*);
there curation lifts the reported-phase rate from 11/19 to 14/19. The polymorph
caveat below still applies. Use `--lemat-curation off` to reproduce 1.3.x rankings.

-----

## Output

### Console Output

For each candidate, ProtoCSP reports:

  * Reduced formula
  * Source prototype ID
  * Parent space group
  * Final space group (after generation)
  * Volume (Å³)
  * Composition-fidelity tier and target/generated-composition mismatch
  * Machine-readable warnings (for example, large supercells or multiple exact database candidates)
  * Energy per atom & Formation energy per atom (if `--mlip` is enabled)

### Files Generated

  * **CIF files:** Optional output for visualization (VESTA) or external workflows.
  * **Generation metadata JSON:** Always written as `<composition>_generation_metadata.json`. It records run settings, generation method, parent prototype, composition mismatch, exact-candidate multiplicity, symmetry/centrosymmetry facts, and warnings for every candidate.
  * **MLIP JSON summary:** Additional MLIP evaluation results with energies, physical metrics, and rankings when `--mlip` is enabled.

### Interpreting fidelity metadata

ProtoCSP distinguishes composition fidelity from experimental phase certainty. A `Database Exact Match` preserves the database geometry and means that the chemical composition exists in the prototype database; it does **not** prove that the selected polymorph is the experimentally measured phase. When several exact database candidates exist, the output records `exact_candidate_count`, `exact_candidate_rank`, and the selection rule (`exact_candidate_selection`: `lemat_formation_energy_per_atom_first` with LeMat curation, `lowest_energy_per_atom_first` otherwise; the formation energy used is stored as `lemat_formation_energy_per_atom_eV`). For solid solutions, prototype-transferred or ordered approximants should be interpreted as hypotheses: inspect `composition_l1_mismatch`, `method_family`, supercell size, and warnings before using them for structure-sensitive property prediction. For piezoelectric or other symmetry-constrained applications, use `structural_facts.is_centrosymmetric` as a cheap consistency check; filtering remains application-specific and is not imposed by default.

-----

## Authors & Citation

**Rogério Almeida Gouvêa** and **Gian-Marco Rignanese** *Institute of Condensed Matter and Nanosciences, Université Catholique de Louvain, Louvain-la-Neuve, Belgium.*

If you use ProtoCSP in your research, please cite our corresponding paper:

```bibtex
@article{Gouvea2024VibroML,
  title = {VibroML: an automated toolkit for high-throughput vibrational analysis and dynamic instability remediation of crystalline materials using machine-learned potentials},
  author = {Gouv{\^e}a, Rog{\'e}rio Almeida and Rignanese, Gian-Marco},
  year = {2024},
  url = {[https://github.com/rogeriog/ProtoCSP](https://github.com/rogeriog/ProtoCSP)}
}
```

-----

## License

This project is licensed under the MIT License - see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.

-----

## Contact

For questions, issues, or contributions, please open an issue on GitHub or contact the authors:

  * Rogério Almeida Gouvêa: rogeriog.em@gmail.com
  * Gian-Marco Rignanese: gian-marco.rignanese@uclouvain.be

-----

## Acknowledgments

ProtoCSP builds upon several open-source projects:

  * [VibroML](https://github.com/rogeriog/VibroML) for dynamical stability analysis.
  * [pymatgen](https://github.com/materialsproject/pymatgen) for crystal structure analysis.
  * [ASE](https://wiki.fysik.dtu.dk/ase/) for atomic simulation.
  * [LeMat-Bulk](https://lematerial.org/) database for structure data.
  * [MACE](https://github.com/ACEsuit/mace), [FairChem](https://github.com/FAIR-Chem/fairchem), and other MLIP developers.
