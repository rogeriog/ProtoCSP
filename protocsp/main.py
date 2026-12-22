#!/usr/bin/env python3
"""
ProtoCSP Main Script

Usage (Standard Mode):
    python main.py [options] <composition>

Usage (Fast Tensor Mode):
    python main.py [options] <config.json> --fast

Options:
    --output-dir DIR    Directory to save generated structures (default: ./generated_structures)
    --top-k K           Number of top candidates to generate (default: 5)
    --save-cif          Save generated structures as CIF files
    --verbose           Print detailed progress information
    --index PATH        Path to LeMat parquet folder, parquet file, or glob pattern (default: lemat_parquet_files/compatible_pbe/)
    --fast              Use fast tensor generation pipeline (requires JSON config file)
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import List
import json
from pymatgen.io.ase import AseAtomsAdaptor

try:
    from pymatgen.core import Structure
except ImportError:
    print("Error: 'pymatgen' library not found. Please run 'pip install pymatgen'")
    sys.exit(1)

try:
    from . import __version__
    from .core import ProtoCSP
    from .tensor_generator import TensorGenerator, run_fast_pipeline
except ImportError:
    try:
        from protocsp import __version__
    except ImportError:
        __version__ = "unknown"
    from core import ProtoCSP
    from tensor_generator import TensorGenerator, run_fast_pipeline


def _import_mlip_utils():
    try:
        from . import mlip_utils
    except ImportError:
        import mlip_utils
    return mlip_utils


def save_structures_as_cif(candidates: List[dict], composition: str, output_dir: str, suffix: str = ""):
    """
    Saves generated structures as CIF files with meaningful filenames.

    Args:
        candidates: List of candidate dictionaries with 'structure', 'id', 'method', etc.
        composition: Chemical formula
        output_dir: Output directory
        suffix: Optional string to append to filename (e.g., '_unrelaxed', '_relaxed')
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nSaving {len(candidates)} structures to {output_dir}/ (Suffix: '{suffix}')")

    for i, entry in enumerate(candidates):
        try:
            struct = entry['structure']

            # Clean composition string (remove spaces, special chars)
            clean_comp = composition.replace(' ', '').replace('(', '').replace(')', '')

            # Get method and source ID
            method = entry.get('method', 'unknown')
            source_id = entry.get('id', 'unknown')

            # Simplify method name for filename
            method_short = method.split('(')[0].strip().replace(' ', '_').lower()
            clean_source = source_id.replace('/', '_').replace(':', '_')

            # Build filename: composition_method_source_rank_N_suffix.cif
            filename = f"{clean_comp}_{method_short}_{clean_source}_rank_{i+1}{suffix}.cif"
            filepath = os.path.join(output_dir, filename)

            struct.to(filename=filepath, fmt="cif")
            print(f"  [{i+1}] Saved: {filename}")
        except Exception as e:
            print(f"  [ERROR] Failed to save structure {i+1}: {e}")

def write_generation_metadata(candidates: List[dict], args, generation_time: float) -> str:
    """Write machine-readable generation provenance and fidelity metadata."""
    os.makedirs(args.output_dir, exist_ok=True)
    clean_comp = args.composition.replace(' ', '').replace('(', '').replace(')', '').replace('/', '_')
    json_path = os.path.join(args.output_dir, f"{clean_comp}_generation_metadata.json")

    candidate_data = []
    for i, entry in enumerate(candidates):
        struct = entry['structure']
        candidate_data.append({
            "rank": i + 1,
            "formula": struct.composition.reduced_formula,
            "source_id": entry.get('id') or entry.get('parent_id', 'Unknown'),
            "parent_id": entry.get('parent_id'),
            "parent_formula": entry.get('parent_formula', 'Unknown'),
            "parent_space_group": entry.get('parent_space_group', 'Unknown'),
            "method": entry.get('method', 'Unknown'),
            "method_family": entry.get('method_family', 'unknown'),
            "space_group": entry.get('space_group', 'Unknown'),
            "num_sites": int(struct.num_sites),
            "volume_A3": round(float(struct.volume), 3),
            "density_g_cm3": round(float(struct.density), 4),
            "exact_candidate_count": entry.get('exact_candidate_count'),
            "exact_candidate_rank": entry.get('exact_candidate_rank'),
            "exact_candidate_selection": entry.get('exact_candidate_selection'),
            "fidelity": entry.get('fidelity', {}),
            "structural_facts": entry.get('structural_facts', {}),
            "warnings": entry.get('warnings', []),
            "database_energy_per_atom_eV": entry.get('database_energy_per_atom'),
            # LeMat curation provenance (None when curation is off or for generated
            # structures): formation energy against the entry's own source's elemental
            # references (the quantity exact matches are ranked by), and how many
            # vacuum/low-density cells were removed for the formula.
            "lemat_formation_energy_per_atom_eV": entry.get('lemat_formation_energy_per_atom'),
            "lemat_volume_outliers_removed": entry.get('lemat_volume_outliers_removed'),
            # Host-first substitution provenance (None for other methods): the database
            # compound used as host, which target element went onto which host site, and
            # how far the merged composition was from that integer host formula.
            "host_plan": entry.get('host_plan'),
            "formation_energy_per_atom_eV": entry.get('formation_energy_per_atom') if args.mlip else None,
            "total_energy_per_atom_eV": entry.get('energy_per_atom') if args.mlip else None,
            "total_energy_eV": entry.get('total_energy') if args.mlip else None
        })

    payload = {
        "metadata_schema_version": 1,
        "composition": args.composition,
        "num_candidates": len(candidates),
        "generation_time_seconds": round(float(generation_time), 4),
        "settings": {
            "top_k": args.top_k,
            "max_bases": args.max_bases,
            "min_atoms": args.min_atoms,
            "max_atoms": getattr(args, 'max_atoms', None),
            "max_composition_mismatch": getattr(args, 'max_composition_mismatch', None),
            "randomize_scaling": bool(args.randomize_scaling),
            "symmetrize": bool(args.symmetrize),
            "sqs": bool(args.sqs),
            "sqs_mode": args.sqs_mode,
            "sqs_iterations": args.sqs_iterations,
            "sqs_seed": args.sqs_seed,
            "allow_disordered": bool(getattr(args, 'allow_disordered', False)),
            "base_cif": args.base_cif,
            "site_map": getattr(args, 'site_map_parsed', getattr(args, 'site_map', None)),
            "check_symmetry": not getattr(args, 'skip_symmetry_analysis', False),
            "lemat_curation": getattr(args, 'lemat_curation_effective', None),
            "mlip": bool(args.mlip),
            "mlip_relaxation": bool(args.mlip and not args.no_relax),
            "engine": args.engine if args.mlip else None,
            "fmax": args.fmax if args.mlip else None
        },
        "candidates": candidate_data
    }

    with open(json_path, 'w') as f:
        json.dump(payload, f, indent=2)
    return json_path


def compute_reference_energies(comp_str: str, generator: ProtoCSP, calc, engine: str, fmax: float, output_dir: str, do_relax: bool) -> dict:
    """
    Finds the lowest energy pure element phases from the database, evaluates/relaxes 
    them with the MLIP, and returns their energy per atom (chemical potential).
    """
    from pymatgen.core import Composition
    from pymatgen.io.ase import AseAtomsAdaptor
    relax_structure = _import_mlip_utils().relax_structure

    comp = Composition(comp_str)
    elements = [e.symbol for e in comp.elements]
    
    adapter = AseAtomsAdaptor()
    mu_dict = {}
    
    entries = generator._get_entries("A")
    
    print("\n" + "-"*80)
    print(f"[INFO] Computing MLIP Reference Energies for Formation Energy")
    print("-" * 80)

    for el in elements:
        print(f"[INFO] Finding reference state for {el}...")
        el_entries = [e for e in entries if e.get('reduced_formula') == el]
        
        if not el_entries:
            print(f"  [WARNING] No pure phase found for {el} in database. Using 0.0 eV/atom.")
            mu_dict[el] = 0.0
            continue
            
        # Sort by database energy (lowest first) to get the ground state polymorph
        el_entries = [e for e in el_entries if e.get('energy_per_atom') is not None]
        if not el_entries:
            print(f"  [WARNING] No pure phase with valid energy found for {el}. Using 0.0 eV/atom.")
            mu_dict[el] = 0.0
            continue

        el_entries.sort(key=lambda x: x.get('energy_per_atom'))
        
        best_entry = generator._hydrate_entry(el_entries[0])
        if not best_entry:
            print(f"  [WARNING] Could not hydrate reference for {el}. Using 0.0 eV/atom.")
            mu_dict[el] = 0.0
            continue

        atoms = adapter.get_atoms(best_entry['structure'])
        atoms.calc = calc
        
        if do_relax:
            # Create a dedicated folder so logs don't overwrite
            ref_dir = os.path.join(output_dir, f"ref_{el}")
            print(f"  [{engine.upper()}] Relaxing reference {el}...")
            relaxed_atoms = relax_structure(atoms, calc, engine, fmax, ref_dir)
            if relaxed_atoms is not None:
                atoms = relaxed_atoms
                atoms.calc = calc # Ensure calculator is preserved
                
        try:
            energy = atoms.get_potential_energy()
            mu = energy / len(atoms)
            mu_dict[el] = mu
            print(f"  [INFO] Reference energy (\u03bc) for {el}: {mu:.4f} eV/atom")
        except Exception as e:
            print(f"  [ERROR] Failed to evaluate reference {el}: {e}")
            mu_dict[el] = 0.0
        
    return mu_dict

def evaluate_candidates_with_mlip(candidates: List[dict], calc, engine: str, do_relax: bool, fmax: float, output_dir: str, mu_dict: dict) -> List[dict]:
    """
    Evaluates, optionally relaxes, and calculates the formation energy of each candidate.
    """
    from pymatgen.io.ase import AseAtomsAdaptor
    relax_structure = _import_mlip_utils().relax_structure

    adapter = AseAtomsAdaptor()
    
    print(f"\n[INFO] Computing energies for {len(candidates)} candidates (Relaxation: {do_relax})...")
    for i, entry in enumerate(candidates):
        # ASE does not support partial occupancies, so fractional-occupancy
        # candidates (--allow-disordered output) cannot be evaluated or relaxed.
        if not entry['structure'].is_ordered:
            print(f"  [WARNING] Candidate {i+1} has fractional occupancies (disordered output). "
                  f"Skipping MLIP evaluation; order it first (e.g. without --allow-disordered).")
            entry['total_energy'] = None
            entry['energy_per_atom'] = None
            entry['formation_energy_per_atom'] = None
            entry.setdefault('warnings', [])
            if 'mlip_skipped_disordered_occupancy' not in entry['warnings']:
                entry['warnings'].append('mlip_skipped_disordered_occupancy')
            continue
        try:
            # Convert pymatgen Structure to ASE Atoms
            atoms = adapter.get_atoms(entry['structure'])
            atoms.calc = calc
            
            # --- RELAXATION STEP ---
            if do_relax:
                print(f"  [{engine.upper()}] Relaxes Candidate {i+1}...")
                # Print general information of the candidate
                
                cand_dir = os.path.join(output_dir, f"cand_{i+1}")
                relaxed_atoms = relax_structure(atoms, calc, engine, fmax, cand_dir)
                
                if relaxed_atoms is None:
                    print(f"  [WARNING] Relaxation failed or exploded for Candidate {i+1}. Skipping.")
                    entry['total_energy'] = None
                    entry['energy_per_atom'] = None
                    entry['formation_energy_per_atom'] = None
                    continue
                
                atoms = relaxed_atoms
                atoms.calc = calc
                entry['structure'] = adapter.get_structure(atoms)
            # -----------------------

            # Calculate total energy
            total_energy = atoms.get_potential_energy()
            energy_per_atom = total_energy / len(atoms)
            
            # Calculate Formation Energy
            comp = entry['structure'].composition
            frac_dict = {e.symbol: comp.get_atomic_fraction(e) for e in comp.elements}
            ref_energy = sum(frac_dict[el] * mu_dict.get(el, 0.0) for el in frac_dict)
            formation_energy = energy_per_atom - ref_energy
            
            # Update dictionary
            entry['total_energy'] = float(total_energy)
            entry['energy_per_atom'] = float(energy_per_atom)
            entry['formation_energy_per_atom'] = float(formation_energy)
            
            print(f"  [{engine.upper()}] Candidate {i+1} E_form: {formation_energy:.4f} eV/atom (E_tot: {energy_per_atom:.4f})")
        except Exception as e:
            print(f"  [ERROR] Failed to evaluate Candidate {i+1}: {e}")
            entry['total_energy'] = None
            entry['energy_per_atom'] = None
            entry['formation_energy_per_atom'] = None
            
    return candidates

def run_fast_mode(args) -> None:
    """
    Run the fast tensor generation pipeline.
    
    This function handles the --fast mode, which uses the TensorGenerator
    for high-throughput combinatorial structure generation.
    
    Args:
        args: Parsed command line arguments. args.composition should be
              a path to a JSON configuration file.
    """
    import numpy as np
    from ase.io import write
    
    config_path = args.composition
    
    if not os.path.exists(config_path):
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)
    
    if not config_path.endswith('.json'):
        print(f"[WARNING] Fast mode expects a JSON config file, got: {config_path}")
    
    print("[INFO] Running in FAST TENSOR MODE")
    print(f"[INFO] Configuration: {config_path}")
    
    # Run the tensor generation pipeline
    start_time = time.time()
    
    try:
        result = run_fast_pipeline(config_path, args.output_dir, save_cif=args.save_cif)
    except Exception as e:
        print(f"[ERROR] Fast pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    generation_time = time.time() - start_time
    
    # Unpack results
    atomic_numbers = result['atomic_numbers']
    positions = result['positions']
    cell = result['cell']
    metadata = result['metadata']
    
    B = atomic_numbers.shape[0]
    N = atomic_numbers.shape[1] if B > 0 else 0
    
    print(f"\n{'=' * 80}")
    print(f"TENSOR GENERATION COMPLETE ({B} configurations in {generation_time:.2f}s)")
    print(f"{'=' * 80}")
    print(f"Batch shape: atomic_numbers={atomic_numbers.shape}, positions={positions.shape}, cell={cell.shape}")
    
    # Save raw tensor data
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save as NPZ for efficient loading
    npz_path = os.path.join(args.output_dir, "tensor_data.npz")
    np.savez_compressed(
        npz_path,
        atomic_numbers=atomic_numbers,
        positions=positions,
        cell=cell
    )
    print(f"[INFO] Tensor data saved to {npz_path}")
    
    # Save metadata as JSON
    metadata_path = os.path.join(args.output_dir, "tensor_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"[INFO] Metadata saved to {metadata_path}")
    
    # --- MLIP EVALUATION FOR FAST MODE ---
    if args.mlip and B > 0:
        mlip_start = time.time()
        
        try:
            initialize_calculator = _import_mlip_utils().initialize_calculator
        except ImportError as e:
            print(f"\n[ERROR] Could not import MLIP utilities: {e}")
            sys.exit(1)
        
        print(f"\n[INFO] Initializing {args.engine.upper()} MLIP calculator for batched evaluation...")
        calc = initialize_calculator(
            engine=args.engine,
            model_name=args.model_name,
            checkpoint_model_path=args.checkpoint_model
        )
        
        if calc is not None:
            # For fast mode, we evaluate the tensor batches directly
            # This is where you would add custom batched MLIP evaluation
            print(f"[INFO] MLIP calculator ready. Batched evaluation should be implemented here.")
            print(f"[INFO] To evaluate: load {npz_path} and pass tensors to your MLIP.")
            
            # Optionally convert first few structures to ASE for single-point evaluation
            if not args.no_relax:
                print(f"\n[INFO] Converting first {min(3, B)} structures to ASE for verification...")
                try:
                    from ase import Atoms
                    from pymatgen.core import Element
                    
                    for i in range(min(3, B)):
                        z_array = atomic_numbers[i]
                        pos_array = positions[i]
                        cell_array = cell[i]
                        
                        symbols = [Element.from_Z(int(Z)).symbol for Z in z_array]
                        atoms = Atoms(
                            symbols=symbols,
                            positions=pos_array,
                            cell=cell_array,
                            pbc=True
                        )
                        atoms.calc = calc
                        
                        energy = atoms.get_potential_energy()
                        print(f"  [MLIP] Config {i}: E = {energy:.4f} eV ({energy/len(atoms):.4f} eV/atom)")
                except Exception as e:
                    print(f"  [WARNING] Verification evaluation failed: {e}")
        
        print(f"[INFO] MLIP preparation finished in {time.time() - mlip_start:.2f}s")
    
    print(f"\n{'=' * 80}")
    print("FAST MODE SUMMARY")
    print(f"{'=' * 80}")
    print(f"Total configurations: {B}")
    print(f"Atoms per configuration: {N}")
    print(f"Generation time: {generation_time:.2f}s")
    print(f"Output directory: {args.output_dir}")
    print(f"Tensor file: {npz_path}")
    print(f"{'=' * 80}\n")

def print_advisories(candidates: List[dict]) -> None:
    advice = {
        'multiple_exact_database_candidates': (
            'multiple exact database candidates: the selected polymorph is the lowest database-energy entry, '
            'not necessarily the experimental phase; use --top-k N to inspect alternatives'
        ),
        'generated_composition_mismatch_moderate': (
            'composition mismatch: increase --min-atoms/--max-atoms for a closer approximant, '
            'or set --max-composition-mismatch to reject approximate candidates'
        ),
        'generated_composition_mismatch_high': (
            'composition mismatch: increase --min-atoms/--max-atoms for a closer approximant, '
            'or set --max-composition-mismatch to reject approximate candidates'
        ),
        'large_generated_supercell': 'large generated supercell: consider lowering --max-atoms or using --skip-symmetry-analysis for throughput',
        'missing_target_elements': 'missing target elements: an element of the target is absent from the generated structure',
        'host_site_vacancies': (
            'vacancies: a site of the host compound is written below its whole number '
            '(e.g. Cu1.98Se), so the missing atoms were removed from that sublattice'
        ),
        'host_site_interstitials': (
            'interstitials: atoms written on top of the host compound (a site above its whole '
            'number, e.g. Cu2.04Se or Mg3.5Sb2, or a filler such as Tl0.7 in Tl0.7Co4Sn0.75Sb11.25) '
            'were inserted into voids; their positions are a geometric guess, relax before use'
        ),
        'dopant_concentration_raised': (
            'dopant raised: an element, vacancy or interstitial is too dilute to be represented within '
            '--max-atoms and was raised to one (see raised_concentrations in the metadata); raise '
            '--max-atoms to get closer to the written amount'
        ),
        'transmutation_charge_mismatch': (
            'transmutation charge mismatch: the parent prototype\'s sites carry different oxidation states '
            'than the target elements placed on them; no charge-consistent parent of this stoichiometry '
            'class was found, treat the structure as a weak hypothesis'
        ),
        'transmutation_charge_unverified': (
            'transmutation charge unverified: the parent prototype has no charge-balanced oxidation-state '
            'reading, so site-charge consistency could not be checked; treat the structure as a weak hypothesis'
        ),
        'no_host_compound_reading': (
            'no host compound: no database compound reproduces the written sites (an alloy of '
            'elements, interstitials, or a two-phase nominal composition); the structure comes '
            'from the fallback strategies and is not a substituted known compound'
        ),
        'disordered_occupancy_output': (
            'disordered occupancy output: partially occupied sites are not valid input for relaxation/DFT; '
            'use them for analysis or as input to an ordering workflow'
        ),
    }
    seen = []
    for entry in candidates:
        for warning in entry.get('warnings', []):
            if warning in advice and warning not in seen:
                seen.append(warning)
    if seen:
        print("Advisories:")
        for warning in seen:
            print(f"  - {advice[warning]}")
        print()


def main():
    parser = argparse.ArgumentParser(description='ProtoCSP')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('composition', help='Chemical composition')
    parser.add_argument('--output-dir', default='./generated_structures', help='Output Directory')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--max-bases', type=int, default=3, help='Maximum number of different parent structures to use')
    parser.add_argument('--base-cif', type=str, default=None, help='Path to a manual CIF file to use as the structural base.')

    parser.add_argument('--min-atoms', type=int, default=None, help='Minimum atoms in supercell (default: 20 for the doping paths; smallest exact supercell for host substitution of fractional formulas)')
    parser.add_argument('--max-atoms', type=int, default=1000, help='Maximum atoms in generated supercells, interstitials included (default: 1000). Compositions that need more are built at the closest composition within the limit and flagged')
    parser.add_argument('--max-composition-mismatch', type=float, default=None, help='Optional maximum allowed target/generated atomic-fraction L1 mismatch')
    parser.add_argument('--randomize-scaling', action='store_true', help='Slightly randomize supercell dimensions for more diversity')
    parser.add_argument('--symmetrize', action='store_true',
                        help='Use enumlib exhaustive enumeration (ordered, Ewald-ranked arrangements) instead of the default farthest-point sampling, in both doping and grouping paths. Costs seconds per structure even when trivial; intended for small careful batches, not high-throughput generation')

    parser.add_argument('--sqs', action='store_true', help='Use SQS generation for solid solutions')
    parser.add_argument('--sqs-mode', type=str, default='random', choices=['random', 'systematic', 'cluster'], help='SQS generation mode (default: random)')
    parser.add_argument('--sqs-iterations', type=int, default=100000, help='Iterations for SQS (default: 100000)')
    parser.add_argument('--sqs-seed', type=int, default=None, help='Optional RNG seed for deterministic SQS generation')
    parser.add_argument('--allow-disordered', action='store_true',
                        help='Allow fractional-occupancy disordered output from the doping path instead of ordering substitutions')
    parser.add_argument('--seed', type=int, default=0,
                        help='RNG seed for supercell sizing and dopant placement (default: 0, deterministic). '
                             'Use -1 to restore non-deterministic run-to-run diversity')
    parser.add_argument('--site-map', type=str, default=None,
                        help='JSON dopant-to-host assignment, e.g. \'{"Ni": "Fe"}\' or \'{"Te": {"Sb": 3, "I": 2}}\'')

    parser.add_argument('--save-cif', action='store_true')
    parser.add_argument('--lemat-curation', choices=['auto', 'on', 'off'], default='auto',
                        help='LeMat-specific candidate curation: drop volume outliers, compare energies only '
                             'within one source database, prefer higher symmetry among near-degenerate '
                             'entries. auto (default) = on when --index has the LeMat-Bulk schema.')
    parser.add_argument('--skip-symmetry-analysis', action='store_true', help='Skip spglib symmetry analysis for faster high-throughput generation')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--index', default='lemat_parquet_files/compatible_pbe/', help='Path to LeMat parquet folder, parquet file, or glob pattern (default: LeMat-Bulk compatible_pbe as written by protocsp-download)')
    parser.add_argument('--fast', action='store_true', help='Use fast tensor generation pipeline for fixed-topology scenarios (requires JSON config file instead of composition)')

    # --- MLIP ARGUMENTS ---
    parser.add_argument('--mlip', action='store_true', help='Activate MLIP energy evaluation for final candidates')
    parser.add_argument('--no-relax', action='store_true', help='Skip MLIP relaxation and only perform single-point energy evaluation')
    parser.add_argument('--fmax', type=float, default=0.01, help='Force tolerance for relaxation in eV/A (default: 0.01)')
    parser.add_argument('--engine', type=str, default='mace', choices=['mace', 'esen', 'uma', 'm3gnet', 'gpumd', 'nep', 'calorine'], help='MLIP engine to use (default: mace)')
    parser.add_argument('--model-name', type=str, default='medium-omat-0', help='Model name for MACE (default: medium-omat-0)')
    parser.add_argument('--checkpoint-model', type=str, default=None, help='Path to checkpoint file (Required for eSEN/UMA/NEP)')
    args = parser.parse_args()

    # --- FAST MODE ROUTING ---
    # If --fast flag is set, route to the tensor generation pipeline
    if args.fast:
        run_fast_mode(args)
        return
    # -------------------------

    print("=" * 80)
    print("PROTOCSP: Prototype-based Crystal Structure Prediction")
    print("=" * 80)
    print(f"Target Composition: {args.composition}")
    print(f"Index Path: {args.index}")

    start_time = time.time()
    library_source = None

    if os.path.isdir(args.index) or os.path.isfile(args.index) or '*' in args.index:
        library_source = args.index
    elif args.base_cif:
        print("[INFO] Index not found; proceeding with empty database (--base-cif manual parent mode).")
        library_source = {}
    else:
        print(f"Error: index '{args.index}' not found. Provide a parquet folder/file via --index, or --base-cif for manual-parent mode.")
        sys.exit(1)

    generator = ProtoCSP(
        library_source,
        verbose=args.verbose,
        check_symmetry=not args.skip_symmetry_analysis,
        max_composition_mismatch=args.max_composition_mismatch,
        lemat_curation={'auto': None, 'on': True, 'off': False}[args.lemat_curation],
    )
    args.lemat_curation_effective = bool(generator.lemat_curation)
    generator.MAX_ATOMS = args.max_atoms

    manual_base_struct = None
    manual_base_id = None
    if args.base_cif:
        if not os.path.exists(args.base_cif):
            print(f"[ERROR] Base CIF file not found at {args.base_cif}")
            sys.exit(1)
        manual_base_struct = Structure.from_file(args.base_cif)
        manual_base_struct.remove_oxidation_states() 
        manual_base_id = os.path.basename(args.base_cif).replace('.cif', '')
        print(f"[INFO] Loaded manual base structure from {args.base_cif}")

    site_map = None
    if args.site_map:
        try:
            site_map = json.loads(args.site_map)
            if not isinstance(site_map, dict):
                raise ValueError("site map must be a JSON object")
            args.site_map_parsed = site_map
        except (json.JSONDecodeError, ValueError) as e:
            print(f"[ERROR] Invalid --site-map JSON: {e}")
            sys.exit(1)

    candidates = generator.generate(
        args.composition, 
        max_bases=args.max_bases,
        top_k=args.top_k, 
        min_atoms=args.min_atoms, 
        randomize_scaling=args.randomize_scaling,
        manual_base_struct=manual_base_struct,
        manual_base_id=manual_base_id,
        symmetrize=args.symmetrize,
        sqs=args.sqs,
        sqs_mode=args.sqs_mode,
        sqs_iterations=args.sqs_iterations,
        sqs_seed=args.sqs_seed,
        output_disordered=args.allow_disordered,
        site_map=site_map,
        seed=None if args.seed is not None and args.seed < 0 else args.seed,
    )
    generation_time = time.time() - start_time
    for entry in candidates:
        entry['database_energy_per_atom'] = entry.get('energy_per_atom')

    print("\n" + "=" * 80)
    print(f"GENERATION COMPLETE ({len(candidates)} candidates in {generation_time:.2f}s)")
    print()

    # --- SAVE UNRELAXED CIFs BEFORE MLIP OVERWRITES THEM ---
    if args.save_cif and candidates:
        suffix = "_unrelaxed" if (args.mlip and not args.no_relax) else ""
        save_structures_as_cif(candidates, args.composition, args.output_dir, suffix)

    # --- RUN MLIP EVALUATION ---
    if args.mlip and candidates:
        mlip_start = time.time()
        
        try:
            initialize_calculator = _import_mlip_utils().initialize_calculator
        except ImportError as e:
            print(f"\n[ERROR] Could not import MLIP utilities: {e}")
            sys.exit(1)

        print(f"\n[INFO] Initializing {args.engine.upper()} MLIP calculator...")
        calc = initialize_calculator(
            engine=args.engine, 
            model_name=args.model_name, 
            checkpoint_model_path=args.checkpoint_model
        )
        
        if calc is not None:
            # 1. Calculate Reference Energies (mu)
            mu_dict = compute_reference_energies(
                comp_str=args.composition,
                generator=generator,
                calc=calc,
                engine=args.engine,
                fmax=args.fmax,
                output_dir=args.output_dir,
                do_relax=not args.no_relax
            )
            
            # 2. Evaluate and Relax Candidates
            candidates = evaluate_candidates_with_mlip(
                candidates=candidates, 
                calc=calc,
                engine=args.engine, 
                do_relax=not args.no_relax,
                fmax=args.fmax,
                output_dir=args.output_dir,
                mu_dict=mu_dict
            )
            
            # 3. Re-sort candidates by Formation Energy! (Lowest/most negative is best)
            # Handle None values gracefully
            candidates.sort(key=lambda x: x.get('formation_energy_per_atom') if x.get('formation_energy_per_atom') is not None else 999.0)

            # --- SAVE RELAXED CIFs ---
            if args.save_cif and not args.no_relax:
                save_structures_as_cif(candidates, args.composition, args.output_dir, suffix="_relaxed")

        print(f"[INFO] MLIP Evaluation finished in {time.time() - mlip_start:.2f}s")
    # --------------------------------

    try:
        metadata_path = write_generation_metadata(candidates, args, generation_time)
        print(f"[INFO] Generation metadata saved to {metadata_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write generation metadata: {e}")

    print()

    if candidates:
        print("Generated Structures (Ranked):")
        # --- OUTPUT LOOP ---
        for i, entry in enumerate(candidates):
            struct = entry['structure']
            e_tot = entry.get('energy_per_atom')
            e_form = entry.get('formation_energy_per_atom')
            
            e_str = f"{e_tot:.4f} eV/atom" if e_tot is not None else "N/A"
            form_str = f"{e_form:.4f} eV/atom" if e_form is not None else "N/A"
            
            src_id = entry.get('id') or entry.get('parent_id', 'Unknown')
            
            print(f"[{i+1}] Formula: {struct.composition.reduced_formula}")
            print(f"    Source ID: {src_id}")
            parent_sg = entry.get('parent_space_group', 'N/A')
            print(f"    Initial Space Group (Parent): {parent_sg}")
            
            if args.mlip:
                print(f"    Formation Energy: {form_str}")
                print(f"    Total Energy: {e_str}")
            
            sg = entry.get('space_group')
            if not sg:
                try:
                    # Store space group on the entry dict for JSON export later
                    sg = struct.get_space_group_info()[0]
                    entry['space_group'] = sg
                except:
                    sg = "Unknown"
                    entry['space_group'] = sg
            print(f"    Space Group: {sg}")
            fidelity = entry.get('fidelity', {})
            if fidelity:
                mismatch = fidelity.get('composition_l1_mismatch')
                mismatch_str = f"{mismatch:.4f}" if mismatch is not None else "N/A"
                print(f"    Composition fidelity: {fidelity.get('composition_fidelity', 'unknown')} (L1 mismatch: {mismatch_str})")
            warnings = entry.get('warnings', [])
            if warnings:
                print(f"    Warnings: {', '.join(warnings)}")
            print(f"    Volume: {struct.volume:.3f} Å³")
            print()

        print_advisories(candidates)

        # --- SAVE JSON FILE WITH ENERGIES ---
        if args.mlip:
            os.makedirs(args.output_dir, exist_ok=True)
            clean_comp = args.composition.replace(' ', '').replace('(', '').replace(')', '')
            json_path = os.path.join(args.output_dir, f"{clean_comp}_mlip_energies.json")
            
            json_data = []
            for i, entry in enumerate(candidates):
                json_data.append({
                    "rank": i + 1,
                    "formula": entry['structure'].composition.reduced_formula,
                    "source_id": entry.get('id') or entry.get('parent_id', 'Unknown'),
                    "parent_formula": entry.get('parent_formula', 'Unknown'),
                    "method": entry.get('method', 'Unknown'),
                    "space_group": entry.get('space_group', 'Unknown'),
                    "num_sites": entry['structure'].num_sites,
                    "volume_A3": round(entry['structure'].volume, 3),
                    "formation_energy_per_atom_eV": entry.get('formation_energy_per_atom'),
                    "total_energy_per_atom_eV": entry.get('energy_per_atom'),
                    "total_energy_eV": entry.get('total_energy'),
                    "fidelity": entry.get('fidelity', {}),
                    "structural_facts": entry.get('structural_facts', {}),
                    "warnings": entry.get('warnings', [])
                })
                
            with open(json_path, 'w') as f:
                json.dump(json_data, f, indent=4)
            print(f"[INFO] MLIP evaluation summary saved to {json_path}")
    else:
        print("No valid candidates generated.")
        if args.max_composition_mismatch is not None:
            print(f"[INFO] Composition filtering was active (max L1 mismatch: {args.max_composition_mismatch}).")

if __name__ == "__main__":
    main()
