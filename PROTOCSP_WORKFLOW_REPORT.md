# ProtoCSP Workflow & SQS Optimization Report

Summary of compatibility fixes and performance optimizations made in `ProtoCSP` for
solid-solution SQS generation, manual-base (`--base-cif`) workflows, and MACE
relaxation.

## Issues Found & Fixed

1. **`sqsgenerator >= 0.5` schema incompatibility (`protocsp/core.py`)**
   - Previous config keys (`'mode'`, `'max_output_configurations'`, and `'which'` on a
     pure single-species parent) are rejected by `sqsgenerator 0.5.x`'s C++ parser
     with a `ParseError`, causing `ProtoCSP` to catch the exception and silently fall
     back to Farthest-Point Sampling (`_fps_`) even when `--sqs` was requested.
   - **Fix**: Emit `sqsgenerator >= 0.5` keys (`'iteration_mode'`, `'max_results_per_objective'`,
     flat `composition` for pure single-species supercells, nested sublattice dicts for
     multi-species parents), honour the `sqs_mode` argument instead of hardcoding `'random'`,
     and retain an automatic fallback to `0.4.x` parameter names if an older `sqsgenerator`
     is installed.
   - Added `--sqs-seed` (`main.py` / `generate()`) which sets `'seed'` and `'thread_config': [1]`
     (required by `sqsgenerator` when seeded; unseeded runs continue to use OpenMP threads).

2. **Redundant repeated SQS searches on identical supercells (`protocsp/core.py`)**
   - In `generate()`, both the manual-base doping loop (`attempts = max(2, top_k * 3)`)
     and Strategy 3 (`attempts_per_base`) invoked `_generate_doped_structure` up to 15
     times even when `sqs=True` and `randomize_scaling=False`, despite a single SQS call
     already returning `top_k` ranked configurations. When `manual_base_struct` was
     already pre-sized (`num_sites >= current_min_atoms`), all 15 iterations ran on the
     exact same `[1, 1, 1]` supercell (`63.5 s` → `~5 s` for 5M iterations on 108 atoms,
     a **~12–15× speedup**).
   - **Fix**: Track distinct effective supercell target sizes in manual-base SQS mode so
     each distinct supercell size is optimized once, and set `attempts_per_base = 1` in
     Strategy 3 when `(symmetrize or sqs) and not randomize_scaling`.

3. **Manual-base doping provenance (`protocsp/core.py`)**
   - `generate()` previously overwrote `cand['method']` to `'Manual Base Doping (Target Size: ~N)'`,
     erasing whether SQS, enumeration, or FPS produced the candidate.
   - **Fix**: Record `cand['doping_method']` and format
     `cand['method'] = f"Manual Base Doping ({orig_method}; Target Size: ~{current_min_atoms})"`,
     preserving full provenance while keeping `method.split('(')[0]` unchanged for
     downstream CIF filename compatibility.

4. **Vectorized Farthest-Point Sampling (`protocsp/core.py`)**
   - Replaced the $O(N_{\text{cand}} \cdot K^2)$ nested Python distance loop in FPS with
     an incremental NumPy `np.minimum` distance vector ($O(N_{\text{cand}} \cdot K)$ in C),
     giving identical site selection at a fraction of the CPU cost on large supercells.

5. **ASE ≥ 3.26 compatibility & CuEquivariance MACE acceleration (`protocsp/mlip_utils.py`)**
   - Imported `UnitCellFilter` from `ase.filters` with fallback to `ase.constraints`
     (fixing `ImportError` on ASE ≥ 3.26) and replaced deprecated `atoms.set_calculator(...)`
     with `atoms.calc = ...`.
   - Automatically enables `enable_cueq=True` in `mace_mp(...)` when `cuequivariance` +
     `cuequivariance_torch` are installed on CUDA (~2.5× faster bulk MACE float64
     relaxations with `|ΔE| ~ 3e-13 eV` parity on OMAT-0).

6. **Database-free `--base-cif` execution (`protocsp/main.py`)**
   - When `--base-cif` is passed and neither `--index` nor `--csv-dir` exists locally,
     `main.py` now initializes `ProtoCSP({})` instead of exiting inside `build_library_index`.
