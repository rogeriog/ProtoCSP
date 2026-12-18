"""Regression tests for deterministic generation seeding."""
import random

import numpy as np
import pytest
from pymatgen.core import Structure, Lattice

import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from protocsp.core import ProtoCSP  # noqa: E402


def fe_bcc():
    return Structure.from_spacegroup("Im-3m", Lattice.cubic(2.866), ["Fe"], [[0, 0, 0]])


def fingerprint(candidates):
    out = []
    for c in candidates:
        s = c["structure"]
        out.append((
            tuple(site.specie.symbol for site in s),
            tuple(round(x, 6) for x in s.lattice.abc),
            s.num_sites,
        ))
    return out


def test_default_generation_is_deterministic_across_runs():
    """Same input twice must give identical cells and orderings (default seed=0)."""
    kwargs = dict(manual_base_struct=fe_bcc(), manual_base_id="fe", top_k=3, min_atoms=10)
    first = ProtoCSP({}, check_symmetry=False).generate("Fe0.8Ni0.2", **kwargs)
    second = ProtoCSP({}, check_symmetry=False).generate("Fe0.8Ni0.2", **kwargs)
    assert first and second
    assert fingerprint(first) == fingerprint(second)


def test_candidates_within_one_run_still_differ():
    """Seeding must not collapse the intentional diversity across top_k candidates."""
    kwargs = dict(manual_base_struct=fe_bcc(), manual_base_id="fe", top_k=3, min_atoms=10)
    candidates = ProtoCSP({}, check_symmetry=False).generate("Fe0.8Ni0.2", **kwargs)
    sequences = {fp[0] for fp in fingerprint(candidates)}
    assert len(sequences) > 1 or len(candidates) == 1  # diverse arrangements when several candidates exist


def test_different_seeds_differ():
    kwargs = dict(manual_base_struct=fe_bcc(), manual_base_id="fe", top_k=3, min_atoms=10)
    a = ProtoCSP({}, check_symmetry=False).generate("Fe0.8Ni0.2", seed=1, **kwargs)
    b = ProtoCSP({}, check_symmetry=False).generate("Fe0.8Ni0.2", seed=2, **kwargs)
    assert fingerprint(a) != fingerprint(b)


def test_seed_none_restores_randomness_path():
    """seed=None must not crash and must still produce correct compositions."""
    kwargs = dict(manual_base_struct=fe_bcc(), manual_base_id="fe", top_k=1, min_atoms=10)
    candidates = ProtoCSP({}, check_symmetry=False).generate("Fe0.8Ni0.2", seed=None, **kwargs)
    assert candidates
    assert candidates[0]["fidelity"]["composition_exact"] is True
