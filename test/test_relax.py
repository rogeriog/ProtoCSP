"""Tests for relax_structure (FIRE + ExpCellFilter) and EnergyVolumeStopper with cell filters.

Uses ASE's EMT calculator, so no MLIP is needed. Run: python -m pytest test/test_relax.py
"""
import os
import sys

import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import FIRE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from protocsp import mlip_utils  # noqa: E402
from protocsp.mlip_utils import (ExpCellFilter, EnergyVolumeStopper, RelaxationStopped,  # noqa: E402
                                 relax_structure)


def rattled_cu():
    atoms = bulk("Cu", "fcc", a=3.8, cubic=True) * (2, 2, 2)
    atoms.rattle(0.05, seed=1)
    return atoms


def test_relax_structure_converges_and_relaxes_cell(tmp_path):
    out = relax_structure(rattled_cu(), EMT(), "emt", 0.02, str(tmp_path))
    assert out is not None
    out.calc = EMT()
    assert abs(out.get_forces()).max() < 0.05
    assert out.cell.lengths()[0] / 2 == pytest.approx(3.59, abs=0.02)  # EMT Cu lattice constant
    assert (tmp_path / "relax.log").exists()


def test_mace_prerelax_off_by_default(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(mlip_utils, "HAVE_MACE", True)
    monkeypatch.setattr(mlip_utils, "pre_relax_mace", lambda a, **k: calls.append(1) or a)
    relax_structure(rattled_cu(), EMT(), "uma", 0.05, str(tmp_path))
    assert calls == []


def test_energy_volume_stopper_unwraps_exp_cell_filter():
    atoms = rattled_cu()
    atoms.calc = EMT()
    opt = FIRE(ExpCellFilter(atoms), logfile=None)
    stopper = EnergyVolumeStopper(opt, max_steps=3, min_iterations=1)
    opt.attach(stopper)
    with pytest.raises(RelaxationStopped):
        opt.run(fmax=1e-6, steps=50)
    assert stopper.step_count >= 3


def test_relax_structure_keeps_structure_stopped_at_step_cap(tmp_path):
    """An unreachable fmax hits the 500-step cap; the structure must still be returned."""
    out = relax_structure(rattled_cu(), EMT(), "emt", 1e-12, str(tmp_path))
    assert out is not None
