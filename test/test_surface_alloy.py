"""High-entropy alloy surface generation tests (SQS on vacuum slabs).

Converted from the original manual end-to-end script. The fast test covers
slab generation + SQS alloying without MLIP; the slow test is the original
full pipeline (SQS + MLIP relaxation through the CLI) and only runs when
explicitly requested with the right models/data present.
"""
import os
import shutil
import subprocess
import sys

import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.core.surface import SlabGenerator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from protocsp.core import ProtoCSP  # noqa: E402

try:
    import sqsgenerator  # noqa: F401
    HAVE_SQS = True
except Exception:
    HAVE_SQS = False

requires_sqs = pytest.mark.skipif(not HAVE_SQS, reason="sqsgenerator unavailable")

HEA_COMPOSITION = "Fe0.6Ni0.15Co0.15Mo0.05Pt0.05"


def fe_bcc_001_slab():
    fe_bcc = Structure(Lattice.cubic(2.866), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    slabgen = SlabGenerator(fe_bcc, (0, 0, 1), min_slab_size=10, min_vacuum_size=15)
    slab = slabgen.get_slab()
    slab.make_supercell([2, 2, 1])
    return slab


@requires_sqs
def test_sqs_alloying_on_vacuum_slab():
    """SQS alloying of a surface slab: exact composition, ordered, no vacuum intrusion."""
    slab = fe_bcc_001_slab()
    z = [s.frac_coords[2] * slab.lattice.c for s in slab]
    slab_thickness = max(z) - min(z)

    candidates = ProtoCSP({}, check_symmetry=False).generate(
        HEA_COMPOSITION,
        manual_base_struct=slab,
        manual_base_id="fe_bcc_001_surface",
        top_k=1,
        min_atoms=10,
        sqs=True,
        sqs_iterations=3000,
        sqs_seed=7,
    )
    assert candidates
    candidate = candidates[0]
    assert "SQS Generation" in candidate["method"]
    assert candidate["fidelity"]["composition_exact"] is True

    struct = candidate["structure"]
    assert struct.is_ordered
    # No atoms may appear in the vacuum region: the slab thickness along c must
    # not grow beyond what the supercell scaling explains.
    zs = [s.frac_coords[2] * struct.lattice.c for s in struct]
    generated_thickness = max(zs) - min(zs)
    c_scaling = round(struct.lattice.c / slab.lattice.c)
    assert generated_thickness <= slab_thickness * c_scaling + 1.0
    # the vacuum gap itself must survive (slab does not span the c axis)
    assert struct.lattice.c - generated_thickness > 5.0


@pytest.mark.skipif(
    os.environ.get("PROTOCSP_RUN_SLOW_INTEGRATION") != "1",
    reason="slow end-to-end MLIP integration test; set PROTOCSP_RUN_SLOW_INTEGRATION=1 to run",
)
def test_surface_alloy_cli_with_mlip(tmp_path):
    """Original end-to-end pipeline: SQS + MLIP relaxation through the CLI.

    Requires MACE models and substantially more time; intentionally opt-in.
    """
    slab = fe_bcc_001_slab()
    base_cif = tmp_path / "fe_bcc_001_surface.cif"
    slab.to(filename=str(base_cif), fmt="cif")

    main_script = os.path.join(ROOT, "protocsp", "main.py")
    cmd = [
        sys.executable, main_script, HEA_COMPOSITION,
        "--base-cif", str(base_cif),
        "--output-dir", str(tmp_path / "outputs"),
        "--top-k", "3",
        "--save-cif",
        "--sqs",
        "--sqs-iterations", "5000000",
        "--mlip",
        "--engine", "mace",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=3600)
    assert result.returncode == 0, f"CLI failed:\n{result.stderr[-2000:]}"
    cifs = list((tmp_path / "outputs").rglob("*.cif"))
    assert cifs, "expected generated CIF output"
