"""
ProtoCSP - Prototype-based Crystal Structure Prediction

Fast tensor pipeline and combinatorial structure generation.
"""

__version__ = "1.2.0"

from .core import ProtoCSP, build_library_index
from .tensor_generator import TensorGenerator, run_fast_pipeline

# Polyatomic ion utilities
from .polyatomic_utils import (
    expand_polyatomics_in_structure,
    process_npz_with_polyatomics,
    list_available_molecules,
    get_molecule_xyz,
    BUILTIN_MOLECULES
)

__all__ = [
    '__version__',
    'ProtoCSP',
    'build_library_index',
    'TensorGenerator',
    'run_fast_pipeline',
    'expand_polyatomics_in_structure',
    'process_npz_with_polyatomics',
    'list_available_molecules',
    'get_molecule_xyz',
    'BUILTIN_MOLECULES'
]
