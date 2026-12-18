import ctypes
import os
import sys

# The extracted conda-forge sqsgenerator build in the test environment needs a
# newer libstdc++ than the one pulled in through the pymatgen dependency chain.
# Preloading it here is test-only and must happen before protocsp/pymatgen imports.
_libstdcxx = os.path.join(os.path.dirname(sys.executable), '..', 'lib', 'libstdc++.so.6')
if os.path.exists(_libstdcxx):
    ctypes.CDLL(_libstdcxx, mode=ctypes.RTLD_GLOBAL)

# pymatgen locates the enumlib binaries (enum.x/makestr.x) through PATH. When the
# test interpreter is a venv invoked by absolute path rather than activated, its
# bin directory is not on PATH and enumlib silently appears missing, so prepend it.
_bin = os.path.dirname(os.path.abspath(sys.executable))
if _bin not in os.environ.get('PATH', '').split(os.pathsep):
    os.environ['PATH'] = _bin + os.pathsep + os.environ.get('PATH', '')

# pytest collects test*.txt files as doctests by default; the legacy diagnostic
# output logs in this directory are not tests.
collect_ignore_glob = ["*.txt"]
