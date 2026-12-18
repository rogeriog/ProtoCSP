import ctypes
import os
import sys

# The extracted conda-forge sqsgenerator build in the test environment needs a
# newer libstdc++ than the one pulled in through the pymatgen dependency chain.
# Preloading it here is test-only and must happen before protocsp/pymatgen imports.
_libstdcxx = os.path.join(os.path.dirname(sys.executable), '..', 'lib', 'libstdc++.so.6')
if os.path.exists(_libstdcxx):
    ctypes.CDLL(_libstdcxx, mode=ctypes.RTLD_GLOBAL)
