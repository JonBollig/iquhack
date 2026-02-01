import os

import numpy as np
from collections import deque

# Cache file: same directory as this module. Load from here at import; compute_cliffords.py writes it.
_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cliffords_cache.npy")


def kron(a, b):
    return np.kron(a, b)


I2 = np.eye(2, dtype=complex)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)

# 4x4 generators
H0 = kron(H, I2)
S0 = kron(S, I2)
H1 = kron(I2, H)
S1 = kron(I2, S)

CNOT_01 = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
)

generators = [H0, S0, H1, S1, CNOT_01]


def canonicalize_global_phase(U, tol=1e-12):
    # Find first entry with magnitude > tol
    flat = U.flatten()
    for z in flat:
        if abs(z) > tol:
            phase = z / abs(z)  # e^{i theta}
            return U / phase  # make that entry real+positive
    return U


def matrix_key(U, decimals=12):
    # Round for stable hashing; works here because entries are in {0, ±1, ±i, (±1±i)/2, ...}
    Ur = np.round(U.real, decimals)
    Ui = np.round(U.imag, decimals)
    return (Ur.tobytes(), Ui.tobytes())


def enumerate_clifford_2q():
    Id4 = np.eye(4, dtype=complex)
    Id4 = canonicalize_global_phase(Id4)

    seen = {}
    q = deque([Id4])
    seen[matrix_key(Id4)] = Id4

    while q:
        U = q.popleft()
        for G in generators:
            V = canonicalize_global_phase(G @ U)
            k = matrix_key(V)
            if k not in seen:
                seen[k] = V
                q.append(V)

    return list(seen.values())


def _load_cliffords_from_cache():
    """Load the Clifford list from cache file if it exists; otherwise return None."""
    if not os.path.isfile(_CACHE_PATH):
        return None
    arr = np.load(_CACHE_PATH)
    return [arr[i].copy() for i in range(len(arr))]


def save_cliffords_to_cache(clifford_list):
    """Save the Clifford list to the cache file (used by compute_cliffords.py)."""
    arr = np.array(clifford_list, dtype=np.complex128)
    np.save(_CACHE_PATH, arr)


# Load from cache at import so SA doesn't recompute every time; fall back to computing if no cache
cliffords = _load_cliffords_from_cache()
if cliffords is None:
    cliffords = enumerate_clifford_2q()
# Map canonical matrix key -> index for matrix_to_clifford_index
_clifford_index = {matrix_key(C): i for i, C in enumerate(cliffords)}


def matrix_to_clifford_index(U, tol=1e-12, decimals=12):
    """
    Return the index of the 2-qubit Clifford gate corresponding to the given matrix.

    U is normalized by global phase (canonicalize_global_phase) and compared to
    the enumerated Cliffords via matrix_key. If U is not a 2-qubit Clifford (up to
    global phase and numerical tolerance), ValueError is raised.

    Args:
        U: 4x4 unitary matrix (array-like, complex).
        tol: Tolerance for canonicalize_global_phase.
        decimals: Rounding decimals for matrix_key.

    Returns:
        Integer index in 0..len(cliffords)-1 such that cliffords[index] matches U.
    """
    U = np.asarray(U, dtype=complex)
    if U.shape != (4, 4):
        raise ValueError("Matrix must be 4x4")
    U_can = canonicalize_global_phase(U, tol=tol)
    k = matrix_key(U_can, decimals=decimals)
    if k not in _clifford_index:
        raise ValueError("Matrix is not a 2-qubit Clifford (up to global phase)")
    return _clifford_index[k]


