"""
Circuit operators and legal annealing operations.
Circuit format: list of {"operation": str, "wire": int} for gates, or
{"operation": "gadget", "pauli": str, "k": "+1"|"-1"} for Pauli gadgets.
"""

from sa.utils.loss import classify_target

# Probabilities for legal operations. Probs are normalized so all entries sum to 1.
# T and T† are represented as gadgets (Z0/Z1 with k=+1/-1), so only H and CNOT are non-gadget gates.
PROB_H = 0.06
PROB_CNOT = 0.04
PROB_GADGET = 0.40  # total probability mass over all Pauli gadgets

# 15 one- or two-qubit Paulis: single-qubit X0,Y0,Z0,X1,Y1,Z1; two-qubit X0X1,...,Z0Z1.
# Z0 with k=+1 is T on wire 0; Z0 with k=-1 is T† on wire 0; similarly Z1.
PAULI_GADGET_PAULIS = (
    "X0",
    "Y0",
    "Z0",
    "X1",
    "Y1",
    "Z1",
    "X0X1",
    "X0Y1",
    "X0Z1",
    "Y0X1",
    "Y0Y1",
    "Y0Z1",
    "Z0X1",
    "Z0Y1",
    "Z0Z1",
)
PAULI_GADGET_K = ("+1", "-1")

# Build LEGAL_OPERATIONS: gates (H×2, CNOT×2) + gadgets (15×2=30). No separate T/T†.
_gate_entries = [
    {"operation": "H", "wire": 0, "probability": PROB_H},
    {"operation": "H", "wire": 1, "probability": PROB_H},
    {"operation": "CNOT", "wire": 0, "probability": PROB_CNOT},
    {"operation": "CNOT", "wire": 1, "probability": PROB_CNOT},
]
_gadget_prob_each = PROB_GADGET / (len(PAULI_GADGET_PAULIS) * len(PAULI_GADGET_K))
_gadget_entries = [
    {"operation": "gadget", "pauli": p, "k": k, "probability": _gadget_prob_each}
    for p in PAULI_GADGET_PAULIS
    for k in PAULI_GADGET_K
]
_raw_sum = sum(e["probability"] for e in _gate_entries) + sum(
    e["probability"] for e in _gadget_entries
)
# Normalize so total = 1
for e in _gate_entries:
    e["probability"] /= _raw_sum
for e in _gadget_entries:
    e["probability"] /= _raw_sum

LEGAL_OPERATIONS = _gate_entries + _gadget_entries

# Single-qubit vs two-qubit Pauli lists for profile weights
_SINGLE_Q = ("X0", "Y0", "Z0", "X1", "Y1", "Z1")
_TWO_Q = ("X0X1", "X0Y1", "X0Z1", "Y0X1", "Y0Y1", "Y0Z1", "Z0X1", "Z0Y1", "Z0Z1")


def _build_operations_with_weights(weights: list[float]):
    """Build list of operation dicts (with 'probability' key) from normalized weights. Same order as LEGAL_OPERATIONS."""
    entries = []
    for i, op in enumerate(LEGAL_OPERATIONS):
        ent = {k: v for k, v in op.items() if k != "probability"}
        ent["probability"] = weights[i]
        entries.append(ent)
    return entries


def get_legal_operations_for_target(target) -> list[dict]:
    """
    Return legal operations with probabilities tuned for the target type.
    single_qubit_w0/w1: favor Z0/Z1 and H on that qubit (for Rz approximation).
    two_qubit: favor CNOT and two-qubit gadgets (for entanglement).
    """
    profile = classify_target(target)
    # Base weights: same order as LEGAL_OPERATIONS (4 gates then 30 gadgets)
    # Gates: H wire 0, H wire 1, CNOT wire 0, CNOT wire 1
    # Gadgets: for each pauli in PAULI_GADGET_PAULIS, for each k in PAULI_GADGET_K
    n_gates = 4
    n_gadgets = len(PAULI_GADGET_PAULIS) * len(PAULI_GADGET_K)
    weights = [0.0] * (n_gates + n_gadgets)

    if profile == "single_qubit_w0":
        weights[0] = 0.12   # H wire 0
        weights[1] = 0.04   # H wire 1
        weights[2] = 0.02   # CNOT 0
        weights[3] = 0.02   # CNOT 1
        for i, p in enumerate(PAULI_GADGET_PAULIS):
            for j, k in enumerate(PAULI_GADGET_K):
                idx = n_gates + i * len(PAULI_GADGET_K) + j
                if p in ("Z0", "Z1"):
                    weights[idx] = 0.08   # Z rotations: T/T†
                elif p in ("X0", "Y0", "X1", "Y1"):
                    weights[idx] = 0.02
                else:
                    weights[idx] = 0.005  # two-qubit gadgets
    elif profile == "single_qubit_w1":
        weights[0] = 0.04   # H wire 0
        weights[1] = 0.12   # H wire 1
        weights[2] = 0.02   # CNOT 0
        weights[3] = 0.02   # CNOT 1
        for i, p in enumerate(PAULI_GADGET_PAULIS):
            for j, k in enumerate(PAULI_GADGET_K):
                idx = n_gates + i * len(PAULI_GADGET_K) + j
                if p in ("Z0", "Z1"):
                    weights[idx] = 0.08
                elif p in ("X0", "Y0", "X1", "Y1"):
                    weights[idx] = 0.02
                else:
                    weights[idx] = 0.005
    else:
        # two_qubit: favor CNOT and two-qubit gadgets
        weights[0] = 0.04   # H 0
        weights[1] = 0.04   # H 1
        weights[2] = 0.12   # CNOT 0
        weights[3] = 0.12   # CNOT 1
        for i, p in enumerate(PAULI_GADGET_PAULIS):
            for j, k in enumerate(PAULI_GADGET_K):
                idx = n_gates + i * len(PAULI_GADGET_K) + j
                if p in _TWO_Q:
                    weights[idx] = 0.04   # two-qubit gadgets
                else:
                    weights[idx] = 0.01   # single-qubit gadgets

    total = sum(weights)
    weights = [w / total for w in weights]
    return _build_operations_with_weights(weights)
