"""
Simplify a circuit by conjugating T/gadgets through Cliffords.
Algorithm: sweep left to right; accumulate Cliffords into C_current; when we hit
a T or gadget, replace with new_gadget = C_current (T/gadget) C_current† and emit
new_gadget, then continue with C_current; at the end append the remaining C_current.
After that, merge adjacent same-Pauli gadgets by adding exponents modulo 8.
Then replace gadgets with even exponents (k=2,4,6) with Clifford gate sequences,
and repeat the whole process until no more simplifications can be made.
Circuit format: list of {"operation": str, "wire": int} or {"operation": "gadget", "pauli", "k"}.
k is "+1"/"-1" (str) or int 0..7; after merge, k is int 1..7 (k≡0 is identity, dropped).
"""

import torch

from sa.utils.loss import is_clifford_gate, matrix_to_gadget, _single_gate_to_matrix

# Single-qubit Paulis for Clifford replacement
_SINGLE_Q_PAULIS = ("X0", "Y0", "Z0", "X1", "Y1", "Z1")
# Two-qubit Paulis (P0 on qubit 0, P1 on qubit 1): "X0X1", "X0Y1", ..., "Z0Z1"
_TWO_Q_PAULIS = (
    "X0X1", "X0Y1", "X0Z1", "Y0X1", "Y0Y1", "Y0Z1", "Z0X1", "Z0Y1", "Z0Z1",
)


def _wire_from_pauli(pauli: str) -> int:
    """Wire index 0 or 1 from single-qubit pauli label (e.g. 'X0' -> 0, 'Z1' -> 1)."""
    return 0 if pauli.endswith("0") else 1


def _gate(w: int, op: str) -> dict:
    """Clifford gate on wire w (0 or 1)."""
    return {"operation": op, "wire": w}


def _conjugate_pauli_to_z_after(pauli_char: str, w: int) -> list[dict]:
    """Gates U such that U† P U = Z on wire w (P = X,Y,Z). Circuit order: apply these after CZ."""
    if pauli_char == "Z":
        return []
    if pauli_char == "X":
        return [_gate(w, "H")]
    if pauli_char == "Y":
        return [_gate(w, "S"), _gate(w, "H")]
    return []


def _conjugate_pauli_to_z_before(pauli_char: str, w: int) -> list[dict]:
    """Gates U† such that U† P U = Z on wire w. Circuit order: apply these before CZ."""
    if pauli_char == "Z":
        return []
    if pauli_char == "X":
        return [_gate(w, "H")]
    if pauli_char == "Y":
        return [_gate(w, "H"), _gate(w, "S\\dagger")]
    return []


def _two_qubit_even_gadget_to_cliffords(pauli: str, k: int) -> list[dict] | None:
    """
    exp(i π k/4 P) for two-qubit P and even k (2, 4, 6).
    k=2,6: exp(i π/2 P) or exp(i 3π/2 P) = Clifford; conjugate from CZ = exp(i π/2 Z0 Z1).
    k=4: exp(i π P) = -I (global phase), return [].
    """
    k = int(k) % 8
    if k not in (2, 4, 6) or pauli not in _TWO_Q_PAULIS:
        return None
    if k == 4:
        return []  # exp(i π P) = -I for any Pauli P
    # Parse "Q0 0 Q1 1" -> Q0, Q1 in {X,Y,Z}
    if len(pauli) != 4 or pauli[1] != "0" or pauli[3] != "1":
        return None
    q0, q1 = pauli[0], pauli[2]
    # CZ = exp(i π/2 Z0 Z1) = (I⊗H) CNOT_01 (I⊗H). Sequence: H1, CNOT_01, H1
    cz_seq = [_gate(1, "H"), _gate(0, "CNOT"), _gate(1, "H")]
    before_0 = _conjugate_pauli_to_z_before(q0, 0)
    before_1 = _conjugate_pauli_to_z_before(q1, 1)
    after_0 = _conjugate_pauli_to_z_after(q0, 0)
    after_1 = _conjugate_pauli_to_z_after(q1, 1)
    return before_0 + before_1 + cz_seq + after_0 + after_1


def _even_gadget_to_clifford_gates(pauli: str, k: int) -> list[dict] | None:
    """
    Return a list of Clifford gate dicts that equal the gadget(pauli, k) for even k (2, 4, 6).
    Supports single-qubit (X0,Y0,Z0,X1,Y1,Z1) and two-qubit (X0X1,...,Z0Z1) Paulis.
    """
    k = int(k) % 8
    if k not in (2, 4, 6):
        return None
    if pauli in _TWO_Q_PAULIS:
        return _two_qubit_even_gadget_to_cliffords(pauli, k)
    if pauli not in _SINGLE_Q_PAULIS:
        return None
    w = _wire_from_pauli(pauli)
    if pauli.startswith("Z"):
        # exp(i πk/4 Z): k=2 → iZ, k=4 → -I, k=6 → -iZ (all Clifford = Z or identity)
        if k == 2:
            return [_gate(w, "Z")]  # exp(i π/2 Z) = i Z
        if k == 4:
            return []  # exp(i π Z) = -I
        if k == 6:
            return [_gate(w, "Z")]  # exp(i 3π/2 Z) = -i Z
    if pauli.startswith("X"):
        if k == 2:
            return [_gate(w, "H"), _gate(w, "S"), _gate(w, "S"), _gate(w, "H")]
        if k == 4:
            return []
        if k == 6:
            return [_gate(w, "H"), _gate(w, "S\\dagger"), _gate(w, "S\\dagger"), _gate(w, "H")]
    if pauli.startswith("Y"):
        if k == 2:
            return [_gate(w, "S\\dagger"), _gate(w, "H"), _gate(w, "S"), _gate(w, "S"), _gate(w, "H"), _gate(w, "S")]
        if k == 4:
            return []
        if k == 6:
            return [_gate(w, "S\\dagger"), _gate(w, "H"), _gate(w, "S\\dagger"), _gate(w, "S\\dagger"), _gate(w, "H"), _gate(w, "S")]
    return None


def replace_even_gadgets_with_cliffords(circuit: list) -> list:
    """
    Replace every gadget with even exponent (k=2,4,6) by the corresponding Clifford gate sequence.
    Single-qubit and two-qubit even gadgets are replaced; k=4 yields identity (dropped).
    """
    out: list = []
    for gate in circuit:
        if gate.get("operation") != "gadget":
            out.append(dict(gate))
            continue
        k_int = _gadget_k_to_int(gate["k"])
        if k_int % 2 != 0:
            out.append(dict(gate))
            continue
        cliffords = _even_gadget_to_clifford_gates(gate["pauli"], k_int)
        if cliffords is not None:
            out.extend(cliffords)
        else:
            out.append(dict(gate))
    return out


def _gadget_k_to_int(k: str | int) -> int:
    """Convert gadget k to integer mod 8. '+1' -> 1, '-1' -> 7, int -> int % 8."""
    if k == "+1" or k == 1:
        return 1
    if k == "-1":
        return 7  # -1 mod 8
    return int(k) % 8


def merge_adjacent_gadgets(circuit: list) -> list:
    """
    Merge adjacent gadgets with the same Pauli by adding exponents modulo 8.
    gadget(P, k1) gadget(P, k2) -> gadget(P, (k1+k2) mod 8); if result is 0, remove (identity).
    """
    out: list = []
    for gate in circuit:
        if gate.get("operation") != "gadget":
            out.append(dict(gate))
            continue
        pauli = gate["pauli"]
        k_new = _gadget_k_to_int(gate["k"])
        while out and out[-1].get("operation") == "gadget" and out[-1]["pauli"] == pauli:
            k_prev = _gadget_k_to_int(out[-1]["k"])
            k_new = (k_prev + k_new) % 8
            out.pop()
        if k_new != 0:
            out.append({"operation": "gadget", "pauli": pauli, "k": k_new})
    return out


def _simplify_one_pass(circuit: list) -> list:
    """
    One pass: conjugate each T/gadget through the Clifford block to its left, then merge adjacent gadgets.
    Result: (gadget_1)(gadget_2)...(gadget_k)(C_remaining), then merged same-Pauli gadgets.
    """
    if not circuit:
        return []

    out: list = []
    C_matrix = torch.eye(4, dtype=torch.complex64)
    C_gates: list = []

    for gate in circuit:
        if is_clifford_gate(gate):
            G = _single_gate_to_matrix(gate)
            C_matrix = C_matrix @ G
            C_gates.append(dict(gate))
        else:
            G = _single_gate_to_matrix(gate)
            conjugated = C_matrix @ G @ C_matrix.conj().T
            result = matrix_to_gadget(conjugated)
            if result is not None:
                pauli, k = result
                out.append({"operation": "gadget", "pauli": pauli, "k": k})
            else:
                out.append(dict(gate))
            # Emit the Cliffords we pushed through so circuit stays equivalent: U = (C G C†) C
            out.extend(C_gates)
            C_matrix = torch.eye(4, dtype=torch.complex64)
            C_gates = []

    out.extend(C_gates)
    out = merge_adjacent_gadgets(out)
    return out


def simplify(circuit: list) -> list:
    """
    Simplify until fixpoint: each iteration does (1) left-to-right Clifford conjugation + merge,
    then (2) replace gadgets with even exponents by Clifford gate sequences; repeat until no change.
    """
    if not circuit:
        return []
    prev: list | None = None
    current = circuit
    max_iter = 1000
    for _ in range(max_iter):
        current = _simplify_one_pass(current)
        current = replace_even_gadgets_with_cliffords(current)
        if prev is not None and _circuit_equal(prev, current):
            return current
        prev = current
    return current


def _circuit_equal(a: list, b: list) -> bool:
    """True if two circuits (lists of gate dicts) are equal."""
    if len(a) != len(b):
        return False
    return all(dict(g) == dict(h) for g, h in zip(a, b))
