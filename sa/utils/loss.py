import math

import torch


def classify_target(target: torch.Tensor, atol: float = 1e-5) -> str:
    """
    Classify a 4x4 target as single-qubit diagonal (w0 or w1) or two-qubit.
    single_qubit_w0: Rz(θ) on qubit 0, pattern diag(a,a,b,b).
    single_qubit_w1: Rz(θ) on qubit 1, pattern diag(a,b,a,b).
    two_qubit: else (general or entangled).
    """
    U = target.to(_dtype)
    if U.shape != (4, 4):
        return "two_qubit"
    # Normalize global phase
    flat = U.flatten()
    for z in flat:
        if abs(z.item()) > atol:
            U = U / (z / abs(z))
            break
    # Check if diagonal
    off = U - torch.diag(torch.diag(U))
    if torch.linalg.norm(off).real.item() > atol:
        return "two_qubit"
    d = torch.diag(U)
    # single_qubit_w0: d[0]==d[1], d[2]==d[3]
    if (abs(d[0] - d[1]).item() < atol and abs(d[2] - d[3]).item() < atol):
        return "single_qubit_w0"
    # single_qubit_w1: d[0]==d[2], d[1]==d[3]
    if (abs(d[0] - d[2]).item() < atol and abs(d[1] - d[3]).item() < atol):
        return "single_qubit_w1"
    return "two_qubit"


# -----------------------------------------------------------------------------
# Single-qubit 2x2 matrices (complex). Wire 0 = first qubit, wire 1 = second.
# -----------------------------------------------------------------------------
_dtype = torch.complex64
_sqrt2 = math.sqrt(2)

_I2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=_dtype)
_X = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=_dtype)
_Y = torch.tensor([[0.0, -1j], [1j, 0.0]], dtype=_dtype)
_Z = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=_dtype)
_H = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=_dtype) / _sqrt2
_S = torch.tensor([[1.0, 0.0], [0.0, 1j]], dtype=_dtype)
_Sd = torch.tensor([[1.0, 0.0], [0.0, -1j]], dtype=_dtype)


def _kron(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return torch.kron(A, B)


def _gate_on_wire_0(G: torch.Tensor) -> torch.Tensor:
    return _kron(G, _I2)


def _gate_on_wire_1(G: torch.Tensor) -> torch.Tensor:
    return _kron(_I2, G)


_CNOT_01 = torch.tensor(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=_dtype
)
_CNOT_10 = torch.tensor(
    [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=_dtype
)

# Operation name -> (wire0 4x4, wire1 4x4). T and T† are handled as Z-gadgets in _single_gate_to_matrix.
_GATE_4X4 = {
    "CNOT": (_CNOT_01, _CNOT_10),
    "H": (_gate_on_wire_0(_H), _gate_on_wire_1(_H)),
    "S": (_gate_on_wire_0(_S), _gate_on_wire_1(_S)),
    "S\\dagger": (_gate_on_wire_0(_Sd), _gate_on_wire_1(_Sd)),
    "Z": (_gate_on_wire_0(_Z), _gate_on_wire_1(_Z)),
}

# 15 one- or two-qubit Paulis: 4x4 matrix. Single-qubit: X0,Y0,Z0, X1,Y1,Z1. Two-qubit: X0X1,...,Z0Z1.
_ONE_Q = {"X": _X, "Y": _Y, "Z": _Z}
_PAULI_4X4 = {
    "X0": _gate_on_wire_0(_X),
    "Y0": _gate_on_wire_0(_Y),
    "Z0": _gate_on_wire_0(_Z),
    "X1": _gate_on_wire_1(_X),
    "Y1": _gate_on_wire_1(_Y),
    "Z1": _gate_on_wire_1(_Z),
}
for q0 in "XYZ":
    for q1 in "XYZ":
        _PAULI_4X4[f"{q0}0{q1}1"] = _kron(_ONE_Q[q0], _ONE_Q[q1])  # e.g. "X0X1", "X0Y1"


def _gate_to_matrix(operation: str, wire: int) -> torch.Tensor:
    """Return the 4x4 unitary for one gate. operation is name, wire is 0 or 1."""
    wire0, wire1 = _GATE_4X4[operation]
    return wire0 if wire == 0 else wire1


def _gadget_to_matrix(pauli: str, k: str | int) -> torch.Tensor:
    """Pauli gadget exp(i (π/4) k P). pauli is e.g. 'X0' or 'X0Z1', k is +1/-1 (str) or int 0..7."""
    P = _PAULI_4X4[pauli]
    phi = (int(k) % 8) * math.pi / 4
    # exp(i φ P) = cos(φ) I + i sin(φ) P
    I4 = torch.eye(4, dtype=_dtype)
    return math.cos(phi) * I4 + 1j * math.sin(phi) * P


def _single_gate_to_matrix(gate: dict) -> torch.Tensor:
    """Return 4x4 unitary for one circuit element (gate or gadget)."""
    op = gate["operation"]
    if op == "gadget":
        return _gadget_to_matrix(gate["pauli"], gate["k"])
    return _gate_to_matrix(op, gate["wire"])


def is_clifford_gate(gate: dict) -> bool:
    """True if the gate is Clifford (H, CNOT, S, S†, Z). Gadgets are not Clifford."""
    op = gate.get("operation")
    return op in ("H", "CNOT", "S", "S\\dagger", "Z")


def matrix_to_gadget(U: torch.Tensor, atol: float = 1e-5) -> tuple[str, str] | None:
    """
    If U equals (up to global phase) a Pauli gadget exp(i (π/4) k P), return (pauli, k) with k '+1' or '-1'.
    Otherwise return None. Uses _PAULI_4X4 and compares U @ U_gadget† to a phase times identity.
    """
    U = U.to(_dtype)
    I4 = torch.eye(4, dtype=_dtype, device=U.device)
    for pauli in _PAULI_4X4:
        for k in ("+1", "-1"):
            U_gadget = _gadget_to_matrix(pauli, k).to(U.device)
            # U = e^(iφ) U_gadget  <=>  U @ U_gadget† = e^(iφ) I
            M = U @ U_gadget.conj().T
            c = M[0, 0]
            if torch.allclose(M, c * I4, atol=atol) and abs(abs(c.item()) - 1.0) < atol:
                return (pauli, k)
    return None


def circuit_to_matrix(circuit: list) -> torch.Tensor:
    """
    Multiply circuit gates in order into a single 4x4 unitary (first gate applied first).
    circuit is a list of {"operation", "wire"} for gates or {"operation": "gadget", "pauli", "k"} for gadgets.
    """
    out = torch.eye(4, dtype=_dtype)
    for gate in circuit:
        G = _single_gate_to_matrix(gate)
        out = out @ G
    return out


def get_operator_distance(current: list, target: torch.Tensor) -> float:
    """
    Operator distance between the circuit unitary and the target, ignoring global phase.
    current is a list of {"operation", "wire"}.
    """
    current_4x4 = circuit_to_matrix(current)
    target = target.to(_dtype).to(current_4x4.device)
    tr_inner = torch.trace(target.conj().T @ current_4x4)
    tr_abs = torch.abs(tr_inner)
    if tr_abs > 1e-10:
        phase = (tr_inner.conj() / tr_abs).item()
        current_4x4 = current_4x4 * phase
    diff = target - current_4x4
    return float(torch.linalg.norm(diff, ord=2).real.item())


def get_T_count(circuit: list) -> int:
    """Return the number of gadgets in the circuit (T count = gadget count)."""
    return sum(1 for g in circuit if g.get("operation") == "gadget")


def compute_loss(
    current: list, target: torch.Tensor, lambda_: float
) -> tuple[float, float, int]:
    """Returns (total_loss, operator_distance, T_count)."""
    op_dist = get_operator_distance(current, target)
    t_count = get_T_count(current)
    total = op_dist + lambda_ * t_count
    return (total, op_dist, t_count)
