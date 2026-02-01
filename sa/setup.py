"""
Setup for simulated annealing: default parameters and entry point.
"""

import random

import torch

from sa.run import SimulatedAnnealing

# Default initial guess: THTTHTTH on the first qubit (wire 0). T = gadget(Z0, +1), H = H on wire 0.
DEFAULT_INITIAL_CIRCUIT = [
    {"operation": "gadget", "pauli": "Z0", "k": "+1"},  # T
    {"operation": "H", "wire": 0},  # H
    {"operation": "gadget", "pauli": "Z0", "k": "+1"},  # T
    {"operation": "gadget", "pauli": "Z0", "k": "+1"},  # T
    {"operation": "H", "wire": 0},  # H
    {"operation": "gadget", "pauli": "Z0", "k": "+1"},  # T
    {"operation": "gadget", "pauli": "Z0", "k": "+1"},  # T
    {"operation": "H", "wire": 0},  # H
]


class SimulatedAnnealingSetup:
    """
    Holds all parameters for a simulated annealing run with reasonable defaults.
    Only target is required; initial circuit defaults to THTTHTTH on the first qubit.
    """

    def __init__(
        self,
        target: torch.Tensor,
        *,
        input_state: list | None = None,
        lambda_: float = 0.0,
        T: float = 1.2,
        steps: int = 50000,
        rng: random.Random | None = None,
    ):
        self.target = target
        if input_state is None:
            input_state = [dict(g) for g in DEFAULT_INITIAL_CIRCUIT]
        self.input_state = input_state
        self.lambda_ = lambda_
        self.T = T
        self.steps = steps
        self.rng = rng

    def start_annealing(self) -> list:
        """Create SimulatedAnnealing with this setup and run it. Returns final circuit (list of dicts)."""
        sa = SimulatedAnnealing(
            self.input_state,
            self.target,
            self.lambda_,
            self.T,
            self.steps,
            rng=self.rng,
        )
        return sa.run()


if __name__ == "__main__":
    # Target: Pauli X on first qubit (X ⊗ I), 4x4
    # Rz(θ) on qubit 0: diag(e^{-iθ/2}, e^{iθ/2}) on wire 0 → 4x4 diag(a, a, b, b)
    theta = torch.pi / 14
    a = torch.exp(torch.tensor(-1j) * theta / 2)  # |0⟩ diagonal
    b = torch.exp(torch.tensor(1j) * theta / 2)  # |1⟩ diagonal

    target = torch.tensor(
        [
            [a, 0, 0, 0],
            [0, b, 0, 0],
            [0, 0, a, 0],
            [0, 0, 0, b],
        ],
        dtype=torch.complex64,
    )
    setup = SimulatedAnnealingSetup(target=target)
    setup.start_annealing()
