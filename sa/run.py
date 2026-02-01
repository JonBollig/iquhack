"""
Simulated annealing for Clifford+T circuit compilation.
Circuit format: list of {"operation": str, "wire": int}.
"""

import random

import torch

from sa.utils.dicts import get_legal_operations_for_target
from sa.utils.loss import compute_loss
from sa.utils.simplify import simplify
from sa.utils.update import update_state
from sa.utils.utils import insert_probability_schedule, lambda_schedule, temperature

# Display names for printing (operation name -> short label)
_OP_DISPLAY = {"T\\dagger": "T†", "S\\dagger": "S†"}


def _format_circuit(state: list) -> str:
    """Format circuit as gate names like ['+H', '-T', ...] or ['gadget(X0,+1)', ...]."""
    if not state:
        return "[]"
    names = []
    for g in state:
        op = g["operation"]
        if op == "gadget":
            names.append(f"gadget({g['pauli']},{g['k']})")
        else:
            name = _OP_DISPLAY.get(op, op)
            prefix = "+" if g["wire"] == 0 else "-"
            names.append(f"{prefix}{name}")
    return str(names)


class SimulatedAnnealing:
    """
    Simulated annealing run: start from an initial circuit and perform a fixed
    number of steps, each consisting of update_state (insert/remove + Metropolis)
    followed by circuit simplification.
    """

    def __init__(
        self,
        input_state: list,
        target: torch.Tensor,
        lambda_: float,
        T: float,
        steps: int,
        *,
        rng: random.Random | None = None,
    ):
        self.input_state = input_state
        self.target = target
        self.lambda_ = lambda_
        self.T = T
        self.steps = steps
        self.rng = rng if rng is not None else random.Random()
        self.state = [dict(g) for g in input_state]

    def run(self) -> list:
        """
        Perform `steps` SA steps: update_state then simplify each time.
        Prints loss components and circuit after each step.
        Returns the final circuit (list of {"operation", "wire"}).
        """
        lambda_0 = lambda_schedule(0, self.steps, self.lambda_)
        total, op_dist, t_count = compute_loss(self.state, self.target, lambda_0)
        best_total = total
        best_step = 0
        best_state = [dict(g) for g in self.state]
        print(
            f"step {0}: operator_distance={op_dist:.6g}, "
            f"T_count={t_count}, total_loss={total:.6g}"
        )
        operations_with_weights = get_legal_operations_for_target(self.target)
        for step in range(self.steps):
            T_current = temperature(self.T, step, self.steps)
            lambda_current = lambda_schedule(step, self.steps, self.lambda_)
            insert_prob = insert_probability_schedule(step, self.steps)
            self.state = update_state(
                self.state,
                self.target,
                lambda_current,
                T_current,
                rng=self.rng,
                operations_with_weights=operations_with_weights,
                insert_probability=insert_prob,
            )
            self.state = simplify(self.state)
            total, op_dist, t_count = compute_loss(
                self.state, self.target, lambda_current
            )
            if total < best_total:
                best_total = total
                best_step = step + 1
                best_state = [dict(g) for g in self.state]
            print(
                f"step {step + 1}: operator_distance={op_dist:.6g}, "
                f"T_count={t_count}, total_loss={total:.6g}"
            )
        print(f"Best loss over run: {best_total:.6g} (at step {best_step})")
        print(f"Best circuit: {_format_circuit(best_state)}")
        print(f"Best circuit (dict form): {best_state}")
        return self.state
