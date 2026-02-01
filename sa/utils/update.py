"""
Sample legal annealing operations and update state via insert/remove and Metropolis accept/reject.
Circuit format: list of {"operation": str, "wire": int}.
"""

import math
import random

from sa.utils.dicts import LEGAL_OPERATIONS
from sa.utils.loss import compute_loss


def sample_operation(
    *,
    rng: random.Random | None = None,
    operations_with_weights: list[dict] | None = None,
) -> dict:
    """Sample one legal operation. Returns gate {"operation", "wire"} or gadget {"operation": "gadget", "pauli", "k"}."""
    if rng is None:
        rng = random.Random()
    ops = operations_with_weights if operations_with_weights is not None else LEGAL_OPERATIONS
    probs = [entry["probability"] for entry in ops]
    chosen = rng.choices(ops, weights=probs, k=1)[0]
    return {k: v for k, v in chosen.items() if k != "probability"}


def update_state(
    current_state: list,
    target,
    lambda_: float,
    T: float,
    *,
    rng: random.Random | None = None,
    operations_with_weights: list[dict] | None = None,
    insert_probability: float | None = None,
) -> list:
    """
    Propose a new circuit by inserting or removing one legal operation, then accept
    or reject via Metropolis. current_state is a list of {"operation", "wire"}.
    Returns either the new state list or current_state (list of dicts).
    If operations_with_weights is provided, sampling uses that distribution (e.g. target-aware).
    insert_probability: P(insert); if None, use 0.5. Can be scheduled (e.g. 0.9 early, 0.5 late).
    """
    if rng is None:
        rng = random.Random()
    output_state = [dict(g) for g in current_state]
    insert_prob = 0.5 if insert_probability is None else insert_probability
    is_removal = rng.random() >= insert_prob

    if is_removal:
        if not output_state:
            pass
        else:
            gate = sample_operation(rng=rng, operations_with_weights=operations_with_weights)
            if gate["operation"] == "gadget":
                # Remove any one gadget (do not require pauli/k match; pop a gadget)
                gadget_indices = [
                    i for i, g in enumerate(output_state) if g.get("operation") == "gadget"
                ]
                if gadget_indices:
                    idx = rng.choice(gadget_indices)
                    output_state.pop(idx)
            else:
                # Non-gadget: remove an exact match (same operation and wire)
                matches = [
                    i
                    for i, g in enumerate(output_state)
                    if g.get("operation") == gate["operation"]
                    and g.get("wire") == gate["wire"]
                ]
                if matches:
                    idx = rng.choice(matches)
                    output_state.pop(idx)
    else:
        gate = sample_operation(rng=rng, operations_with_weights=operations_with_weights)
        n = len(output_state)
        pos = rng.randint(0, n) if n > 0 else 0
        output_state.insert(pos, dict(gate))

    loss_current, _, _ = compute_loss(current_state, target, lambda_)
    loss_output, _, _ = compute_loss(output_state, target, lambda_)
    delta_E = loss_output - loss_current

    if delta_E <= 0:
        return output_state
    if rng.random() < math.exp(-delta_E / T):
        return output_state
    return current_state
