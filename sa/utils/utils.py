"""
Utility functions for simulated annealing.
"""


def temperature(T: float, step: int, steps: int, *, T_final_frac: float = 0.01) -> float:
    """
    Return the current temperature for the given step on a geometric cooling schedule.

    Uses geometric decay: T(step) = T * alpha^step, with alpha chosen so that
    T(steps-1) = T * T_final_frac. So alpha = T_final_frac^(1/(steps-1)).
    Step is 0-indexed (0 .. steps-1).

    Args:
        T: Initial (maximum) temperature.
        step: Current step index (0-indexed).
        steps: Total number of steps.
        T_final_frac: Fraction of T to reach at the last step (default 0.01).

    Returns:
        Current temperature to use for Metropolis acceptance.
    """
    if steps <= 0:
        return T
    if steps == 1:
        return T * T_final_frac
    alpha = T_final_frac ** (1.0 / (steps - 1))
    return T * (alpha**step)


def lambda_schedule(step: int, steps: int, lambda_final: float) -> float:
    """
    Return the current λ for the given step so we first match the unitary, then penalize T count.

    Uses a linear ramp from 0.1 * lambda_final (early) to lambda_final (late). Step is 0-indexed.

    Args:
        step: Current step index (0-indexed).
        steps: Total number of steps.
        lambda_final: Final λ (T-count penalty) at end of run.

    Returns:
        Current λ to use in the loss.
    """
    if steps <= 0:
        return lambda_final
    frac = step / (steps - 1) if steps > 1 else 1.0
    return 0.1 * lambda_final + (lambda_final - 0.1 * lambda_final) * frac


def insert_probability_schedule(step: int, steps: int) -> float:
    """
    Return insert probability for the given step: linear from 0.9 (early) down to 0.5 (late).
    Step is 0-indexed (0 .. steps-1).
    """
    if steps <= 1:
        return 0.5
    frac = step / (steps - 1)
    return 0.9 - (0.9 - 0.5) * frac
