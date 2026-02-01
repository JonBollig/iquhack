## Goal
The goal of this project is to implement simulated annealing to compile arbitrary two-qubit circuits into the Cliiford+T gate set while minimizing the T count.

## Problem Encoding
The current structure of the circuit will be encoded by a torch.Tensor of variable length. Each entry corresponds to an operator on the two-qubit state according to the following correspondence between indices and gates:
{
    "+-1": {"operation": "CNOT", "parameter": "wire"},
    "+-2": {"operation": "H", "parameter": "wire"},
    "+-3": {"operation": "T", "parameter": "wire"},
    "+-4": {"operation": "T\dagger, "parameter": "wire"}"
}

"+" and "-" describe which wire the gate acts on (in the case of CNOT where it starts).

Gates that will be simplified to but are not allowed to be used directly:

{
    "+-5": {"operation": "S", "parameter": "wire"},
    "+-6": {"operation": "S\dagger", "parameter": "wire"},
    "+-7": {"operation": "Z", "parameter": "wire"},
}

## Allowed Operations
The allowed operations at each annealing step are:
{
    "1": {"operation": "+H", "parameter": "wire", "probability": ?}
    "2": {"operation": "-H", "parameter": "wire", "probability": ?}
    "3": {"operation": "+T", "parameter": "wire", "probability": ?}
    "4": {"operation": "-T", "parameter": "wire", "probability": ?}
    "5": {"operation": "+T\dagger", "parameter": "wire", "probability": ?}
    "6": {"operation": "-T\dagger", "parameter": "wire", "probability": ?}
    "7": {"operation": "+CNOT", "parameter": "wire", "probability": ?}
    "8": {"operation": "-CNOT", "parameter": "wire", "probability": ?}
}

## Loss Function
The loss function is given by

$L = operator_norm(target-current)+\lambda*#T$.

The parameter $\lambda$ governing the tradeoff between operator norm and T-count will be varied during annealing.

## Temperature

## Circuit Simplification

After each step of the simulated annealing, the circuit must be simplified. We use the following rules by sweeping the circuit tensor left-to-right and canceling adjacent operators according to the following rules: 

Rule #1: 2, 2 on the same wire -> identity
Rule #2: 3, 4 on the same wire -> identity
Rule #3: 4, 3 on the same wire -> identity
Rule #4: 1, 1 on the same wire -> identity
Rule #5: 3, 3 on the same wire -> 5 on that wire
Rule #6: 4, 4 on the same wire -> 6 on that wire
Rule #7: 5, 5 on the same wire -> 7 on that wire
Rule #8: 6, 6 on the same wire -> 7 on that wire
Rule #9: 7, 7 on the same wire -> identity
Rule #10: 5, 6 on the same wire -> identity
Rule #11: 6, 5 on the same wire -> identity

## Optimization Algorithm
1. Start from a good initial guess (using known approximations).
2. Sample an operation from a legal set with different probabilities for different operations.
3. Check change in loss function $\Delta E$ for performing this operation.
4. If loss is reduced, accept. Otherwise accept with probability $e^{-\Delta E/T}$ with temperature T.
5. Simplify circuit.
6. Repeat until termination condition is met.