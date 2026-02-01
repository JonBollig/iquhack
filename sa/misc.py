from sa.utils.loss import circuit_to_matrix

# Circuit as list of {"operation": str, "wire": int}
t = [
    {"operation": "Z", "wire": 0},
    {"operation": "Z", "wire": 1},
    {"operation": "Z", "wire": 0},
    {"operation": "S", "wire": 0},
    {"operation": "S\\dagger", "wire": 1},
    {"operation": "Z", "wire": 1},
    {"operation": "S", "wire": 0},
    {"operation": "Z", "wire": 0},
    {"operation": "Z", "wire": 1},
    {"operation": "Z", "wire": 0},
    {"operation": "S\\dagger", "wire": 0},
    {"operation": "S\\dagger", "wire": 1},
    {"operation": "S\\dagger", "wire": 0},
]
print(circuit_to_matrix(t))
