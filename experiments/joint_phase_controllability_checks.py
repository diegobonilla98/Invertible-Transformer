import itertools
import json
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).parent / "results" / "joint_phase_controllability_checks.json"


def unit(size, axis):
    return tuple(int(i == axis) for i in range(size))


def product(value, vector):
    return tuple(value * member for member in vector)


def add(left, right):
    return tuple(a + b for a, b in zip(left, right))


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def bracket(left, right):
    omega, u = left
    eta, v = right
    return add(omega, eta), add(product(dot(u, eta), v), product(-dot(v, omega), u))


def make_edge_shear(size, src, dst):
    i, j = unit(size, src), unit(size, dst)
    a, b = Fraction(2, 7), Fraction(5, 7)
    edge = add(i, product(-1, j)), add(product(a, i), product(-b, j))
    frequency, direction = bracket(edge, (j, j))
    shear = product(-1 / (2 * b), add(direction, product(-a, i)))
    assert (frequency, shear) == (i, j)
    return frequency, shear


def path_between(graph, src, dst):
    queue = deque([(src,)])
    seen = {src}
    while queue:
        path = queue.popleft()
        if path[-1] == dst:
            return path
        for node in graph[path[-1]]:
            if node not in seen:
                seen.add(node)
                queue.append((*path, node))
    return ()


def graph_shears(size, edges):
    graph = [set() for _ in range(size)]
    for i, j in edges:
        graph[i].add(j)
        graph[j].add(i)
    shears = {}
    for i, k in itertools.permutations(range(size), 2):
        path = path_between(graph, i, k)
        if not path:
            continue
        shear = make_edge_shear(size, i, path[1])
        for j, following in zip(path[1:], path[2:]):
            local = (product(-1, unit(size, j)), unit(size, j))
            shear = bracket(local, bracket(shear, make_edge_shear(size, j, following)))
        assert shear == (unit(size, i), unit(size, k))
        shears[(i, k)] = shear
    return shears


def check_second_harmonic(size, i, j, shears):
    a, b = unit(size, i), unit(size, j)
    conjugate_local = (product(-1, b), b)
    carrier = bracket(shears[i, j], bracket(shears[i, j], (b, b)))
    omega, shear = bracket(conjugate_local, carrier)
    frequency, value = bracket((omega, product(Fraction(1, 2), shear)), shears[j, i])
    assert frequency == carrier[0]
    restored = add(value, product(2, carrier[1]))
    assert bracket(conjugate_local, (frequency, restored)) == (product(2, a), a)


def make_mode(frequency, axis, shears):
    size = len(frequency)
    direction = unit(size, axis)
    n = frequency[axis] or 1
    mode, value = product(n, direction), direction
    for i, component in enumerate(frequency):
        if i == axis or not component:
            continue
        omega, v = shears[i, axis]
        local_dir = unit(size, i)
        shear_mode, negated = bracket((omega, v), (product(component - 1, local_dir), local_dir))
        x, y = bracket((shear_mode, product(-1, negated)), (mode, value))
        mode, value = x, product(Fraction(1, n), y)
    if not frequency[axis]:
        mode, value = bracket((product(-n, direction), direction), (mode, value))
        value = product(Fraction(1, 2 * n), value)
    assert (mode, value) == (frequency, direction)


def audit_algebra():
    graphs = [(2, [(0, 1)]), (4, [(0, 2), (2, 1), (1, 3)]),
              (5, [(0, 4), (0, 2), (2, 1), (0, 3)])]
    rows = []
    for size, edges in graphs:
        shears = graph_shears(size, edges)
        for i, j in itertools.permutations(range(size), 2):
            check_second_harmonic(size, i, j, shears)
        count = 0
        for frequency in itertools.product(range(-2, 3), repeat=size):
            for axis in range(size):
                make_mode(frequency, axis, shears)
                count += 1
        rows.append({"planes": size, "edges": edges, "directed_shears": len(shears),
                     "second_harmonic_constructions": len(shears), "checked_fourier_fields": count})
    disconnected = graph_shears(5, [(0, 1), (2, 3), (3, 4)])
    assert len(disconnected) == 8 and (0, 2) not in disconnected
    return {"connected": rows, "disconnected_available_shears": len(disconnected)}


def relative_flow(angle, time):
    offset = np.angle(1 + np.tanh(time) * np.exp(-1j * (angle[0] - angle[1])))
    return angle + offset * np.array([1., -1.])


def local_flow(angle, time):
    offset = -2 * np.angle(1 + np.tanh(time) * np.exp(1j * angle[1]))
    return angle + offset * np.array([0., 1.])


def audit_commutator():
    angle = np.array([0.43, -0.78])
    v, e = np.array([1., -1.]), np.array([0., 1.])
    delta = angle[0] - angle[1]
    relative = -np.sin(delta) * v
    local = -2 * np.sin(angle[1]) * e
    da = -np.cos(delta) * np.outer(v, v)
    db = -2 * np.cos(angle[1]) * np.outer(e, e)
    expected = db @ relative - da @ local
    rows = []
    for h in (0.04, 0.02, 0.01, 0.005):
        mapped = local_flow(relative_flow(local_flow(relative_flow(angle, h), h), -h), -h)
        measured = (mapped - angle) / h**2
        rows.append({"step": h, "scaled_commutator": measured.tolist(),
                     "scaled_error": float(np.linalg.norm(expected - measured))})
    assert all(a["scaled_error"] > 1.8 * b["scaled_error"] for a, b in zip(rows, rows[1:]))
    return {"expected_bracket": expected.tolist(), "estimates": rows}


def main():
    result = {"algebra": audit_algebra(), "commutator": audit_commutator(), "numpy": np.__version__}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
