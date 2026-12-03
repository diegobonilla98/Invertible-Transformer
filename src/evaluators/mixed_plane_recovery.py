import itertools
import math

import numpy as np


DIMENSION = 4
QUARTIC = tuple(index for index in itertools.product(range(5), repeat=DIMENSION) if sum(index) == 4)
QUADRATIC = tuple(index for index in itertools.product(range(3), repeat=DIMENSION) if sum(index) == 2)
RADIUS_SQUARED = {tuple(2 * int(i == j) for i in range(DIMENSION)): 1 for j in range(DIMENSION)}
RADIUS_FOURTH = {index: 1 if max(index) == 4 else 2 for index in QUARTIC if all(e % 2 == 0 for e in index)}
SYMMETRIC_MATRICES = np.stack([
    (np.outer(a, b) + np.outer(b, a)) / (2 if i == j else math.sqrt(2))
    for i, a in enumerate(np.eye(DIMENSION)) for j, b in enumerate(np.eye(DIMENSION)) if j >= i
])


def multiplicities(indices):
    return np.array([math.factorial(sum(index)) / math.prod(math.factorial(k) for k in index) for index in indices])


QUARTIC_MULTIPLICITY = multiplicities(QUARTIC)
QUADRATIC_MULTIPLICITY = multiplicities(QUADRATIC)
TENSOR_INDEX = np.array([QUARTIC.index(tuple(axis.count(i) for i in range(DIMENSION)))
                         for axis in itertools.product(range(DIMENSION), repeat=4)]).reshape((DIMENSION,) * 4)
LOWER_EMBEDDING = np.array([[sum(tuple(i + j for i, j in zip(idx, term)) == exponent
                                for term in RADIUS_SQUARED) for exponent in QUARTIC] for idx in QUADRATIC])
CONSTANT_EMBEDDING = np.array([RADIUS_FOURTH.get(exponent, 0) for exponent in QUARTIC])


def poly_product(first, second):
    result = {}
    for first_index, first_coefficient in first.items():
        for second_index, second_coefficient in second.items():
            index = tuple(i + j for i, j in zip(first_index, second_index))
            result[index] = result.get(index, 0) + first_coefficient * second_coefficient
    return result


def poly_derivative(poly, axis):
    result = {}
    for index, coefficient in poly.items():
        if index[axis]:
            shifted = index[:axis] + (index[axis] - 1,) + index[axis + 1:]
            result[shifted] = index[axis] * coefficient
    return result


def laplacian(poly):
    result = {}
    for axis in range(DIMENSION):
        for index, coefficient in poly_derivative(poly_derivative(poly, axis), axis).items():
            result[index] = result.get(index, 0) + coefficient
    return result


def quartic_tensor(coefficients):
    return (coefficients / QUARTIC_MULTIPLICITY)[TENSOR_INDEX]


def tensor_norm(coefficients):
    return np.linalg.norm(coefficients / np.sqrt(QUARTIC_MULTIPLICITY))


def exact_quartic(frame, gamma):
    axes = tuple(tuple(int(i == j) for i in range(DIMENSION)) for j in range(DIMENSION))
    first = dict(zip(axes, frame[:, 0] + 1j * frame[:, 1]))
    second = dict(zip(axes, frame[:, 2] + 1j * frame[:, 3]))
    cross = poly_product(first, second)
    square = poly_product(cross, cross)
    return np.array([(gamma * square[index]).real for index in QUARTIC])


def quartic_flattener(coefficients):
    poly = dict(zip(QUARTIC, coefficients))
    squared_gradient = {}
    for axis in range(DIMENSION):
        derivative = poly_derivative(poly, axis)
        for index, value in poly_product(derivative, derivative).items():
            squared_gradient[index] = squared_gradient.get(index, 0) + value
    first = laplacian(squared_gradient)
    second = laplacian(first)
    third = laplacian(second)
    trace2 = poly_product(RADIUS_SQUARED, second)
    trace3 = poly_product(RADIUS_FOURTH, third)
    quotient = np.array([first.get(index, 0) / 24 - trace2.get(index, 0) / 960 + trace3.get(index, 0) / 46080
                         for index in QUARTIC])
    tensor = quartic_tensor(quotient)
    return np.einsum("aij,ijkl,bkl->ab", SYMMETRIC_MATRICES, tensor, SYMMETRIC_MATRICES)


def recover_planes(coefficients):
    eigenvalues, eigenvectors = np.linalg.eigh(quartic_flattener(coefficients))
    contrast = 2 * np.einsum("a,aij->ij", eigenvectors[:, 0], SYMMETRIC_MATRICES)
    _, basis = np.linalg.eigh(contrast)
    return basis, eigenvalues, contrast


def monomial_features(values, indices, multiplicity):
    powers = [np.column_stack([values[:, i]**power for power in range(5)]) for i in range(DIMENSION)]
    indices = np.asarray(indices)
    return (powers[0][:, indices[:, 0]] * powers[1][:, indices[:, 1]]
            * powers[2][:, indices[:, 2]] * powers[3][:, indices[:, 3]]) * multiplicity


def moment_features(values, kind):
    if kind == "spherical":
        norm = np.linalg.norm(values, axis=-1, keepdims=True)
        values = np.divide(values, norm, out=np.zeros_like(values), where=norm != 0)
    quartic = monomial_features(values, QUARTIC, QUARTIC_MULTIPLICITY)
    if kind == "raw":
        return quartic
    lower = monomial_features(values, QUADRATIC, QUADRATIC_MULTIPLICITY) @ LOWER_EMBEDDING
    if kind == "hermite":
        return quartic - 6 * lower + 3 * CONSTANT_EMBEDDING
    if kind == "spherical":
        return quartic - 0.75 * lower + (norm != 0) * CONSTANT_EMBEDDING / 16
    raise ValueError(f"unknown moment estimator {kind}")


def align_parity(frame, donor, observed):
    selected = frame.copy()
    coordinates = (observed @ selected).reshape(-1, 2, 2)
    unit = coordinates[..., 0] + 1j * coordinates[..., 1]
    radius = np.abs(unit)
    unit = np.divide(unit, radius, out=np.zeros_like(unit), where=radius != 0)
    squares = unit**2
    weight = np.tanh(donor)
    plus = abs(np.mean(weight * squares[:, 0] * squares[:, 1]))
    minus = abs(np.mean(weight * squares[:, 0] * squares[:, 1].conj()))
    if minus > plus:
        selected[:, 3] *= -1
    return selected, plus, minus


def plane_error(candidate, reference):
    ref = reference[:, :2] @ reference[:, :2].T
    projector = candidate[:, :2] @ candidate[:, :2].T
    error = min(np.linalg.norm(projector - ref, ord=2), np.linalg.norm(projector + ref - np.eye(DIMENSION), ord=2))
    return math.degrees(math.asin(min(float(error), 1.0)))
