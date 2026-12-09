"""Problem definition for the Travelling Salesman Problem (TSP).

A candidate solution (a *tour*) is a permutation of the city indices
``0 .. n-1``.  A permutation visits every city exactly once by
construction.  The tour is closed: the salesman returns from the last city
to the first.  The objective is the total Euclidean length of the closed
tour, which we want to *minimise*.
"""

import numpy as np
import pandas as pd


def load_cities(csv_path):
    """Read the cities file.

    Args:
        csv_path: Path to a CSV file with the columns ``City, X, Y``.

    Returns:
        A tuple ``(names, coords)``: the list of city names and an array of
        shape ``(n, 2)`` with the X and Y coordinates.

    Raises:
        ValueError: If a column is missing or a value is missing.
    """
    data = pd.read_csv(csv_path)
    required = ["City", "X", "Y"]
    if not set(required).issubset(data.columns):
        raise ValueError(f"The CSV file must contain the columns {required}")
    if data[required].isnull().any().any():
        raise ValueError("The cities file contains missing values.")
    return data["City"].tolist(), data[["X", "Y"]].to_numpy(dtype=float)


def build_distance_matrix(coords):
    """Return the matrix of pairwise Euclidean distances.

    Args:
        coords: Array of shape ``(n, 2)``.

    Returns:
        An ``(n, n)`` array where entry ``[i, j]`` is the distance between
        city ``i`` and city ``j``.
    """
    differences = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(differences ** 2, axis=2))


def route_distance(route, matrix):
    """Total length of the closed tour, including the return leg."""
    total = 0.0
    for position in range(len(route)):
        total += matrix[route[position], route[(position + 1) % len(route)]]
    return float(total)


def is_valid_route(route, n_cities):
    """True if ``route`` contains every city ``0 .. n_cities-1`` once."""
    return sorted(route) == list(range(n_cities))


def random_route(n_cities, rng):
    """Return a random permutation of the cities."""
    route = list(range(n_cities))
    rng.shuffle(route)
    return route


def reverse_segment(route, rng):
    """Neighbour of ``route``: reverse a random segment (a 2-opt move).

    The input list is not modified; a new list is returned.
    """
    left, right = sorted(rng.sample(range(len(route)), 2))
    neighbour = route[:]
    neighbour[left:right + 1] = reversed(neighbour[left:right + 1])
    return neighbour
