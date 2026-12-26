"""Verify the sharp disc-entry examples in Supplement S2 using stationary word flows."""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack


def pair_flow_constraints(bins, lag):
    """Return word coordinates, overlap balance and the initial-pair projection."""
    words = np.array(list(product(range(bins), repeat=lag + 1))).T
    shape = (bins,) * lag
    prefix = np.ravel_multi_index(words[:-1], shape)
    suffix = np.ravel_multi_index(words[1:], shape)
    pair = np.ravel_multi_index(words[:2], (bins, bins))
    num_states = bins**lag
    columns = np.arange(words.shape[1])
    ones = np.ones_like(columns)
    constraints = coo_matrix(
        (np.concatenate((ones, -ones, ones)),
         (np.concatenate((prefix, suffix, num_states + pair)), np.tile(columns, 3))),
        shape=(num_states + bins**2, len(columns)),
    ).tocsr()
    return words, constraints[:num_states], constraints[num_states:]


def maximum_entry(pair_law, lag, endpoint_flags):
    """Maximise over all words with the given short pair law and overlap balance."""
    words, balance, marginal = pair_flow_constraints(len(pair_law), lag)
    # Stationarity gives every adjacent pair the prescribed marginal. Any word
    # containing a zero-mass pair therefore has zero flow in every feasible law.
    possible = np.all(pair_law[words[:-1], words[1:]] != 0, axis=0)
    if not possible.any():
        raise ValueError("The pair marginal assigns no mass to any admissible word")
    objective = endpoint_flags[words[-1, possible], words[0, possible]].astype(float)
    constraints = vstack((balance[:, possible], marginal[:, possible]), format="csr")
    rhs = np.r_[np.zeros(balance.shape[0]), pair_law.ravel()]
    # Retain inconsistent empty rows so the solver still reports infeasibility.
    keep = (constraints.getnnz(axis=1) > 0) | (rhs != 0)
    fit = linprog(-objective, A_eq=constraints[keep], b_eq=rhs[keep], method="highs")
    if not fit.success:
        raise RuntimeError(fit.message)
    return -fit.fun


def check_binary_examples():
    upward = np.array([[0, 0], [1, 0]])
    for switch in (0, 0.02, 0.3, 1 / 3, 0.5, 0.8, 1):
        pairs = np.array([[1 - switch, switch], [switch, 1 - switch]]) / 2
        endpoint = maximum_entry(pairs, 3, upward)
        np.testing.assert_allclose(endpoint, min(3 * switch / 2, 0.5), atol=1e-12)
        print(f"switch={switch:.6f}  sharp={endpoint:.6f}")
    all_but_upper_corner = np.array([[1, 1], [1, 0]])
    pairs = np.full((2, 2), 0.25)
    maximum = maximum_entry(pairs, 3, all_but_upper_corner)
    minimum = 1 - maximum_entry(pairs, 3, 1 - all_but_upper_corner)
    np.testing.assert_allclose([minimum, maximum], [0.5, 1])
    print(f"second disc: compatible range [{minimum:.2f}, {maximum:.2f}]")


def check_boundary_atom():
    radius = 0.5
    atom = radius / np.sqrt(2)
    target = (1 + atom) / 2
    previous = 1.0
    for bins in (2, 4, 8, 16, 32):
        left = np.arange(bins) / bins
        probabilities = np.full(bins, 0.5 / bins)
        probabilities[int(bins * atom)] += 0.5
        # On the nonnegative quadrant the closest corner is the lower left.
        outer_flags = np.hypot(left[:, None], left[None, :]) <= radius
        endpoint = maximum_entry(np.diag(probabilities), 2, outer_flags)
        np.testing.assert_allclose(endpoint, (1 + np.ceil(bins * atom) / bins) / 2)
        assert target <= endpoint + 1e-12 and endpoint <= previous + 1e-12
        previous = endpoint
        print(f"bins={bins:2d}  outer={endpoint:.6f}  population={target:.6f}")
        boundary_cell = int(bins * atom)
        outside = (atom + (boundary_cell + 1) / bins) / 2
        assert int(bins * outside) == boundary_cell and np.hypot(outside, outside) > radius
        constant_pairs = np.zeros((bins, bins))
        constant_pairs[boundary_cell, boundary_cell] = 1
        np.testing.assert_allclose(maximum_entry(constant_pairs, 2, outer_flags), 1.)


if __name__ == "__main__":
    check_binary_examples()
    check_boundary_atom()
