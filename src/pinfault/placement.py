"""Where to put PMUs, and which faults a placement cannot tell apart."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from . import locate
from .measure import Readings, simulate


def cover(grid):
    """Fewest PMUs that leave every bus with a PMU on it or next to it."""
    ones = np.ones(grid.n)
    rule = LinearConstraint(grid.adjacency.astype(float), lb=1)
    found = milp(ones, constraints=rule, integrality=ones, bounds=Bounds(0, 1))
    return np.flatnonzero(found.x > 0.5)


def subset(pmus, count, seed=1):
    """Random part of a placement, for tests with fewer PMUs."""
    if count >= len(pmus):
        return pmus
    return np.sort(np.random.default_rng(seed).choice(pmus, count, replace=False))


def ties(grid, pmus, tol=1e-9):
    """Groups of buses whose faults look identical when the fault current can be anything.

    Their columns of the impedance matrix are parallel at the PMUs, so a different current
    at one bus reproduces the readings of a fault at the other exactly.
    """
    a = grid.zbus[pmus]
    a = a / np.linalg.norm(a, axis=0)
    parallel = 1 - abs(a.conj().T @ a) ** 2 < tol
    groups = {tuple(int(b) for b in np.flatnonzero(row)) for row in parallel}
    return sorted(g for g in groups if len(g) > 1)


def greedy(grid, count, sigma=0.01, resistances=(0.0, 0.05, 0.2), repeats=4, seed=11):
    """Add PMUs one at a time, each time the one that locates the most simulated faults."""
    rng = np.random.default_rng(seed)
    buses = np.tile(np.arange(grid.n), len(resistances) * repeats)
    zf = np.repeat(resistances, grid.n * repeats)
    everywhere = simulate(grid, buses, zf, np.arange(grid.n), sigma, rng)
    chosen = []
    for _ in range(count):
        best = (-1.0, -1.0, -1)
        for bus in set(range(grid.n)) - set(chosen):
            pick = [*chosen, bus]
            part = Readings(*(x[:, pick] for x in vars(everywhere).values()))
            misfit = locate.resistive(grid, pick, part)
            right = misfit[np.arange(len(buses)), buses]
            hit = (misfit.argmin(axis=1) == buses).mean()
            best = max(best, (float(hit), -float(right.mean()), bus))
        chosen.append(best[2])
    return np.array(chosen)
