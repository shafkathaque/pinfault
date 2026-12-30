"""Simulated faults as the PMUs see them."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Readings:
    """One row per fault, one column per PMU."""

    dv: np.ndarray  # measured voltage change
    var: np.ndarray  # noise variance of each voltage change
    v_pre: np.ndarray  # measured voltage before the fault


def simulate(grid, buses, zf, pmus, sigma, rng):
    """Balanced three-phase faults at `buses` through impedance `zf` (pu).

    Each phasor carries a random relative error with RMS size `sigma`.
    """
    buses = np.atleast_1d(buses)
    zf = np.broadcast_to(zf, buses.shape)
    sigma = np.broadcast_to(sigma, buses.shape)[:, None]
    current = grid.v[buses] / (grid.zbus[buses, buses] + zf)
    before = np.broadcast_to(grid.v[pmus], (len(buses), len(pmus)))
    during = before - grid.zbus[np.ix_(pmus, buses)].T * current[:, None]

    def noisy(x):
        e = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
        return x * (1 + sigma * e / np.sqrt(2))

    before, during = noisy(before), noisy(during)
    var = sigma**2 * (abs(before) ** 2 + abs(during) ** 2)
    return Readings(during - before, var, before)
