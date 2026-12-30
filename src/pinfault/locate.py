"""Three ways to find the faulted bus.

`l1`        sparse recovery: the smallest set of bus currents that explains the readings.
`one_bus`   try every bus in turn, with any fault current.
`resistive` try every bus in turn, but only with currents that a resistive fault at that
            bus could draw.

The two scans return a misfit for every bus: the weighted sum of squared errors, which is
close to the number of PMUs when a bus explains the readings and the grid model is right.
"""

import clarabel
import numpy as np
from scipy import sparse


def _free_fit(grid, pmus, r):
    a = -grid.zbus[pmus]
    w = 1 / r.var
    power = w @ abs(a) ** 2
    current = (w * r.dv) @ a.conj() / power
    misfit = (w * abs(r.dv) ** 2).sum(axis=1)[:, None] - power * abs(current) ** 2
    return np.maximum(misfit, 0), current, power


def one_bus(grid, pmus, r):
    return _free_fit(grid, pmus, r)[0]


def nearest_resistive_current(current, v, z):
    """Closest value to `current` of the form v / (z + R) with R >= 0.

    As R grows from zero, that current moves along a circular arc from v / z to 0.
    """
    centre = v / (2j * z.imag)
    offset = current - centre
    size = np.maximum(abs(offset), 1e-300)
    on_circle = centre + abs(centre) * offset / size
    safe = np.where(abs(on_circle) < 1e-12, 1e-12, on_circle)
    on_arc = (v / safe - z).real >= 0
    bolted = np.broadcast_to(v / z, current.shape)
    end = np.where(abs(current - bolted) < abs(current), bolted, 0)
    return np.where(on_arc, on_circle, end)


def resistive(grid, pmus, r):
    misfit, current, power = _free_fit(grid, pmus, r)
    allowed = nearest_resistive_current(current, grid.v, np.diag(grid.zbus))
    return misfit + power * abs(current - allowed) ** 2


def l1(grid, pmus, dv, eps):
    """Fault currents x with the smallest scaled |x| sum and ||dv - A x|| <= eps."""
    a = -grid.zbus[pmus]
    scale = np.linalg.norm(a, axis=0)
    a = a / scale
    m, n = a.shape
    cost = np.r_[np.zeros(2 * n), np.ones(n)]
    fit = np.block([[a.real, -a.imag], [a.imag, a.real]])
    top = np.zeros((1 + 2 * m, 3 * n))
    top[1:, : 2 * n] = fit
    # one cone (t, Re x, Im x) per bus
    k = np.arange(n)
    rows = np.r_[3 * k, 3 * k + 1, 3 * k + 2]
    cols = np.r_[2 * n + k, k, n + k]
    cones = sparse.csc_matrix((-np.ones(3 * n), (rows, cols)), shape=(3 * n, 3 * n))
    lhs = sparse.vstack([sparse.csc_matrix(top), cones]).tocsc()
    rhs = np.r_[eps, dv.real, dv.imag, np.zeros(3 * n)]
    kinds = [clarabel.SecondOrderConeT(1 + 2 * m)] + [clarabel.SecondOrderConeT(3)] * n
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(
        sparse.csc_matrix((3 * n, 3 * n)), cost, lhs, rhs, kinds, settings
    )
    solution = solver.solve()
    if "Solved" not in str(solution.status):
        raise RuntimeError(f"L1 solver stopped: {solution.status}")
    x = np.asarray(solution.x)
    return (x[:n] + 1j * x[n : 2 * n]) / scale


def l1_pick(grid, pmus, r, sigma, slack=1.5):
    """Bus with the largest L1 current, for each fault."""
    sigma = np.broadcast_to(sigma, len(r.dv))
    eps = slack * sigma * np.linalg.norm(r.v_pre, axis=1)
    return np.array(
        [
            abs(l1(grid, pmus, dv, e)).argmax()
            for dv, e in zip(r.dv, eps, strict=True)
        ]
    )


def noise_scale(misfit, n_pmus):
    """How much larger the best misfit is than measurement noise alone explains (min 1)."""
    return np.maximum(1, misfit.min(axis=1) / (n_pmus - 1))


def checked(grid, pmus, r, limit=6.0):
    """Resistive scan, replaced by the free scan where no resistive fault fits.

    For a truly resistive fault the best resistive misfit exceeds the best free misfit by
    a chi-square amount with one degree of freedom, halved. That passes 6.0 about once in
    2,000 faults. Returns the misfits and a flag that is True where the resistive scan
    was kept.
    """
    free, tied = one_bus(grid, pmus, r), resistive(grid, pmus, r)
    excess = (tied.min(axis=1) - free.min(axis=1)) / noise_scale(free, len(pmus))
    keep = excess <= limit
    return np.where(keep[:, None], tied, free), keep


def scores(misfit, n_pmus):
    """Distance of every bus from the best one, in units of the noise. The best is 0."""
    best = misfit.min(axis=1, keepdims=True)
    return (misfit - best) / noise_scale(misfit, n_pmus)[:, None]


def calibrate(true_bus_scores, coverage=0.95):
    """Score cut-off that keeps the true bus in the list for `coverage` of similar faults."""
    s = np.sort(true_bus_scores)
    rank = int(np.ceil((len(s) + 1) * coverage))
    return float(s[min(rank, len(s)) - 1])
