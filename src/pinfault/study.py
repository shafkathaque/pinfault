"""The experiments behind the README. `run()` returns plain numbers that go to JSON."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import locate, placement
from .grid import ieee118
from .measure import Readings, simulate

NOISE = (0.005, 0.01, 0.02)
RESISTANCE = (0.0, 0.05, 0.2)
PMU_COUNTS = (32, 20, 12)
REACTANCE = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
PLACEMENT_COUNTS = (4, 8, 12, 16, 20, 24, 28, 32)


def percent(x):
    return round(100 * float(np.mean(x)), 1)


def _l1_batch(job):
    grid, pmus, readings, sigma = job
    return locate.l1_pick(grid, pmus, readings, sigma)


def scan_picks(grid, pmus, r):
    return {
        "one_bus": locate.one_bus(grid, pmus, r).argmin(axis=1),
        "resistive": locate.resistive(grid, pmus, r).argmin(axis=1),
        "checked": locate.checked(grid, pmus, r)[0].argmin(axis=1),
    }


def compare(model, cover, pool):
    """All methods on the same simulated readings, with a right and a wrong grid model."""
    rng = np.random.default_rng(1)
    outages = model.safe_outages()
    buses = np.arange(model.n)
    cases, jobs = [], []
    for wrong_model in (False, True):
        for count in PMU_COUNTS:
            pmus = placement.subset(cover, count)
            for zf in RESISTANCE:
                for sigma in NOISE:
                    if wrong_model:
                        # every fault gets its own unreported outage
                        parts = [
                            simulate(model.without_branch(rng.choice(outages)), b, zf, pmus,
                                     sigma, rng)
                            for b in buses
                        ]
                        r = Readings(*(np.vstack(x) for x in zip(
                            *(vars(p).values() for p in parts), strict=True)))
                    else:
                        r = simulate(model, buses, zf, pmus, sigma, rng)
                    cases.append((wrong_model, count, zf, sigma, pmus, r))
                    jobs.append((model, pmus, r, sigma))
    l1_picks = list(pool.map(_l1_batch, jobs))
    rows = []
    for (wrong_model, count, zf, sigma, pmus, r), l1 in zip(cases, l1_picks, strict=True):
        picks = {"l1": l1} | scan_picks(model, pmus, r)
        row = {"unreported_outage": wrong_model, "pmus": count, "zf": zf, "sigma": sigma}
        rows.append(row | {name: percent(p == buses) for name, p in picks.items()})
    return rows


def every_outage(model, pmus, sigma=0.005):
    """Bolted fault at every bus under every single unreported outage."""
    rng = np.random.default_rng(2)
    buses = np.arange(model.n)
    hits = {"one_bus": [], "resistive": [], "checked": []}
    outages = model.safe_outages()
    for branch in outages:
        r = simulate(model.without_branch(branch), buses, 0, pmus, sigma, rng)
        for name, pick in scan_picks(model, pmus, r).items():
            hits[name].append((pick == buses).mean())
    worst = outages[int(np.argmin(hits["checked"]))]
    return {
        "outages": len(outages),
        "mean": {k: percent(v) for k, v in hits.items()},
        "worst": {k: percent(min(v)) for k, v in hits.items()},
        "worst_branch": f"{model.f[worst] + 1}-{model.t[worst] + 1}",
    }


def reactive_faults(model, pmus, sigma=0.005, repeats=20):
    """What happens when the fault is not a pure resistance."""
    rng = np.random.default_rng(3)
    buses = np.tile(np.arange(model.n), repeats)
    rows = []
    for x in REACTANCE:
        r = simulate(model, buses, 1j * x, pmus, sigma, rng)
        picks = scan_picks(model, pmus, r)
        rows.append({"reactance": x} | {k: percent(p == buses) for k, p in picks.items()})
    return rows


def wrong_impedances(model, pmus, sigma=0.005, repeats=20):
    rng = np.random.default_rng(4)
    buses = np.arange(model.n)
    rows = []
    for branch, machine in ((0.1, 0), (0.2, 0), (0, 0.3), (0, 0.5)):
        hits = {"one_bus": [], "resistive": [], "checked": []}
        for _ in range(repeats):
            r = simulate(model.with_errors(rng, branch, machine), buses, 0, pmus, sigma, rng)
            for name, pick in scan_picks(model, pmus, r).items():
                hits[name].append(pick == buses)
        rows.append({"branch": branch, "machine": machine}
                    | {k: percent(v) for k, v in hits.items()})
    return rows


def placements(model, cover, sigma=0.01, repeats=10, random_sets=20):
    """Planned PMU sites against random parts of the coverage placement."""
    rng = np.random.default_rng(5)
    buses = np.tile(np.arange(model.n), repeats * len(RESISTANCE))
    zf = np.repeat(RESISTANCE, model.n * repeats)

    def accuracy(pmus):
        r = simulate(model, buses, zf, pmus, sigma, rng)
        return percent(locate.resistive(model, pmus, r).argmin(axis=1) == buses)

    order = placement.greedy(model, max(PLACEMENT_COUNTS))
    rows = []
    for count in PLACEMENT_COUNTS:
        sets = 1 if count >= len(cover) else random_sets
        others = [accuracy(placement.subset(cover, count, seed)) for seed in range(sets)]
        rows.append({"pmus": count, "planned": accuracy(order[:count]),
                     "coverage": round(float(np.mean(others)), 1),
                     "low": min(others), "high": max(others)})
    return {"order": [int(b) + 1 for b in order], "rows": rows}


def mixed_faults(grid, buses, pmus, rng):
    """Random faults: up to 0.2 pu resistance, reactance up to 10 % of it, 0.5-2 % noise."""
    resistance = rng.uniform(0, 0.2, len(buses))
    zf = resistance * (1 + 1j * rng.uniform(0, 0.1, len(buses)))
    return simulate(grid, buses, zf, pmus, rng.choice(NOISE, len(buses)), rng)


def candidate_lists(model, cover, target=0.95, repeats=3):
    """Calibrate the lists on half of the outages, then check them on the other half."""
    rng = np.random.default_rng(6)
    outages = rng.permutation(model.safe_outages())
    halves = np.array_split(outages, 2)
    buses = np.tile(np.arange(model.n), repeats)
    index = np.arange(len(buses))
    rows = []
    for count in PMU_COUNTS:
        pmus = placement.subset(cover, count)

        def collect(branches, pmus=pmus):
            out = []
            for branch in branches:
                r = mixed_faults(model.without_branch(branch), buses, pmus, rng)
                out.append(locate.scores(locate.checked(model, pmus, r)[0], len(pmus)))
            return np.array(out)

        limit = locate.calibrate(collect(halves[0])[:, index, buses].ravel(), target)
        test = collect(halves[1])
        listed = test <= limit
        hit = listed[:, index, buses]
        size = listed.sum(axis=2)
        first = test.argmin(axis=2) == buses
        near = np.array([model.adjacency[[model.f[b], model.t[b]]].any(axis=0)[buses]
                         for b in halves[1]])
        rows.append({
            "pmus": count, "limit": round(limit, 2), "coverage": percent(hit),
            "coverage_near_outage": percent(hit[near]),
            "median_size": float(np.median(size)), "mean_size": round(float(size.mean()), 1),
            "single": percent(size == 1), "single_right": percent(first[size == 1]),
            "all_right": percent(first),
            "worst_outage": percent(hit.mean(axis=1).min()),
        })
    return {"target": target, "outages": [len(h) for h in halves], "rows": rows}


def run():
    """Every experiment has its own random seed, so running them side by side is safe."""
    model = ieee118()
    cover = placement.cover(model)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        parts = {
            "every_outage": pool.submit(every_outage, model, cover),
            "reactive": pool.submit(reactive_faults, model, cover),
            "wrong_impedances": pool.submit(wrong_impedances, model, cover),
            "placement": pool.submit(placements, model, cover),
            "lists": pool.submit(candidate_lists, model, cover),
        }
        results = {
            "cover": [int(b) + 1 for b in cover],
            "ties": [[b + 1 for b in g] for g in placement.ties(model, cover)],
            "compare": compare(model, cover, pool),
        }
        return results | {name: job.result() for name, job in parts.items()}
