import json

import numpy as np
import pytest

from pinfault import locate, placement
from pinfault.cli import RESULTS, main
from pinfault.grid import ieee118
from pinfault.measure import simulate


@pytest.fixture(scope="module")
def grid():
    return ieee118()


@pytest.fixture(scope="module")
def cover(grid):
    return placement.cover(grid)


def readings(grid, pmus, zf=0.0, sigma=0.005, seed=0, buses=None):
    buses = np.arange(grid.n) if buses is None else buses
    return simulate(grid, buses, zf, pmus, sigma, np.random.default_rng(seed))


def test_grid_size(grid):
    assert (grid.n, len(grid.f), len(grid.gen_bus)) == (118, 186, 54)


def test_power_flow_balances_and_matches_published_losses(grid):
    s = grid.v * (grid.ybus @ grid.v).conj()
    load_buses = grid.kind == 1
    assert np.allclose(s[load_buses], -grid.load[load_buses], atol=1e-8)
    assert s.sum().real * 100 == pytest.approx(132.86, abs=0.01)


def test_bus_47_matches_an_independent_pandapower_model(grid):
    assert grid.zbus[46, 46] == pytest.approx(0.0169 + 0.0581j, abs=2e-4)
    assert abs(grid.v[46] / grid.zbus[46, 46]) == pytest.approx(16.81, abs=0.05)


def test_fault_voltages_match_a_directly_solved_network(grid):
    """Put the fault in as a real shunt and solve again, without the superposition formula."""
    k, zf = 46, 0.05 + 0.01j
    y = np.linalg.inv(grid.zbus)
    source = y @ grid.v
    y[k, k] += 1 / zf
    solved = np.linalg.solve(y, source)
    r = simulate(grid, k, zf, np.arange(grid.n), 1e-12, np.random.default_rng(0))
    assert np.allclose(r.dv[0], solved - grid.v, atol=1e-9)


def test_outages_keep_the_grid_whole(grid):
    safe = grid.safe_outages()
    assert len(safe) == 177
    bridge = next(i for i in range(len(grid.f)) if i not in safe)
    assert not grid.without_branch(bridge).is_connected()


def test_cover_sees_every_bus_with_32_pmus(grid, cover):
    assert len(cover) == 32
    assert grid.adjacency[cover].any(axis=0).all()


def test_ties(grid, cover):
    groups = [[b + 1 for b in g] for g in placement.ties(grid, cover)]
    assert groups == [[9, 10], [12, 117], [68, 116], [71, 73], [86, 87], [110, 111, 112]]
    assert placement.ties(grid, np.arange(grid.n)) == []


def test_l1_reaches_but_cannot_pass_the_tie_limit(grid, cover):
    picks = locate.l1_pick(grid, cover, readings(grid, cover), 0.005)
    assert (picks == np.arange(118)).sum() == 111


def test_l1_solution_is_feasible_and_beats_the_true_answer(grid, cover):
    r = readings(grid, cover, buses=np.array([46]))
    a = -grid.zbus[cover]
    eps = 1.5 * 0.005 * np.linalg.norm(r.v_pre[0])
    x = locate.l1(grid, cover, r.dv[0], eps)
    assert np.linalg.norm(r.dv[0] - a @ x) <= eps * (1 + 1e-6)
    size = np.linalg.norm(a, axis=0)
    truth = abs(grid.v[46] / grid.zbus[46, 46])
    assert (size * abs(x)).sum() <= size[46] * truth
    assert abs(x).argmax() == 46


def test_resistive_fit_breaks_every_tie(grid, cover):
    r = readings(grid, cover)
    assert (locate.resistive(grid, cover, r).argmin(axis=1) == np.arange(118)).all()


def test_nearest_resistive_current_against_a_fine_search():
    rng = np.random.default_rng(0)
    points = (rng.normal(size=(200, 1)) + 1j * rng.normal(size=(200, 1))) * 15
    v, z = np.array([1.02 * np.exp(0.3j)]), np.array([0.017 + 0.058j])
    found = locate.nearest_resistive_current(points, v, z)
    arc = np.r_[v / (z + np.r_[0, np.geomspace(1e-6, 1e4, 200_000)]), 0]
    best = abs(points - arc).min(axis=1)
    assert np.allclose(abs(points - found)[:, 0], best, atol=1e-3)


def test_resistive_misfit_is_never_below_the_free_one(grid, cover):
    r = readings(grid, cover, zf=0.03 + 0.04j)
    assert (locate.resistive(grid, cover, r) >= locate.one_bus(grid, cover, r) - 1e-9).all()


def test_misfit_of_the_true_bus_matches_the_noise(grid, cover):
    buses = np.tile(np.arange(118), 20)
    r = readings(grid, cover, buses=buses)
    truth = locate.one_bus(grid, cover, r)[np.arange(len(buses)), buses]
    assert truth.mean() == pytest.approx(len(cover) - 1, rel=0.03)


def test_self_check_rescues_reactive_faults(grid, cover):
    buses = np.tile(np.arange(118), 5)
    r = readings(grid, cover, zf=0.02j, buses=buses)
    plain = (locate.resistive(grid, cover, r).argmin(axis=1) == buses).mean()
    misfit, kept = locate.checked(grid, cover, r)
    assert plain < 0.5
    assert (misfit.argmin(axis=1) == buses).mean() > 0.9
    assert kept.mean() < 0.01


def test_self_check_leaves_resistive_faults_alone(grid, cover):
    r = readings(grid, cover, zf=0.05, buses=np.tile(np.arange(118), 10))
    assert locate.checked(grid, cover, r)[1].mean() > 0.995


def test_calibration_reaches_its_target():
    rng = np.random.default_rng(0)
    limit = locate.calibrate(rng.exponential(size=5000), 0.95)
    assert (rng.exponential(size=50_000) <= limit).mean() == pytest.approx(0.95, abs=0.015)


def test_greedy_adds_distinct_sites(grid):
    order = placement.greedy(grid, 3, repeats=1)
    assert len(set(order.tolist())) == 3


def test_stored_results_hold_their_headline_claims():
    results = json.loads(RESULTS.read_text())
    mean = results["every_outage"]["mean"]
    assert mean["checked"] > mean["one_bus"]
    for row in results["compare"]:
        assert row["checked"] >= row["l1"]
    for row in results["lists"]["rows"]:
        assert row["coverage"] == pytest.approx(95, abs=1)


def test_cli_locate(capsys):
    main(["locate", "--bus", "12"])
    out = capsys.readouterr().out
    assert "Best match:     bus 12" in out and "Candidate list: 12\n" in out


def test_cli_reports_a_tie_for_a_reactive_fault(capsys):
    main(["locate", "--bus", "12", "--x", "0.05"])
    out = capsys.readouterr().out
    assert "117" in out and "not resistive" in out


@pytest.mark.parametrize(
    "extra", [["--bus", "0"], ["--bus", "119"], ["--bus", "5", "--r", "nan"],
              ["--bus", "5", "--r", "-1"], ["--bus", "5", "--noise", "0"],
              ["--bus", "5", "--outage", "1-118"], ["--bus", "5", "--outage", "x"],
              ["--bus", "5", "--outage", "9-10"]])
def test_cli_rejects_bad_input(extra):
    with pytest.raises(SystemExit) as stop:
        main(["locate", *extra])
    assert stop.value.code not in (0, None)


def test_figures(tmp_path):
    main(["figures", "--out", str(tmp_path)])
    assert len(list(tmp_path.glob("*.png"))) == 4
