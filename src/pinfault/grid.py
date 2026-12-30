"""Grid model: power flow, bus impedance matrix and outages for the IEEE 118-bus system.

Buses are numbered from 0 inside the code and from 1 in everything shown to the user.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from importlib.resources import files

import numpy as np

BASE_MVA = 100.0
MACHINE_X = 0.20  # assumed subtransient reactance of every machine, pu on 100 MVA


@dataclass(frozen=True)
class Grid:
    kind: np.ndarray  # 1 load bus, 2 voltage-controlled bus, 3 slack bus
    load: np.ndarray  # complex power demand, pu
    shunt: np.ndarray  # complex shunt admittance, pu
    v_ref: np.ndarray  # published voltages: solver start and set-points
    gen_bus: np.ndarray
    gen_p: np.ndarray
    gen_v: np.ndarray
    gen_x: np.ndarray
    f: np.ndarray
    t: np.ndarray
    z: np.ndarray  # series impedance of each branch
    b: np.ndarray  # total line charging of each branch
    tap: np.ndarray  # complex transformer ratio
    on: np.ndarray  # branch in service

    @property
    def n(self):
        return len(self.kind)

    @cached_property
    def ybus(self):
        y = np.diag(self.shunt).astype(complex)
        ys, ys_half = 1 / self.z, 1 / self.z + 0.5j * self.b
        f, t, on = self.f, self.t, self.on
        np.add.at(y, (f[on], f[on]), (ys_half / abs(self.tap) ** 2)[on])
        np.add.at(y, (t[on], t[on]), ys_half[on])
        np.add.at(y, (f[on], t[on]), (-ys / self.tap.conj())[on])
        np.add.at(y, (t[on], f[on]), (-ys / self.tap)[on])
        return y

    @cached_property
    def v(self):
        """Voltages before the fault, from a Newton power flow."""
        return power_flow(self)

    @cached_property
    def zbus(self):
        """Bus impedance matrix with machines and constant-impedance loads included."""
        y = self.ybus.copy()
        np.add.at(y, (self.gen_bus, self.gen_bus), 1 / (1j * self.gen_x))
        y[np.diag_indices(self.n)] += self.load.conj() / abs(self.v) ** 2
        return np.linalg.inv(y)

    @cached_property
    def adjacency(self):
        a = np.eye(self.n, dtype=bool)
        a[self.f[self.on], self.t[self.on]] = a[self.t[self.on], self.f[self.on]] = True
        return a

    def is_connected(self):
        seen = np.zeros(self.n, bool)
        seen[0] = True
        while True:
            grown = self.adjacency[seen].any(axis=0)
            if (grown == seen).all():
                return bool(seen.all())
            seen = grown

    def without_branch(self, index):
        on = self.on.copy()
        on[index] = False
        return replace(self, on=on)

    def with_errors(self, rng, branch=0.0, machine=0.0):
        """Copy with impedances and machine reactances off by up to the given fractions."""
        return replace(
            self,
            z=self.z * rng.uniform(1 - branch, 1 + branch, len(self.z)),
            gen_x=self.gen_x * rng.uniform(1 - machine, 1 + machine, len(self.gen_x)),
        )

    def safe_outages(self):
        """Branches that can be switched out without splitting the grid."""
        return [i for i in range(len(self.f)) if self.without_branch(i).is_connected()]


def power_flow(grid, tol=1e-9, max_iter=20):
    y, pv = grid.ybus, np.flatnonzero(grid.kind == 2)
    pq = np.flatnonzero(grid.kind == 1)
    pvpq = np.r_[pv, pq]
    s = -grid.load
    np.add.at(s, grid.gen_bus, grid.gen_p)
    vm, va = abs(grid.v_ref), np.angle(grid.v_ref)
    vm[grid.gen_bus] = grid.gen_v
    for _ in range(max_iter):
        v = vm * np.exp(1j * va)
        i = y @ v
        miss = v * i.conj() - s
        error = np.r_[miss[pvpq].real, miss[pq].imag]
        if abs(error).max() < tol:
            return v
        ds_da = 1j * np.diag(v) @ (np.diag(i) - y @ np.diag(v)).conj()
        unit = v / vm
        ds_dm = np.diag(v) @ (y @ np.diag(unit)).conj() + np.diag(i.conj() * unit)
        jac = np.block(
            [
                [ds_da[np.ix_(pvpq, pvpq)].real, ds_dm[np.ix_(pvpq, pq)].real],
                [ds_da[np.ix_(pq, pvpq)].imag, ds_dm[np.ix_(pq, pq)].imag],
            ]
        )
        step = np.linalg.solve(jac, -error)
        va[pvpq] += step[: len(pvpq)]
        vm[pq] += step[len(pvpq) :]
    raise RuntimeError("power flow did not converge")


def _table(name):
    path = files("pinfault") / "data" / f"{name}.csv"
    with path.open() as handle:
        return np.genfromtxt(handle, delimiter=",", names=True)


def ieee118(machine_x=MACHINE_X):
    bus, gen, branch = _table("bus"), _table("gen"), _table("branch")
    ratio = np.where(branch["ratio"] == 0, 1.0, branch["ratio"])
    return Grid(
        kind=bus["type"].astype(int),
        load=(bus["pd_mw"] + 1j * bus["qd_mvar"]) / BASE_MVA,
        shunt=(bus["gs_mw"] + 1j * bus["bs_mvar"]) / BASE_MVA,
        v_ref=bus["vm_pu"] * np.exp(1j * np.deg2rad(bus["va_deg"])),
        gen_bus=gen["bus"].astype(int) - 1,
        gen_p=gen["pg_mw"] / BASE_MVA,
        gen_v=gen["vg_pu"],
        gen_x=np.full(len(gen), machine_x),
        f=branch["from_bus"].astype(int) - 1,
        t=branch["to_bus"].astype(int) - 1,
        z=branch["r_pu"] + 1j * branch["x_pu"],
        b=branch["b_pu"],
        tap=ratio * np.exp(1j * np.deg2rad(branch["shift_deg"])),
        on=np.ones(len(branch), bool),
    )
