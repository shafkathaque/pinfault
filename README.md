# pinfault

Find the bus where a short circuit happened on a transmission grid, using voltage readings from a few phasor measurement units (PMUs).

The test grid is the IEEE 118-bus system. Every fault is simulated; no field data is used.

![One fault, two fits](docs/figures/tie.png)

## Main findings

- **Some faults cannot be told apart.** With 32 PMUs placed so that every bus has one on it or next to it, 13 buses fall into six groups whose faults give identical readings if the fault current can take any value. An unlucky guess in each group costs seven buses, so 111 of 118 (94.1 %) is the most such a method can locate. L1 sparse recovery reaches exactly that.
- **A little physics breaks the ties.** Most short circuits behave like a resistance. Allowing only the currents a resistance could draw located all 118 bolted faults at 0.5 % noise, with the same PMUs.
- **That rule needs a check.** On its own it drops to 38 % for a fault with 0.02 pu of reactance. A self-check notices the poor fit and falls back to the free-current fit, which stays near 94 %.
- **Wrong grid data is the hard case.** With one line out of service and not reported, accuracy averages 98.1 % over all 177 possible outages, and 91.5 % for the worst one. Next to the outage, answers can be wrong and look certain.

## Results

Share of faults located at the exact bus, averaged over three fault resistances (0, 0.05 and 0.2 pu) and three noise levels (0.5, 1 and 2 %):

| PMUs | L1 sparse recovery | Free-current fit | Resistive fit with self-check |
|---|---|---|---|
| 32 | 86.3 % | 87.1 % | **95.2 %** |
| 20 | 72.6 % | 75.3 % | **89.1 %** |
| 12 | 59.2 % | 62.3 % | **80.9 %** |

![Accuracy by noise and PMU count](docs/figures/accuracy.png)

### When the assumptions fail

Bolted faults, 32 PMUs, 0.5 % noise. The locator always uses the original grid data.

| What is wrong | Free-current fit | Resistive, no check | Resistive with self-check |
|---|---|---|---|
| Nothing | 93.8 % | 100 % | 99.9 % |
| One unreported outage, mean of 177 | 92.5 % | 99.2 % | 98.1 % |
| Line impedances off by up to 20 % | 92.5 % | 99.0 % | 94.9 % |
| Machine reactances off by up to 50 % | 90.0 % | 99.1 % | 94.2 % |
| Fault has 0.02 pu reactance | 93.8 % | 38.0 % | 93.8 % |

The self-check costs a few points when the grid data is wrong, and prevents the collapse in the last row.

![Effect of fault reactance](docs/figures/reactance.png)

### Candidate lists

Instead of a single bus, the locator can return every bus that fits almost as well as the best one. The cut-off was set on 89 outages so that the list holds the true bus 95 % of the time, then tested on the 88 others.

| PMUs | List holds the true bus | Same, next to the outage | Mean list length | Lists with one bus |
|---|---|---|---|---|
| 32 | 94.9 % | 79.3 % | 1.1 | 88.7 % |
| 20 | 95.0 % | 79.8 % | 1.7 | 69.1 % |
| 12 | 94.8 % | 79.4 % | 3.4 | 51.8 % |

The 95 % holds on average, not everywhere: beside an unreported outage it falls to about 79 %.

### PMU sites

Choosing sites for locating faults, rather than for coverage, helps most when PMUs are few: 86.2 % against 76.9 % with 12 PMUs, and 97.6 % against 96.0 % with 32.

![Accuracy by number of PMUs](docs/figures/pmus.png)

## Method

1. A Newton power flow gives the voltages before the fault. Machines (0.2 pu reactance, assumed) and loads are then added to form the bus impedance matrix **Z**.
2. A fault at bus *k* draws a current *I* = *V*ₖ / (*Z*ₖₖ + *Z*_f) and changes the voltage at bus *m* by −*Z*ₘₖ *I*. Each PMU reading carries a random relative error.
3. Three locators read the voltage changes:
   - **L1 sparse recovery** finds the smallest set of currents that explains them.
   - **Free-current fit** tries each bus in turn with any current.
   - **Resistive fit** tries each bus with only the currents possible for *Z*_f = *R* ≥ 0. These lie on a circular arc, so the best one has an exact formula.
4. The self-check compares the last two. If the best resistive fit is worse than noise can explain, the free-current fit is used.

**Why ties happen.** If the only path from a bus to every PMU runs through its neighbour, a fault at either one disturbs the PMUs in the same pattern, and only the size of the current differs. Explaining a fault at bus 12 as one at bus 117 needs a fault impedance that no resistance has.

## Limits

- Balanced three-phase faults at buses only. Faults part-way along a line and unbalanced faults are not covered.
- Noise size is assumed known, and voltages before the fault come from the grid model.
- Machines are a single assumed reactance; inverter-based generation is not modelled.
- PMU sites were chosen and tested on the same grid, with different random noise.

## Use

```bash
pip install -e ".[dev]"
pinfault locate --bus 12                    # simulate a fault and locate it
pinfault locate --bus 12 --x 0.05           # reactive fault: buses 12 and 117 tie
pinfault locate --bus 54 --outage 53-54     # unreported outage: wrong bus, with a warning
pinfault ties                               # faults the PMUs cannot tell apart
pinfault study                              # rerun every experiment (about 20 s on 10 cores)
pinfault figures
pytest
```

## Checks

- Power-flow losses are 132.86 MW, the standard figure for this case.
- The impedance and fault current at bus 47 match a separate pandapower model to within 0.3 %.
- Simulated fault voltages match a network solved directly with the fault in place.

## Data

Grid data: IEEE 118-bus test case from the University of Washington power systems archive, as converted in [MATPOWER](https://github.com/MATPOWER/matpower/blob/master/data/case118.m).
