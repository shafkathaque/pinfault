"""Command line: pinfault locate | ties | study | figures."""

import argparse
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import locate, placement
from .grid import ieee118
from .measure import simulate

RESULTS = files("pinfault") / "data" / "results.json"


def number(low, high):
    def parse(text):
        value = float(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be between {low:g} and {high:g}")
        return value

    return parse


def find_branch(grid, text):
    try:
        ends = {int(b) - 1 for b in text.split("-")}
    except ValueError:
        raise SystemExit(f"--outage must look like 53-54, not {text!r}") from None
    found = [i for i in range(len(grid.f)) if {grid.f[i], grid.t[i]} == ends]
    if not found:
        raise SystemExit(f"no branch {text} in the grid")
    if not grid.without_branch(found[0]).is_connected():
        raise SystemExit(f"switching out {text} would split the grid")
    return found[0]


def run_locate(args):
    model = ieee118()
    if not 1 <= args.bus <= model.n:
        raise SystemExit(f"--bus must be between 1 and {model.n}")
    real = model.without_branch(find_branch(model, args.outage)) if args.outage else model
    pmus = placement.subset(placement.cover(model), args.pmus)
    rng = np.random.default_rng(args.seed)
    r = simulate(real, args.bus - 1, args.r + 1j * args.x, pmus, args.noise, rng)
    misfit, kept = locate.checked(model, pmus, r)
    score = locate.scores(misfit, len(pmus))[0]
    rows = json.loads(RESULTS.read_text())["lists"]["rows"]
    limit = next(row["limit"] for row in rows if row["pmus"] == args.pmus)
    order = np.argsort(score)
    listed = [int(b) for b in order if score[b] <= limit]
    print(f"True fault:     bus {args.bus}")
    print(f"Best match:     bus {order[0] + 1}")
    print(f"Candidate list: {', '.join(str(b + 1) for b in listed)}")
    print(f"Fit used:       {'resistive' if kept[0] else 'free current (not resistive)'}")
    noise = locate.noise_scale(misfit, len(pmus))[0]
    if noise > 3:
        print(f"Warning:        misfit is {noise:.0f} times what noise explains; "
              "the grid model may be wrong")


def run_ties(args):
    model = ieee118()
    pmus = placement.subset(placement.cover(model), args.pmus)
    groups = placement.ties(model, pmus)
    print(f"{len(pmus)} PMUs at buses {', '.join(str(b + 1) for b in pmus)}")
    print("Faults that look identical if the current can be anything:")
    for group in groups:
        print("  buses " + ", ".join(str(b + 1) for b in group))


def run_study(args):
    from .study import run

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(), indent=1) + "\n")
    print(f"Saved {args.out}")


def run_figures(args):
    from .plots import save_all

    source = args.results or RESULTS
    save_all(json.loads(source.read_text()), args.out)
    print(f"Saved figures in {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pinfault", description=__doc__)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("locate", help="simulate one fault and locate it")
    p.add_argument("--bus", type=int, required=True)
    p.add_argument("--r", type=number(0, 5), default=0.0, help="fault resistance, pu")
    p.add_argument("--x", type=number(0, 5), default=0.0, help="fault reactance, pu")
    p.add_argument("--noise", type=number(1e-5, 0.1), default=0.005, help="0.01 means 1 %%")
    p.add_argument("--pmus", type=int, choices=(32, 20, 12), default=32)
    p.add_argument("--outage", help="branch out of service but unreported, e.g. 53-54")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=run_locate)

    p = sub.add_parser("ties", help="list faults the PMUs cannot tell apart")
    p.add_argument("--pmus", type=int, choices=(32, 20, 12), default=32)
    p.set_defaults(run=run_ties)

    p = sub.add_parser("study", help="rerun every experiment")
    p.add_argument("--out", type=Path, default=Path("output/results.json"))
    p.set_defaults(run=run_study)

    p = sub.add_parser("figures", help="draw the figures")
    p.add_argument("--results", type=Path)
    p.add_argument("--out", type=Path, default=Path("output/figures"))
    p.set_defaults(run=run_figures)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
