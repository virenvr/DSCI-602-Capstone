#!/usr/bin/env python3
"""Track C - Reynolds-number generalization with Re-conditioned PINNs.

For each representative geometry (data/trackC_reynolds/<dataset>) one PINN with inputs (x, y, log Re)
is trained on sensor data from the 'train' Re cases only, while boundary conditions and the
Navier-Stokes residual are enforced at every Re. It is then evaluated on every Re case:
train, interp_holdout (inside the training range) and extrap_holdout (beyond it).
--per-case additionally trains an ordinary single-case PINN at every Re (with its own sensors) as a
baseline, so you can separate "hard flow" from "failed to generalize".

Outputs
    results/trackC_reynolds/<dataset>/<run>/       metrics.json, per-Re predictions and plots, model.pt
    results/trackC_reynolds/<dataset>/summary_parametric.csv (+ summary_single.csv with --per-case)
    results/trackC_reynolds/summary_by_split.csv   error and failure rate per dataset x Re split x n x noise
    results/trackC_reynolds/summary_by_re.csv      per geometry and Re
Cases whose CFD did not converge are reported but left out of the summaries (unreliable reference).

Examples
    python pinn_trackc.py --dry-run
    python pinn_trackc.py --family airfoils --geometry naca0012_a4 --animate
    python pinn_trackc.py --family steps --n-sensors 50 200 --per-case
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinn_core import (add_common_args, aggregate, dataset_cases, dataset_geometries,  # noqa: E402
                       read_rows, reconstruct_case, reconstruct_reynolds, selected_datasets, setup)

TRACK = "trackC_reynolds"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_args(p)
    p.add_argument("--geometry", nargs="*", help="geometry tags (default: every geometry in each dataset)")
    p.add_argument("--no-holdout-physics", dest="holdout_physics", action="store_false",
                   help="enforce physics only at the training Re (default: at every Re)")
    p.add_argument("--per-case", action="store_true",
                   help="also train a single-case PINN at every converged Re as a baseline")
    args = p.parse_args()

    plan = []
    for ds in selected_datasets(args, TRACK):
        geos = [g for g in (args.geometry or dataset_geometries(ds)) if g in dataset_geometries(ds)]
        plan += [(ds, g, k, z) for g in geos for k in args.n_sensors for z in args.noise]
    print(f"{len(plan)} Re-conditioned runs planned" + (" (+ per-case baselines)" if args.per_case else ""))
    if args.dry_run:
        for ds, g, k, z in plan:
            print(f"  {ds.name:18s} {g:16s} n_sensors={k:<4d} noise={z}")
        return
    device = setup(args)
    out = Path(args.out) / TRACK
    for ds, g, k, z in plan:
        reconstruct_reynolds(ds, g, args, device, out / ds.name, k, z, split_key="split")
        if args.per_case:
            for name in dataset_cases(ds, geometry=g):
                reconstruct_case(ds, name, args, device, out / ds.name, k, z)

    rows = [r for ds in selected_datasets(args, TRACK) for r in read_rows(out / ds.name / "summary_parametric.csv")]
    aggregate(rows, ["dataset", "split", "n_sensors", "noise"], out / "summary_by_split.csv",
              "Track C - Re-conditioned PINN error by Re split")
    aggregate(rows, ["dataset", "geometry", "Re", "split", "n_sensors", "noise"], out / "summary_by_re.csv")
    if args.per_case:
        base = [r for ds in selected_datasets(args, TRACK) for r in read_rows(out / ds.name / "summary_single.csv")]
        aggregate(base, ["dataset", "split", "n_sensors", "noise"], out / "summary_per_case_baseline.csv",
                  "Track C - single-case PINN baseline by Re split")


if __name__ == "__main__":
    main()