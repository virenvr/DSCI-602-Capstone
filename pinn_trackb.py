#!/usr/bin/env python3
"""Track B - PINN flow reconstruction across the four geometry datasets.

For every selected case one PINN reconstructs the full (u, v, p) field from a nested sensor set,
the case's boundary conditions and steady Navier-Stokes, and is scored against the CFD field.
Datasets: shapes_in_cavity, shapes_in_channel, airfoils, steps (data/trackB_geometry/<dataset>).

By default the 'test' split is used (10 geometries per dataset). Sweep sensor counts and noise with
--n-sensors / --noise; each (case, n, noise) is one run.

Outputs
    results/trackB_geometry/<dataset>/<run>/      metrics.json, history.csv, prediction.npz, plots, model.pt
    results/trackB_geometry/<dataset>/summary_single.csv
    results/trackB_geometry/summary_by_family.csv  median / mean |U| error and failure rate per
                                                   dataset x n_sensors x noise
    results/trackB_geometry/summary_by_subtype.csv same, split by subtype (e.g. bfs, rib, NACA codes)

Examples
    python pinn_trackb.py --family airfoils --max-cases 2 --dry-run
    python pinn_trackb.py --family steps airfoils --n-sensors 25 50 100 200 --noise 0 0.05
    python pinn_trackb.py --cases afl_000 --family airfoils --animate --anim-field Umag vorticity
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinn_core import (apply_shard, all_rows, add_common_args, aggregate, dataset_cases, read_rows,  # noqa: E402
                       reconstruct_case, selected_datasets, setup)

TRACK = "trackB_geometry"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_args(p)
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"],
                   help="geometry split to reconstruct")
    p.add_argument("--cases", nargs="*", help="explicit case names (overrides --split)")
    p.add_argument("--max-cases", type=int, help="at most this many cases per dataset")
    args = p.parse_args()

    plan = []
    for ds in selected_datasets(args, TRACK):
        names = args.cases or dataset_cases(ds, split=None if args.split == "all" else args.split)
        names = [n for n in names if (ds / "fields" / f"{n}.npz").exists()][:args.max_cases]
        plan += [(ds, n, k, z) for n in names for k in args.n_sensors for z in args.noise]
    plan = apply_shard(plan, args.shard)
    print(f"{len(plan)} runs planned")
    if args.dry_run:
        for ds, n, k, z in plan:
            print(f"  {ds.name:18s} {n:10s} n_sensors={k:<4d} noise={z}")
        return
    device = setup(args)
    out = Path(args.out) / TRACK
    for ds, name, k, z in plan:
        reconstruct_case(ds, name, args, device, out / ds.name, k, z)

    rows = all_rows(out, "summary_single.csv")   # every dataset run so far (parallel jobs too)
    aggregate(rows, ["dataset", "n_sensors", "noise"], out / "summary_by_family.csv",
              "Track B - reconstruction error by dataset")
    aggregate(rows, ["dataset", "subtype", "n_sensors", "noise"], out / "summary_by_subtype.csv")


if __name__ == "__main__":
    main()