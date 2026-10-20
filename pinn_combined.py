#!/usr/bin/env python3
"""Track A-B-C-D - combined: sparsity x noise x geometry x Reynolds number.

For each geometry in data/trackABCD_combined/<dataset> one Re-conditioned PINN (inputs x, y, log Re)
is trained on sensors from the 're_split = train' cases and evaluated at every Re (train, interp,
extrap), repeated over a grid of nested sensor counts and noise levels. Results are summarised as a
matrix over dataset x geometry split (train / test geometries) x Re split x n_sensors x noise, so
failures can be attributed to sparsity, noise, geometry, Re, or their interaction.

Note: each PINN is fitted per geometry, so 'geom_split = test' marks geometries for attribution
(e.g. comparing error statistics), not geometries the network has never seen.

Outputs
    results/trackABCD_combined/<dataset>/<run>/    metrics.json, per-Re predictions and plots, model.pt
    results/trackABCD_combined/<dataset>/summary_parametric.csv
    results/trackABCD_combined/summary_matrix.csv  dataset x geom_split x Re split x n_sensors x noise
    results/trackABCD_combined/summary_sparsity_noise.csv   all datasets: Re split x n_sensors x noise

Examples
    python pinn_combined.py --dry-run
    python pinn_combined.py --family shapes_in_channel --geom-split test
    python pinn_combined.py --family airfoils --n-sensors 25 100 500 --noise 0 0.05 0.1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinn_core import (add_common_args, aggregate, dataset_geometries, read_rows,  # noqa: E402
                       reconstruct_reynolds, selected_datasets, setup)

TRACK = "trackABCD_combined"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_args(p, n_sensors=(25, 100, 500), noise=(0.0, 0.05))
    p.add_argument("--geometry", nargs="*", help="geometry tags (default: every geometry matching --geom-split)")
    p.add_argument("--geom-split", default="all", choices=["train", "test", "all"])
    p.add_argument("--max-geometries", type=int, help="at most this many geometries per dataset")
    p.add_argument("--no-holdout-physics", dest="holdout_physics", action="store_false",
                   help="enforce physics only at the training Re (default: at every Re)")
    args = p.parse_args()

    plan = []
    for ds in selected_datasets(args, TRACK):
        avail = dataset_geometries(ds, geom_split=None if args.geom_split == "all" else args.geom_split)
        geos = [g for g in (args.geometry or avail) if g in avail][:args.max_geometries]
        plan += [(ds, g, k, z) for g in geos for k in args.n_sensors for z in args.noise]
    print(f"{len(plan)} Re-conditioned runs planned")
    if args.dry_run:
        for ds, g, k, z in plan:
            print(f"  {ds.name:18s} {g:10s} n_sensors={k:<4d} noise={z}")
        return
    device = setup(args)
    out = Path(args.out) / TRACK
    for ds, g, k, z in plan:
        reconstruct_reynolds(ds, g, args, device, out / ds.name, k, z, split_key="re_split", run_prefix="abcd")

    rows = [r for ds in selected_datasets(args, TRACK) for r in read_rows(out / ds.name / "summary_parametric.csv")]
    aggregate(rows, ["dataset", "geom_split", "split", "n_sensors", "noise"], out / "summary_matrix.csv",
              "Combined - error matrix (split = Re split)")
    aggregate(rows, ["split", "n_sensors", "noise"], out / "summary_sparsity_noise.csv")


if __name__ == "__main__":
    main()