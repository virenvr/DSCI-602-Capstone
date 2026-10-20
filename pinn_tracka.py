#!/usr/bin/env python3
"""Track A - PINN flow reconstruction from sparse, noisy data (lid-driven cavity, Re 100 / 400 / 1000).

Two commands
  generate   run the OpenFOAM simulations and write the sensor sets (data/trackA_sparse/), using the
             case definitions in the Track A data script (trackA_sparse_data.py or tracka_sparse.py)
  train      one PINN per (Re case, sensor count, noise, placement, seed): reconstruct the full
             (u, v, p) field from that sensor set + boundary conditions + steady Navier-Stokes, and
             map the error against sparsity, noise and placement

Track A sensor sets are independent per (n, noise, strategy, seed) - the grid written by
`generate` is n = 10 25 50 100 250 500 1000, noise = 0 0.01 0.05 0.1, strategy = random rakes
clustered, seed = 0 1 2. The default train sweep is a small slice of it; widen it with the flags.

Outputs
    results/trackA_sparse/<run>/                metrics.json, history.csv, prediction.npz, plots, model.pt
    results/trackA_sparse/summary_single.csv    one row per run
    results/trackA_sparse/summary_sparsity.csv  error and failure rate per Re x strategy x n x noise
    results/trackA_sparse/summary_overall.csv   per strategy x n x noise (all Re pooled)
    results/trackA_sparse/sparsity_curves.png   median |U| error vs sensor count, one panel per
                                                Re x strategy, one line per noise level

Examples
    python pinn_tracka.py generate --foam-prefix "$FOAM_PREFIX" --jobs 3
    python pinn_tracka.py train --dry-run
    python pinn_tracka.py train --n-sensors 10 25 50 100 250 500 1000 --noise 0 0.05 0.1
    python pinn_tracka.py train --strategy random rakes clustered --seed 0 1 2 --re 1000
    python pinn_tracka.py train --generate --foam-prefix "$FOAM_PREFIX"     # generate first if missing
The FOAM_PREFIX environment variable is used as the default --foam-prefix
(e.g. export FOAM_PREFIX="$(command -v apptainer) exec $HOME/openfoam.sif bash $HOME/foamexec.sh").
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinn_core import (_with, add_common_args, aggregate, read_rows, reconstruct_case,  # noqa: E402
                       setup)

TRACK = "trackA_sparse"
DATA_SCRIPTS = ("trackA_sparse_data", "tracka_sparse")   # the Track A data script, either filename


# ======================================================================================
# Dataset generation
# ======================================================================================


def _track_a_module():
    for name in DATA_SCRIPTS:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:          # the script exists but one of its imports is missing
                raise
    raise SystemExit(f"Track A data script not found next to {Path(__file__).name} "
                     f"(looked for {', '.join(n + '.py' for n in DATA_SCRIPTS)})")


def dataset_dir(data_dir):
    return Path(data_dir) / TRACK


def dataset_ready(data_dir):
    ds = dataset_dir(data_dir)
    return (ds / "manifest.json").exists() and (ds / "sparse").is_dir()


def generate_dataset(data_dir="data", foam_prefix="", jobs=None, density_scale=1.0, iter_scale=1.0,
                     lid="uniform", only=None, overwrite=False, clean_cases=False):
    """Run the Track A OpenFOAM cases and write their sparse sensor sets.

    Uses the case list and sensor grid defined in the Track A data script, so the dataset is the
    same as running that script directly. Finished cases are reused unless overwrite=True.
    Returns the dataset folder (data_dir/trackA_sparse).
    """
    from foam_common import common_parser, run_track, write_sparse_sets
    mod = _track_a_module()
    argv = ["--data-dir", str(data_dir), "--density-scale", str(density_scale),
            "--iter-scale", str(iter_scale), "--lid", lid]
    if foam_prefix:
        argv += ["--foam-prefix", foam_prefix]
    if jobs:
        argv += ["--jobs", str(jobs)]
    if only:
        argv += ["--only", *only]
    if overwrite:
        argv.append("--overwrite")
    if clean_cases:
        argv.append("--clean-cases")
    args = common_parser("Track A dataset").parse_args(argv)
    metas = run_track(mod.TRACK, mod.build_cases(), args)
    ds = dataset_dir(data_dir).resolve()
    if metas:
        write_sparse_sets(ds, metas, mod.N_SENSORS, mod.NOISE, mod.STRATEGIES, mod.SEEDS)
    else:
        raise SystemExit("no Track A case finished - see the messages above")
    return ds


def add_generate_args(p):
    p.add_argument("--data-dir", default="data")
    p.add_argument("--foam-prefix", default=os.environ.get("FOAM_PREFIX", ""),
                   help="prefix for OpenFOAM commands, e.g. the Apptainer exec line (default: $FOAM_PREFIX)")
    p.add_argument("--jobs", type=int, help="cases run in parallel (default: half the cores)")
    p.add_argument("--density-scale", type=float, default=1.0, help="mesh resolution factor (0.5 = quick test)")
    p.add_argument("--iter-scale", type=float, default=1.0, help="SIMPLE iteration budget factor")
    p.add_argument("--lid", choices=["uniform", "regularized"], default="uniform")
    p.add_argument("--only", nargs="*", help="only cases whose name contains one of these")
    p.add_argument("--overwrite", action="store_true", help="re-run cases that already have results")
    p.add_argument("--clean-cases", action="store_true", help="delete OpenFOAM case folders after export")


# ======================================================================================
# Training sweep
# ======================================================================================


def plan_runs(args):
    """(case, n, noise, strategy, seed) for every run whose sensor set exists, plus the missing ones."""
    from pinn_core import Case, dataset_cases
    ds = dataset_dir(args.data_dir)
    names = args.cases or dataset_cases(ds)
    if args.re:
        wanted = {float(r) for r in args.re}
        names = [n for n in names if Case(ds, n).Re in wanted]
    plan, missing = [], []
    for name in names:
        case = Case(ds, name)
        for strategy in args.strategy:
            for seed in args.seed:
                for n in args.n_sensors:
                    for noise in args.noise:
                        if case.independent_sensor_file(n, strategy, seed, noise).exists():
                            plan.append((name, n, noise, strategy, seed))
                        else:
                            missing.append(f"{name}: {strategy} n={n} noise={noise} seed={seed}")
    return ds, plan, missing


def plot_sparsity(rows, path):
    """Median |U| error vs sensor count: rows of panels = Re, columns = strategy, lines = noise."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker  # noqa: F401
    except ImportError:
        return
    rows = [r for r in rows if r.get("rel_l2_Umag") not in (None, "")]
    if not rows:
        return
    Res = sorted({float(r["Re"]) for r in rows})
    strategies = sorted({r["strategy"] for r in rows})
    noises = sorted({float(r["noise"]) for r in rows})
    fig, axes = plt.subplots(len(Res), len(strategies), figsize=(4.2 * len(strategies), 3.2 * len(Res)),
                             squeeze=False, sharex=True, sharey=True)
    cmap = plt.get_cmap("viridis")
    for i, re_ in enumerate(Res):
        for j, st in enumerate(strategies):
            ax = axes[i, j]
            for k, nz in enumerate(noises):
                sel = [r for r in rows if float(r["Re"]) == re_ and r["strategy"] == st and float(r["noise"]) == nz]
                ns = sorted({int(r["n_sensors"]) for r in sel})
                if not ns:
                    continue
                err = [[float(r["rel_l2_Umag"]) for r in sel if int(r["n_sensors"]) == n] for n in ns]
                med = [np.median(e) for e in err]
                c = cmap(k / max(1, len(noises) - 1))
                ax.loglog(ns, med, "o-", color=c, ms=4, label=f"noise {nz:g}")
                if any(len(e) > 1 for e in err):  # spread over seeds
                    ax.fill_between(ns, [min(e) for e in err], [max(e) for e in err], color=c, alpha=0.15)
            all_ns = sorted({int(r["n_sensors"]) for r in rows})
            ax.set_xticks(all_ns)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.axhline(float(rows[0].get("fail_threshold") or 0.1), color="crimson", lw=0.8, ls="--")
            ax.grid(alpha=0.3, which="both")
            ax.set_title(f"Re {re_:g} - {st}", fontsize=9)
            if i == len(Res) - 1:
                ax.set_xlabel("number of sensors")
            if j == 0:
                ax.set_ylabel("|U| rel. L2 error")
    axes[0, -1].legend(fontsize=7)
    fig.suptitle("Track A: reconstruction error vs sparsity (dashed = failure threshold; band = seed spread)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train(args):
    if not dataset_ready(args.data_dir):
        if not args.generate:
            raise SystemExit(f"no Track A dataset in {dataset_dir(args.data_dir)} - run "
                             f"`python {Path(__file__).name} generate` first, or add --generate")
        generate_dataset(args.data_dir, args.foam_prefix, args.cfd_jobs)
    ds, plan, missing = plan_runs(args)
    print(f"{len(plan)} runs planned" + (f", {len(missing)} combinations have no sensor set" if missing else ""))
    for m in missing[:10]:
        print(f"  missing: {m}")
    if args.dry_run:
        for name, n, noise, st, sd in plan:
            print(f"  {name:16s} {st:9s} n_sensors={n:<5d} noise={noise:<5g} seed={sd}")
        return
    if not plan:
        raise SystemExit("nothing to run")
    device = setup(args)
    out = Path(args.out) / TRACK
    for name, n, noise, st, sd in plan:
        reconstruct_case(ds, name, _with(args, strategy=st, seed=sd), device, out, n, noise)

    rows = read_rows(out / "summary_single.csv")
    for r in rows:
        r["fail_threshold"] = args.fail_threshold
    aggregate(rows, ["Re", "strategy", "n_sensors", "noise"], out / "summary_sparsity.csv",
              "Track A - reconstruction error vs sparsity and noise")
    aggregate(rows, ["strategy", "n_sensors", "noise"], out / "summary_overall.csv")
    plot_sparsity(rows, out / "sparsity_curves.png")
    print(f"\nsparsity curves -> {out / 'sparsity_curves.png'}")


# ======================================================================================
# CLI
# ======================================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="run the Track A OpenFOAM cases and write sensor sets",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_generate_args(g)

    t = sub.add_parser("train", help="PINN reconstruction sweep over sparsity / noise / placement",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_args(t, n_sensors=(25, 100, 500), noise=(0.0, 0.05), families=False, multi_sensor_axes=True)
    t.add_argument("--re", type=float, nargs="*", help="only these Reynolds numbers (default: all)")
    t.add_argument("--cases", nargs="*", help="explicit case names, e.g. cavity_Re1000")
    t.add_argument("--generate", action="store_true", help="generate the dataset first if it is missing")
    t.add_argument("--foam-prefix", default=os.environ.get("FOAM_PREFIX", ""),
                   help="OpenFOAM prefix used by --generate (default: $FOAM_PREFIX)")
    t.add_argument("--cfd-jobs", type=int, help="parallel OpenFOAM cases used by --generate")

    args = ap.parse_args()
    if args.cmd == "generate":
        ds = generate_dataset(args.data_dir, args.foam_prefix, args.jobs, args.density_scale, args.iter_scale,
                              args.lid, args.only, args.overwrite, args.clean_cases)
        print(f"Track A dataset ready: {ds}")
    else:
        train(args)


if __name__ == "__main__":
    main()