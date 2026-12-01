#!/usr/bin/env python3
"""
pick_mitigation.py - turn the Track B mitigation results into pinn_trackb.py settings.

Reads results/trackB_mitigated/mitigation_report.csv, picks the intervention set that helped most
(median improvement beyond its budget-only control when a control was run, otherwise median
improvement), and prints the pinn_trackb.py flags that reproduce it on top of the baseline
settings. Track B trains one network per geometry, so "the mitigated network" is this training
recipe applied to each new geometry.

    python pick_mitigation.py                  # print the flags, e.g. --w-pde 10.0 --batch 8192
    python pick_mitigation.py --explain        # also show the ranking
    python pick_mitigation.py --apply fourier  # skip the ranking, use these interventions
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mitigate_trackb import INTERVENTIONS, baseline_args  # noqa: E402

FLAG = {"w_pde": "--w-pde", "w_bc": "--w-bc", "w_data": "--w-data", "batch": "--batch", "iters": "--iters",
        "lbfgs": "--lbfgs", "fourier": "--fourier", "formulation": "--formulation", "adaptive": "--adaptive",
        "rar": "--rar", "ntk": "--ntk", "bnd_refine": "--bnd-refine", "near_wall_alpha": "--near-wall-alpha"}
SAME_BUDGET = "@same_budget"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--family", default="airfoils")
    p.add_argument("--apply", nargs="+", choices=list(INTERVENTIONS))
    p.add_argument("--min-gain", type=float, default=0.0, help="ignore fixes that improve less than this")
    p.add_argument("--explain", action="store_true")
    a = p.parse_args()
    say = (lambda *m: print(*m, file=sys.stderr)) if a.explain else (lambda *m: None)

    rep = Path(a.results) / "trackB_mitigated" / "mitigation_report.csv"
    rows = list(csv.DictReader(open(rep))) if rep.exists() else []
    rows = [r for r in rows if r.get("dataset", a.family) == a.family]
    same_budget = False
    if a.apply:
        best = a.apply
    else:
        if not rows:
            raise SystemExit(f"no reruns in {rep} - run mitigate_trackb.py first (or pass --apply)")
        score = {}
        for r in rows:
            v = r.get("improvement_vs_control") or r.get("improvement")
            if v not in (None, "", "None"):
                score.setdefault(r["interventions"], []).append(float(v))
        ranked = sorted(((float(np.median(v)), k, len(v)) for k, v in score.items()), reverse=True)
        for m, k, n in ranked:
            say(f"  {k:24s} median gain {m:+.1%} over {n} runs")
        if not ranked or ranked[0][0] <= a.min_gain:
            raise SystemExit("no intervention improved on the baseline - keep the baseline settings")
        same_budget = SAME_BUDGET in ranked[0][1]
        best = ranked[0][1].replace(SAME_BUDGET, "").split("+")
    say(f"chosen: {'+'.join(best)}")

    # baseline settings of an existing run of this family, then the interventions on top
    runs = sorted((Path(a.results) / "trackB_geometry" / a.family).glob("*/metrics.json"))
    if not runs:
        raise SystemExit(f"no baseline runs under {Path(a.results) / 'trackB_geometry' / a.family}")
    base, _ = baseline_args(runs[0].parent)
    changes = {}
    for name in best:
        changes.update(INTERVENTIONS[name](argparse.Namespace(**{**vars(base), **changes})))
    flags = [f"--iters {base.iters}", f"--lbfgs {base.lbfgs}"]      # keep the baseline budget...
    if same_budget:                                                   # the winner ran at the baseline budget
        changes = {k: v for k, v in changes.items() if k not in ("iters", "lbfgs", "batch")}
    for k, v in changes.items():                                       # ...unless a fix changes it
        flags = [f for f in flags if not f.startswith(FLAG[k] + " ")]
        if v is False:
            continue
        flags.append(FLAG[k] if v is True else f"{FLAG[k]} {v}")
    say(f"changes vs baseline: {changes}")
    print(" ".join(flags))


if __name__ == "__main__":
    main()