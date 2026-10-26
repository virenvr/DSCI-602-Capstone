#!/usr/bin/env python3
"""
mitigate_trackb.py - diagnose failure modes of finished pinn_trackb.py runs, apply targeted
mitigations, and rerun the flow reconstruction to measure whether each fix worked.

Pipeline (per baseline run in results/trackB_geometry/<dataset>/<run>/)
  1. diagnose_run()   reads only what the baseline saved - history.csv, metrics.json, prediction.npz -
                      plus the CFD field and sensor metadata, and flags failure modes:

      failure mode              evidence (thresholds in THRESHOLDS below)                     intervention
      ------------------------  ------------------------------------------------------------  ----------------------------------------
      gradient_imbalance        mean |dL/dθ| of the loss terms differ by > 20x at the end      adaptive loss weights (--adaptive)
      boundary_underfit         final BC loss > 5x the data and PDE losses                     w_bc x10 + adaptive weights
      sharp_feature_underfit    >= 50% of the squared error sits in the 10% of cells with      Fourier features (sigma 2) + 1.5x iterations
                                the highest CFD vorticity (spectral bias: wakes, shear layers)
      physics_underweighted     error away from sensors >= 3x the error at the sensors         w_pde x10 + 2x collocation batch
                                (fits the data, not the flow)
      noise_overfit             noisy sensors fitted to < 50% of the noise variance            w_data x0.1
      mass_conservation         divergence of the prediction >= 5x the CFD's discrete          stream-function formulation (exact
                                divergence and >= 5% of |grad U|                               continuity)
      undertrained              |U| error still fell > 10% over the last quarter of Adam       2x Adam iterations + 2x L-BFGS
      stagnation                error > threshold but < 2% change over the last quarter,       Fourier features + 2x L-BFGS
                                and no more specific mode found
      lid_corner_singularity    >= 30% of the squared error within 5% of the lid corners       (none in training - note only: regenerate
                                (cavities)                                                     the dataset with --lid regularized)

  2. mitigate()       reruns pinn_core.reconstruct_case with the baseline's own settings (same case,
                      sensors, noise, seed, network) and ONLY the intervention changed - a controlled
                      before/after comparison - then re-diagnoses the new run.

Modes
  targeted (default)  one rerun per baseline with all diagnosed interventions combined
  single              one rerun per diagnosed intervention (ablation: which fix helps on its own)
  --apply NAME ...    force named interventions regardless of the diagnosis (controlled experiments)
  --compare [M ...]   head-to-head: rerun every selected baseline once per method, each on its own, and
                      rank them (method_ranking.csv, method_comparison.csv/.png). Default methods:
                        rar       residual-adaptive refinement (RAR-D sampling + new points at the worst
                                  residuals, refreshed every --rar-every iterations)
                        ntk       NTK-trace loss weights (Wang, Yu & Perdikaris 2022)
                        boundary  improved boundary sampling: denser boundary points + near-wall collocation
                        fourier   Fourier input features (sigma 2, and 1.5x iterations)
                      --same-budget gives every method the baseline's exact training budget
  --diagnose-only     write the diagnosis table and stop (no training - fine on a login node)
  --control           for interventions that also add training budget (more iterations / L-BFGS /
                      batch), rerun with ONLY that extra budget too, and report the improvement beyond
                      it - separates "the fix worked" from "it trained longer"

Outputs (results/trackB_mitigated/)
  diagnosis.csv                one row per baseline run: errors, evidence values, failure modes
  <dataset>/<tag>/<run>/       the mitigated reconstruction (same files as pinn_trackb runs)
  mitigation_report.csv        baseline vs mitigated error per rerun, interventions, modes before/after
  summary_by_intervention.csv  per intervention: runs, median improvement, fix rate (failed -> ok)
  before_after.png             baseline vs mitigated |U| error per rerun
  method_ranking.csv           (--compare) per method: median improvement, better/worse counts, wins, mean rank
  method_comparison.csv        (--compare) every baseline run x every method, and the best method per run
  method_comparison.png        (--compare) improvement box plot per method + error per case

Examples
  python mitigate_trackb.py --diagnose-only
  python mitigate_trackb.py --family airfoils --max-runs 5
  python mitigate_trackb.py --mode single --cases afl_000
  python mitigate_trackb.py --apply fourier adaptive --all --family steps
  python mitigate_trackb.py --compare --same-budget --control --family airfoils --cases afl_000 afl_003
The thresholds are heuristics chosen to flag clear cases; tune them in THRESHOLDS for your study.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinn_core import all_rows, append_summary, apply_shard, reconstruct_case, setup, summary_variants  # noqa: E402

BASE_TRACK = "trackB_geometry"
OUT_TRACK = "trackB_mitigated"

THRESHOLDS = {
    "grad_ratio": 20.0,          # gradient_imbalance: max/min mean |grad| across loss terms
    "bc_dominance": 5.0,         # boundary_underfit: L_bc / max(L_data, L_pde)
    "vort_top_frac": 0.10,       # sharp_feature_underfit: share of cells with highest |vorticity|...
    "vort_err_share": 0.50,      # ...that hold at least this share of the squared |U| error
    "unseen_over_seen": 3.0,     # physics_underweighted: unseen-cell error / sensor-cell error
    "noise_fit_floor": 0.5,      # noise_overfit: L_data < this x noise variance
    "div_over_cfd": 5.0,         # mass_conservation: rms(div pred) / rms(div CFD)...
    "div_over_grad": 0.05,       # ...and rms(div pred) / rms(|grad U| pred)
    "late_improvement": 0.10,    # undertrained: relative error drop over the last quarter of Adam
    "plateau": 0.02,             # stagnation: relative change over the last quarter below this
    "corner_err_share": 0.30,    # lid_corner_singularity: share of squared error near lid corners
    "corner_radius": 0.05,       # ...within this fraction of the cavity width
}

# intervention name -> how it changes the baseline arguments
INTERVENTIONS = {
    "adaptive": lambda a: {"adaptive": True},
    "bc_weight": lambda a: {"w_bc": a.w_bc * 10, "adaptive": True},
    "fourier": lambda a: {"fourier": a.fourier or 2.0, "iters": int(a.iters * 1.5)},
    "pde_weight": lambda a: {"w_pde": a.w_pde * 10, "batch": a.batch * 2},
    "data_weight": lambda a: {"w_data": a.w_data * 0.1},
    "streamfunction": lambda a: {"formulation": "streamfunction"},
    "longer": lambda a: {"iters": a.iters * 2, "lbfgs": max(a.lbfgs * 2, 500)},
    "plateau_escape": lambda a: {"fourier": a.fourier or 2.0, "lbfgs": max(a.lbfgs * 2, 500)},
    # methods for the head-to-head comparison (--compare); none changes the training budget except
    # fourier's 1.5x iterations, which --same-budget removes
    "rar": lambda a: {"rar": True},                                        # residual-adaptive refinement
    "ntk": lambda a: {"ntk": True, "adaptive": False},                     # NTK-trace loss weights
    "boundary": lambda a: {"bnd_refine": 1, "near_wall_alpha": 10.0},      # denser boundary + near-wall points
}
COMPARE_DEFAULT = ["rar", "ntk", "boundary", "fourier"]
MODE_TO_INTERVENTION = {
    "gradient_imbalance": "adaptive",
    "boundary_underfit": "bc_weight",
    "sharp_feature_underfit": "fourier",
    "physics_underweighted": "pde_weight",
    "noise_overfit": "data_weight",
    "mass_conservation": "streamfunction",
    "undertrained": "longer",
    "stagnation": "plateau_escape",
    "lid_corner_singularity": None,      # not fixable by training settings
}

# ======================================================================================
# Helpers
# ======================================================================================


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def ls_gradients(x, y, fields, k=9):
    """Least-squares gradients of cell-centre fields from the k nearest neighbours.
    Works on any 2D point cloud (blockMesh or snapped meshes). Returns {name: (N, 2)}."""
    from scipy.spatial import cKDTree
    P = np.c_[x, y]
    _, nb = cKDTree(P).query(P, k=k)
    d = P[nb[:, 1:]] - P[:, None, :]                                   # (N, k-1, 2)
    AtA = np.einsum("nki,nkj->nij", d, d) + 1e-14 * np.eye(2)
    inv = np.linalg.inv(AtA)
    out = {}
    for name, f in fields.items():
        df = f[nb[:, 1:]] - f[:, None]
        out[name] = np.einsum("nij,nj->ni", inv, np.einsum("nki,nk->ni", d, df))
    return out


def read_history(run_dir):
    with open(Path(run_dir) / "history.csv") as f:
        rows = list(csv.DictReader(f))
    adam = []
    for r in rows:
        if r.get("phase") == "lbfgs" or not r.get("L_pde"):
            continue
        adam.append({k: float(v) for k, v in r.items() if v not in ("", None) and k != "phase"
                     and _is_number(v)})
    return adam


def _is_number(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def resolve_dataset(info, results_root, data_dir):
    ds = Path(info.get("dataset") or info["args"]["dataset"])
    if (ds / "manifest.json").exists():
        return ds
    alt = Path(data_dir) / BASE_TRACK / ds.name          # dataset moved since training
    if (alt / "manifest.json").exists():
        return alt
    raise FileNotFoundError(f"dataset {ds} not found (also tried {alt}); pass --data-dir")


# ======================================================================================
# Diagnosis
# ======================================================================================


def diagnose_run(run_dir, data_dir="data", fail_threshold=None):
    """Return a dict with the evidence values and the list of failure modes for one run."""
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "metrics.json").read_text())
    ds = resolve_dataset(info, run_dir, data_dir)
    case = info["case"]
    thr = fail_threshold if fail_threshold is not None else float(info["args"].get("fail_threshold", 0.1))
    cfd = np.load(ds / "fields" / f"{case}.npz")
    pred = np.load(run_dir / "prediction.npz")
    x, y = cfd["x"], cfd["y"]
    uc, vc = cfd["u"], cfd["v"]
    up, vp = pred["u"], pred["v"]
    Uc, Up = np.hypot(uc, vc), np.hypot(up, vp)
    err2 = (Up - Uc) ** 2
    hist = read_history(run_dir)
    last = hist[-1]
    ev = {"run": info["run"], "dataset": ds.name, "case": case, "subtype": info.get("tags", {}).get("subtype"),
          "n_sensors": info["n_sensors"], "noise": info["noise"], "rel_l2_Umag": info["rel_l2_Umag"],
          "failed": info["rel_l2_Umag"] > thr}
    modes = []

    # 1. gradient imbalance between loss terms
    g = {k: last.get(f"gmean_{k}") for k in ("data", "bc", "pde")}
    g = {k: v for k, v in g.items() if v and v > 0}
    if len(g) >= 2:
        ev["grad_ratio"] = max(g.values()) / min(g.values())
        if ev["grad_ratio"] > THRESHOLDS["grad_ratio"]:
            modes.append("gradient_imbalance")

    # 2. boundary conditions not learned
    L = {k: last.get(f"L_{k}", 0.0) for k in ("data", "bc", "pde")}
    ev["bc_dominance"] = L["bc"] / max(L["data"], L["pde"], 1e-30)
    if ev["bc_dominance"] > THRESHOLDS["bc_dominance"]:
        modes.append("boundary_underfit")

    # gradients for vorticity / divergence (needs scipy)
    try:
        G = ls_gradients(x, y, {"uc": uc, "vc": vc, "up": up, "vp": vp})
        vort = G["vc"][:, 0] - G["uc"][:, 1]
        k = max(1, int(THRESHOLDS["vort_top_frac"] * len(x)))
        top = np.argsort(-np.abs(vort))[:k]
        ev["vort_err_share"] = float(err2[top].sum() / max(err2.sum(), 1e-30))
        if ev["failed"] and ev["vort_err_share"] >= THRESHOLDS["vort_err_share"]:
            modes.append("sharp_feature_underfit")
        div_p = G["up"][:, 0] + G["vp"][:, 1]
        div_c = G["uc"][:, 0] + G["vc"][:, 1]
        gradmag = np.sqrt((G["up"] ** 2).sum(1) + (G["vp"] ** 2).sum(1))
        rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
        ev["div_over_cfd"] = rms(div_p) / max(rms(div_c), 1e-12)
        ev["div_over_grad"] = rms(div_p) / max(rms(gradmag), 1e-12)
        if (ev["div_over_cfd"] >= THRESHOLDS["div_over_cfd"] and ev["div_over_grad"] >= THRESHOLDS["div_over_grad"]
                and info.get("formulation") == "primitive"):
            modes.append("mass_conservation")
    except ImportError:
        ev["note"] = "scipy missing - vorticity / divergence checks skipped"

    # 3. physics under-weighted: good at sensors, poor elsewhere
    sidx = pred["sensor_idx"] if "sensor_idx" in pred.files else None
    if sidx is not None and len(sidx):
        seen = rel(Up[sidx], Uc[sidx])
        ev["unseen_over_seen"] = info.get("rel_l2_Umag_unseen", info["rel_l2_Umag"]) / max(seen, 1e-12)
        if ev["failed"] and ev["unseen_over_seen"] >= THRESHOLDS["unseen_over_seen"]:
            modes.append("physics_underweighted")

    # 4. fitting the noise
    if info["noise"] > 0:
        sens = ds / "sensors" / f"{case}.npz"
        if sens.exists():
            sig = json.loads(np.load(sens)["meta"].item())["noise_sigma"].get(f"{info['noise']:.2f}")
            if sig:
                floor = sig["u"] ** 2 + sig["v"] ** 2
                ev["data_loss_over_noise"] = L["data"] / max(floor, 1e-30)
                if ev["data_loss_over_noise"] < THRESHOLDS["noise_fit_floor"]:
                    modes.append("noise_overfit")

    # 5. training length: still improving vs plateaued
    errs = [(h["iter"], h["err_Umag"]) for h in hist if "err_Umag" in h]
    if len(errs) >= 4:
        it = np.array([e[0] for e in errs])
        er = np.array([e[1] for e in errs])
        q = er[np.argmin(np.abs(it - 0.75 * it.max()))]
        ev["late_improvement"] = float((q - er[-1]) / max(q, 1e-12))
        if ev["failed"] and ev["late_improvement"] > THRESHOLDS["late_improvement"]:
            modes.append("undertrained")
        elif ev["failed"] and abs(ev["late_improvement"]) < THRESHOLDS["plateau"] and not modes:
            modes.append("stagnation")

    # 6. lid-corner singularity (cavities)
    meta = json.loads(cfd["meta"].item())
    if meta["geometry"]["kind"] == "cavity":
        xs, ys = meta["geometry"]["xs"], meta["geometry"]["ys"]
        W = xs[-1] - xs[0]
        r = THRESHOLDS["corner_radius"] * W
        near = (np.hypot(x - xs[0], y - ys[-1]) < r) | (np.hypot(x - xs[-1], y - ys[-1]) < r)
        ev["corner_err_share"] = float(err2[near].sum() / max(err2.sum(), 1e-30))
        if ev["corner_err_share"] >= THRESHOLDS["corner_err_share"]:
            modes.append("lid_corner_singularity")

    if ev["failed"] and not [m for m in modes if MODE_TO_INTERVENTION.get(m)]:
        modes.append("undertrained")          # failed but nothing specific: train longer
    ev["modes"] = modes
    return ev


# ======================================================================================
# Mitigation
# ======================================================================================


def baseline_args(run_dir):
    info = json.loads((Path(run_dir) / "metrics.json").read_text())
    a = argparse.Namespace(**info["args"])
    a.strategy, a.seed, a.formulation = info["strategy"], int(info["seed"]), info["formulation"]
    a.snapshot_every, a.animate = 0, False
    return a, info


BUDGET_KEYS = ("iters", "lbfgs", "batch")


def intervention_changes(run_dir, interventions):
    """Argument changes the named interventions make to this baseline (applied in order)."""
    a, _ = baseline_args(run_dir)
    changes = {}
    for name in interventions:
        changes.update(INTERVENTIONS[name](argparse.Namespace(**{**vars(a), **changes})))
    return changes


def run_with_changes(run_dir, changes, tag, device, out_root, data_dir="data", animate=False):
    """Rerun the baseline's reconstruction (same case, sensors, noise, seed, network) with only
    `changes` applied. Returns (summary row, new run folder)."""
    a, info = baseline_args(run_dir)
    for k, v in changes.items():
        setattr(a, k, v)
    if animate:
        a.animate, a.snapshot_every = True, max(1, a.iters // 80)
    ds = resolve_dataset(info, run_dir, data_dir)
    root = Path(out_root) / ds.name / tag
    row = reconstruct_case(ds, info["case"], a, device, root, int(info["n_sensors"]), float(info["noise"]))
    return row, root / row["run"]


def mitigate(run_dir, interventions, device, out_root, data_dir="data", animate=False, same_budget=False):
    """Rerun the baseline's reconstruction with only the given interventions changed.
    same_budget: drop any extra iterations / L-BFGS / batch the interventions would add, so methods
    compete on the baseline's training budget. Returns (summary row, new run folder, changes)."""
    changes = intervention_changes(run_dir, interventions)
    tag = "+".join(interventions) or "rerun"
    if same_budget:
        changes = {k: v for k, v in changes.items() if k not in BUDGET_KEYS}
        tag += SAME_BUDGET_TAG
    row, new_dir = run_with_changes(run_dir, changes, tag, device, out_root, data_dir, animate)
    return row, new_dir, changes


SAME_BUDGET_TAG = "@same_budget"


def budget_control(run_dir, changes, device, out_root, data_dir="data"):
    """Rerun with only the training-budget part of `changes` (iterations, L-BFGS, batch), to separate
    'the fix worked' from 'it trained longer'. Returns the control's |U| error, or None if the
    intervention changes no budget (or changes nothing else, so it is its own control)."""
    budget = {k: v for k, v in changes.items() if k in BUDGET_KEYS}
    if not budget or len(budget) == len(changes):
        return None
    tag = "control_" + "_".join(f"{k}{v}" for k, v in sorted(budget.items()))
    ctrl_dir = Path(out_root) / Path(run_dir).parent.name / tag / Path(run_dir).name
    if (ctrl_dir / "metrics.json").exists():   # shared by interventions with the same budget
        return float(json.loads((ctrl_dir / "metrics.json").read_text())["rel_l2_Umag"])
    row, _ = run_with_changes(run_dir, budget, tag, device, out_root, data_dir)
    return float(row["rel_l2_Umag"])


# ======================================================================================
# Reporting
# ======================================================================================


def _parse(v):
    if v in ("", None):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def load_log(out):
    """All reruns logged so far (latest per baseline run + interventions), values parsed."""
    latest = {}
    for f in summary_variants(Path(out) / "mitigation_log.csv"):   # + shard files, oldest first
        with open(f) as fh:
            for r in csv.DictReader(fh):
                latest[(r["baseline_run"], r["interventions"])] = {k: _parse(v) for k, v in r.items()}
    return list(latest.values())


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = Path(path).with_name(f".{Path(path).name}.{os.getpid()}.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def summarise(report, out):
    by = {}
    for r in report:
        for name in r["interventions"].split("+"):
            by.setdefault(name, []).append(r)
    rows = []
    for name, rs in sorted(by.items()):
        imp = np.array([r["improvement"] for r in rs])
        fixable = [r for r in rs if r["baseline_failed"]]
        vc = [r["improvement_vs_control"] for r in rs if r.get("improvement_vs_control") is not None]
        rows.append({"intervention": name, "n_runs": len(rs), "median_improvement": float(np.median(imp)),
                     "median_improvement_vs_control": float(np.median(vc)) if vc else None,
                     "mean_improvement": float(np.mean(imp)), "worse_count": int((imp < 0).sum()),
                     "fix_rate": (sum(not r["mitigated_failed"] for r in fixable) / len(fixable)) if fixable else None})
    write_csv(out / "summary_by_intervention.csv", rows)
    print("\nPer intervention (improvement = relative drop in |U| error; fix = failed -> ok):")
    for r in rows:
        fr = "n/a" if r["fix_rate"] is None else f"{r['fix_rate']:.0%}"
        vc = r["median_improvement_vs_control"]
        print(f"  {r['intervention']:16s} runs {r['n_runs']:3d}   median improvement {r['median_improvement']:+.0%}"
              + ("" if vc is None else f" (beyond budget-only control {vc:+.0%})")
              + f"   fixed {fr}   worse in {r['worse_count']}")


def plot_before_after(report, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not report:
        return
    fig, ax = plt.subplots(figsize=(6, 5.5))
    datasets = sorted({r["dataset"] for r in report})
    for i, d in enumerate(datasets):
        rs = [r for r in report if r["dataset"] == d]
        ax.loglog([r["baseline_rel_l2_Umag"] for r in rs], [r["mitigated_rel_l2_Umag"] for r in rs], "o",
                  color=plt.cm.tab10(i), label=d, alpha=0.8)
    vals = [r["baseline_rel_l2_Umag"] for r in report] + [r["mitigated_rel_l2_Umag"] for r in report]
    lo, hi = min(vals) * 0.7, max(vals) * 1.4
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="no change")
    thr = report[0]["fail_threshold"]
    ax.axhline(thr, color="crimson", lw=0.8, ls=":")
    ax.axvline(thr, color="crimson", lw=0.8, ls=":")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("baseline |U| rel. L2 error")
    ax.set_ylabel("mitigated |U| rel. L2 error")
    ax.set_title("Mitigation effect (below the diagonal = better)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_comparison(out, methods):
    """Head-to-head table for --compare: every baseline run x every method, best method per run, and a
    ranking (median improvement, wins, mean rank). Uses every logged rerun of these methods."""
    report = [r for r in load_log(out) if r["interventions"] in methods]
    if not report:
        return
    by_run = {}
    for r in report:
        by_run.setdefault(r["baseline_run"], {})[r["interventions"]] = r
    table, ranks, wins = [], {m: [] for m in methods}, {m: 0 for m in methods}
    for run, ms in sorted(by_run.items()):
        any_r = next(iter(ms.values()))
        row = {"baseline_run": run, "case": any_r["case"], "dataset": any_r["dataset"],
               "baseline_rel_l2_Umag": any_r["baseline_rel_l2_Umag"]}
        errs = {m: ms[m]["mitigated_rel_l2_Umag"] for m in methods if m in ms}
        for m in methods:
            row[f"{m}_rel_l2_Umag"] = errs.get(m)
            row[f"{m}_improvement"] = ms[m]["improvement"] if m in ms else None
            if m in ms and ms[m].get("improvement_vs_control") is not None:
                row[f"{m}_vs_control"] = ms[m]["improvement_vs_control"]
        if len(errs) == len(methods):            # rank only runs where every method finished
            order = sorted(errs, key=errs.get)
            for k, m in enumerate(order, 1):
                ranks[m].append(k)
            wins[order[0]] += 1
            row["best"] = order[0]
            row["best_beats_baseline"] = errs[order[0]] < any_r["baseline_rel_l2_Umag"]
        table.append(row)
    write_csv(out / "method_comparison.csv", table)
    rank_rows = []
    for m in methods:
        rs = [r for r in report if r["interventions"] == m]
        imp = np.array([r["improvement"] for r in rs]) if rs else np.array([np.nan])
        vc = [r["improvement_vs_control"] for r in rs if r.get("improvement_vs_control") is not None]
        rank_rows.append({"method": m, "n_runs": len(rs), "median_improvement": float(np.nanmedian(imp)),
                          "mean_improvement": float(np.nanmean(imp)), "better_than_baseline": int((imp > 0).sum()),
                          "worse_than_baseline": int((imp < 0).sum()), "wins": wins[m],
                          "mean_rank": float(np.mean(ranks[m])) if ranks[m] else None,
                          "median_improvement_vs_control": float(np.median(vc)) if vc else None,
                          "median_rel_l2_Umag": float(np.median([r["mitigated_rel_l2_Umag"] for r in rs])) if rs else None})
    rank_rows.sort(key=lambda r: (r["mean_rank"] is None, r["mean_rank"] or 0, -r["median_improvement"]))
    write_csv(out / "method_ranking.csv", rank_rows)
    n_full = sum(1 for r in table if "best" in r)
    print(f"\nMethod comparison ({n_full} runs with every method finished; improvement = drop in |U| error vs baseline):")
    print(f"  {'method':26s} {'runs':>4s} {'median impr.':>12s} {'better':>6s} {'worse':>5s} {'wins':>4s} {'mean rank':>9s}")
    for r in rank_rows:
        mr = "-" if r["mean_rank"] is None else f"{r['mean_rank']:.2f}"
        print(f"  {r['method']:26s} {r['n_runs']:4d} {r['median_improvement']:+12.0%} {r['better_than_baseline']:6d} "
              f"{r['worse_than_baseline']:5d} {r['wins']:4d} {mr:>9s}")
    print(f"-> {out / 'method_ranking.csv'}\n-> {out / 'method_comparison.csv'}")
    plot_comparison(table, methods, out / "method_comparison.png")


def plot_comparison(table, methods, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    imp = [[r[f"{m}_improvement"] * 100 for r in table if r.get(f"{m}_improvement") is not None] for m in methods]
    if not any(imp):
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 2]})
    a1.boxplot([x if x else [np.nan] for x in imp], showmeans=True)
    a1.set_xticks(range(1, len(methods) + 1), [m.replace(SAME_BUDGET_TAG, "*") for m in methods], rotation=20)
    a1.axhline(0, color="k", lw=0.8)
    a1.set_ylabel("improvement over baseline (%)")
    a1.set_title("Per method (above 0 = better)", fontsize=10)
    a1.grid(alpha=0.3, axis="y")
    runs = [r["case"] for r in table]
    x = np.arange(len(runs))
    w = 0.8 / (len(methods) + 1)
    a2.bar(x - 0.4 + w / 2, [r["baseline_rel_l2_Umag"] for r in table], w, color="0.6", label="baseline")
    for k, m in enumerate(methods, 1):
        a2.bar(x - 0.4 + w / 2 + k * w, [r.get(f"{m}_rel_l2_Umag") or np.nan for r in table], w,
               label=m.replace(SAME_BUDGET_TAG, "*"), color=plt.cm.tab10(k - 1))
    a2.set_xticks(x, runs, rotation=60, fontsize=7)
    a2.set_yscale("log")
    a2.set_ylabel("|U| rel. L2 error")
    a2.set_title("Per case (lower = better)" + ("   * = same training budget as the baseline"
                                                if any(SAME_BUDGET_TAG in m for m in methods) else ""), fontsize=10)
    a2.legend(fontsize=7, ncol=len(methods) + 1)
    a2.grid(alpha=0.3, axis="y", which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(out):
    """Rebuild mitigation_report.csv, the per-intervention summary and the plot from every logged rerun."""
    report = load_log(out)
    if not report:
        return
    write_csv(out / "mitigation_report.csv", report)
    summarise(report, out)
    plot_before_after(report, out / "before_after.png")
    print(f"\nreport ({len(report)} reruns so far) -> {out / 'mitigation_report.csv'}"
          f"\nplot   -> {out / 'before_after.png'}")


# ======================================================================================
# CLI
# ======================================================================================


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results", default="results", help="results root used by pinn_trackb.py")
    p.add_argument("--data-dir", default="data", help="data root (only needed if the datasets moved)")
    p.add_argument("--family", nargs="*", help="only these datasets (e.g. airfoils steps)")
    p.add_argument("--cases", nargs="*", help="only these cases (e.g. afl_000)")
    p.add_argument("--n-sensors", type=int, nargs="+", help="only baseline runs with these sensor counts")
    p.add_argument("--noise", type=float, nargs="+", help="only baseline runs with these noise levels")
    p.add_argument("--redo", action="store_true", help="repeat reruns already in mitigation_log.csv")
    p.add_argument("--shard", help="K/N: do only every N-th planned rerun starting at K (Slurm arrays)")
    p.add_argument("--all", action="store_true", help="include baseline runs that did not fail")
    p.add_argument("--max-runs", type=int, help="at most this many baseline runs")
    p.add_argument("--mode", choices=["targeted", "single"], default="targeted",
                   help="targeted: all diagnosed fixes in one rerun; single: one rerun per fix (ablation)")
    p.add_argument("--apply", nargs="+", choices=list(INTERVENTIONS),
                   help="force these interventions instead of the diagnosed ones")
    p.add_argument("--compare", nargs="*", choices=list(INTERVENTIONS), metavar="METHOD",
                   help="head-to-head comparison: rerun EVERY selected baseline run once per method (each on "
                        f"its own) and rank them; no names = {' '.join(COMPARE_DEFAULT)}")
    p.add_argument("--same-budget", action="store_true",
                   help="with --compare: strip extra iterations / L-BFGS / batch from every method (e.g. "
                        "fourier's 1.5x iterations) so all methods train exactly as long as the baseline")
    p.add_argument("--diagnose-only", action="store_true", help="write diagnosis.csv and stop")
    p.add_argument("--dry-run", action="store_true", help="show the planned reruns and stop")
    p.add_argument("--fail-threshold", type=float, help="override the baseline's failure threshold")
    p.add_argument("--control", action="store_true",
                   help="also rerun with only the extra training budget of each intervention, and report "
                        "the improvement beyond that control")
    p.add_argument("--animate", action="store_true", help="training movie for each mitigated run")
    p.add_argument("--device", default="auto")
    p.add_argument("--double", action="store_true")
    args = p.parse_args()

    base_root = Path(args.results) / BASE_TRACK
    out = Path(args.results) / OUT_TRACK
    rows = all_rows(base_root, "summary_single.csv")
    if not rows:
        raise SystemExit(f"no pinn_trackb.py results under {base_root}")
    runs = []
    for r in rows:
        d = base_root / r["dataset"] / r["run"]
        if not (d / "prediction.npz").exists():
            continue
        if args.family and r["dataset"] not in args.family:
            continue
        if args.cases and r["case"] not in args.cases:
            continue
        if args.n_sensors and int(float(r["n_sensors"])) not in args.n_sensors:
            continue
        if args.noise and float(r["noise"]) not in args.noise:
            continue
        runs.append(d)

    print(f"diagnosing {len(runs)} baseline runs ...")
    diag = []
    for d in runs:
        try:
            diag.append(diagnose_run(d, args.data_dir, args.fail_threshold))
        except Exception as e:  # keep going; report the problem
            print(f"  {d.name}: diagnosis failed - {e}")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "diagnosis.csv", [{**e, "modes": ";".join(e["modes"])} for e in diag])
    counts = {}
    for e in diag:
        for m in e["modes"]:
            counts[m] = counts.get(m, 0) + 1
    n_failed = sum(e["failed"] for e in diag)
    print(f"{n_failed} of {len(diag)} runs failed. Failure modes found:")
    for m, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        fix = MODE_TO_INTERVENTION.get(m)
        print(f"  {m:24s} {c:4d}   -> {fix or 'no training fix (see docstring)'}")
    print(f"diagnosis -> {out / 'diagnosis.csv'}")
    if args.diagnose_only:
        return

    compare = None if args.compare is None else (args.compare or COMPARE_DEFAULT)
    tag_of = lambda g: "+".join(g) + (SAME_BUDGET_TAG if args.same_budget else "")  # noqa: E731
    plan = []
    for e in diag:
        if compare:                                   # every run, one rerun per method
            plan += [(e, [m]) for m in compare]
            continue
        if not (e["failed"] or args.all):
            continue
        fixes = args.apply or list(dict.fromkeys(MODE_TO_INTERVENTION[m] for m in e["modes"]
                                                 if MODE_TO_INTERVENTION.get(m)))
        if not fixes:
            continue
        groups = [fixes] if (args.mode == "targeted" or args.apply) else [[f] for f in fixes]
        plan += [(e, g) for g in groups]
    plan = plan[:args.max_runs] if args.max_runs else plan
    # shard BEFORE dropping finished reruns, so parallel tasks that start at different times still
    # split the same list (no rerun done twice or skipped)
    plan = apply_shard(plan, args.shard)
    done = {(r["baseline_run"], r["interventions"]) for r in load_log(out)} if not args.redo else set()
    n_before = len(plan)
    plan = [x for x in plan if (x[0]["run"], tag_of(x[1])) not in done]
    if n_before - len(plan):
        print(f"skipping {n_before - len(plan)} reruns already in mitigation_log.csv (use --redo to repeat them)")
    print(f"\n{len(plan)} mitigation reruns planned")
    for e, g in plan:
        print(f"  {e['run']:48s} {tag_of(g)}")
    if args.dry_run:
        return
    if not plan:
        write_report(out)            # nothing to rerun: refresh the report from the logs
        if compare:
            write_comparison(out, [tag_of([m]) for m in compare])
        return

    device = setup(argparse.Namespace(animate=False, snapshot_every=0, iters=1, double=args.double,
                                      device=args.device))
    report = []
    for e, g in plan:
        run_dir = base_root / e["dataset"] / e["run"]
        row, new_dir, changes = mitigate(run_dir, g, device, out, args.data_dir, args.animate, args.same_budget)
        after = diagnose_run(new_dir, args.data_dir, args.fail_threshold)
        thr = args.fail_threshold or float(json.loads((run_dir / "metrics.json").read_text())["args"]
                                           .get("fail_threshold", 0.1))
        b, m = float(e["rel_l2_Umag"]), float(row["rel_l2_Umag"])
        ctrl = budget_control(run_dir, changes, device, out, args.data_dir) if args.control else None
        rec = {"baseline_run": e["run"], "dataset": e["dataset"], "case": e["case"], "subtype": e["subtype"],
               "n_sensors": e["n_sensors"], "noise": e["noise"], "interventions": tag_of(g),
               "changes": json.dumps(changes), "modes_before": ";".join(e["modes"]),
               "modes_after": ";".join(after["modes"]), "baseline_rel_l2_Umag": b, "mitigated_rel_l2_Umag": m,
               "improvement": (b - m) / max(b, 1e-12), "baseline_failed": b > thr, "mitigated_failed": m > thr,
               "control_rel_l2_Umag": ctrl,
               "improvement_vs_control": None if ctrl is None else (ctrl - m) / max(ctrl, 1e-12),
               "fail_threshold": thr, "mitigated_run_dir": str(new_dir)}
        report.append(rec)
        append_summary(out / "mitigation_log.csv", rec)
        print(f"  {e['run']} [{rec['interventions']}]: {b:.3e} -> {m:.3e}  ({rec['improvement']:+.0%})"
              + ("" if ctrl is None else f"   budget-only control {ctrl:.3e} -> beyond budget "
                 f"{rec['improvement_vs_control']:+.0%}")
              + f"   modes after: {rec['modes_after'] or 'none'}")
    write_report(out)
    if compare:
        write_comparison(out, [tag_of([m]) for m in compare])


if __name__ == "__main__":
    main()