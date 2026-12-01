#!/usr/bin/env python3
"""
generate_dataset.py - CFD ground truth for the 400 airfoils (100 train + 300 test), with random but
stratified sensors (5, 10, 15, 20, 25 per airfoil).

Per airfoil (see config.py for every number):
  1. threshold   vortex-shedding onset Re_c: short transient runs (t = 40, coarser mesh), log-bisection
                 between Re 40 and 10000 (1 + 6 runs). A run "sheds" if v one chord behind the trailing
                 edge keeps oscillating.                                     -> threshold/<afl>.json
  2. simulate    Re = 0.9 x Re_c, impulsive start from uniform flow, t = 0 ... 10, recording
                   - every solver time step at the sensors: one stratified random layout per sensor count
                     (sensors.py), snapped to the cell centre that holds each draw; clean + noisy copies
                   - field snapshots every 0.1 (interpolated in time to the exact snapshot times) on
                     20000 cells weighted to the body and wake
                   - 40000 collocation cells, 2000 outline points + normals, boundary face centres
                                                    -> fields/<afl>.npz, sensors/<afl>.npz, cases/<afl>.json
  3. index       manifest.json (and `check` verifies every file)
'all' (the default) runs 1 and 2 back to back per airfoil, so no core waits for other airfoils.

Output (--data-dir, default data/):
    airfoils.json, airfoils.png      the 400 airfoils and their roles
    threshold/<afl>.json             search runs (Re, oscillation amplitudes, sheds?) and Re_c
    threshold/logs/<afl>/Re<..>.log.gz
    fields/<afl>.npz                 times (101), eval_xy, eval_sdf, u v p (101 x 20000), colloc_xy, colloc_sdf,
                                     surface_xy, surface_normal, outline, bnd_<patch>_xy
    sensors/<afl>.npz                positions (M, 2) = union of the layouts, times, u v p (steps x M),
                                     u_noise0.01 ..., idx_n0005 ... idx_n0025; read with sensors.load_sensors
    cases/<afl>.json                 metadata (or the error)
    openfoam/<afl>/                  the dataset run's system/ dictionaries and gzipped logs
    manifest.json, summary.csv       one row per airfoil: role, status, Re, Re_c, cells, steps, run time, error

Usage
    python generate_dataset.py list                                  # the airfoils and roles
    python generate_dataset.py all --jobs 36 --shard 0/12            # 1/12 of the 400 (Slurm array task 0)
    python generate_dataset.py all --only afl_000 afl_100 --quick    # pipeline test, minutes
    python generate_dataset.py index ; python generate_dataset.py check
OpenFOAM is found on PATH, or through --foam-prefix (e.g. "apptainer exec openfoam.sif").
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from airfoils import Airfoil, all_airfoils, distance, inside, preview, sample_outline, save_list  # noqa: E402
from openfoam import Foam, build_case, gzip_logs, run_streaming, set_viscosity  # noqa: E402
from sensors import add_noise, airfoil_layouts, name_seed  # noqa: E402

PATCH_INFO = {"inlet": "x = x0: U = (1, 0)", "outlet": "x = x1: p = 0", "sides": "y = y0, y1: slip",
              "obstacle": "airfoil: no-slip", "frontAndBack": "empty (2D)"}


def sdf(Q, P):
    d, _ = distance(Q, P)
    return np.where(inside(Q, P), -d, d)


def nearest_cells(cc, pts):
    from scipy.spatial import cKDTree
    return cKDTree(cc).query(pts)[1]


def keep_logs(case_dir, dest, keep_system=True):
    """Move the case's gzipped logs (and system/ dictionaries) to dest; delete the case folder."""
    gzip_logs(case_dir)
    dest = Path(dest)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    for f in Path(case_dir).glob("log.*.gz"):
        shutil.move(str(f), dest / f.name)
    if keep_system and (Path(case_dir) / "system").exists():
        shutil.copytree(Path(case_dir) / "system", dest / "system")
    shutil.rmtree(case_dir, ignore_errors=True)


# ======================================================================================
# 1. Shedding threshold
# ======================================================================================


def shedding_run(af: Airfoil, P, Re, a, foam, base, cc, work):
    """One search run at Re on the airfoil's search mesh (folder `base`, built once)."""
    d = Path(work) / f"Re{Re:.1f}"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(base, d, ignore=shutil.ignore_patterns("log.*"))
    set_viscosity(d, 1.0 / Re)
    te = P[np.argmax(P[:, 0])]
    cell = nearest_cells(cc, [[te[0] + 1.0, te[1]]])[0]
    ts, vs = [], []
    run_streaming(foam, d, len(cc), lambda t, U, p: (ts.append(t), vs.append(float(U[cell, 1]))))
    t, v = np.array(ts), np.array(vs)
    T = t[-1]

    def amp(lo, hi):
        s = v[(t >= lo) & (t <= hi)]
        return float(0.5 * (s.max() - s.min())) if len(s) > 3 else 0.0
    a3, a4 = amp(0.5 * T, 0.75 * T), amp(0.75 * T, T)
    log_dir = Path(a.data_dir) / "threshold" / "logs" / af.name
    log_dir.mkdir(parents=True, exist_ok=True)
    gzip_logs(d)
    if (d / "log.solver.gz").exists():
        shutil.move(str(d / "log.solver.gz"), log_dir / f"Re{Re:.1f}.log.gz")
    shutil.rmtree(d, ignore_errors=True)
    return {"Re": Re, "amp_q3": a3, "amp_q4": a4, "sheds": bool(a4 >= C.SHED_AMP and a4 >= C.SHED_RATIO * a3),
            "t_end": float(T), "n_steps": len(t)}


def find_threshold(af: Airfoil, a):
    out = Path(a.data_dir) / "threshold" / f"{af.name}.json"
    if out.exists() and not a.overwrite:
        return json.loads(out.read_text())
    foam, P, t0 = Foam(a.foam_prefix), af.outline(), time.time()
    work = Path(a.work_dir) / f"{af.name}_threshold"
    base = work / "mesh"
    cc, _ = build_case(base, P, 1.0 / C.RE_MAX, a.t_search, a.t_search / 100, a.search_fine, a.search_far, foam)
    run = lambda Re: shedding_run(af, P, Re, a, foam, base, cc, work)  # noqa: E731
    lo, hi = C.RE_MIN, C.RE_MAX
    runs = [run(hi)]
    if runs[0]["sheds"]:
        status = "bracketed"
        for _ in range(a.bisect_iters):
            mid = math.sqrt(lo * hi)
            runs.append(run(mid))
            lo, hi = (lo, mid) if runs[-1]["sheds"] else (mid, hi)
        re_c = math.sqrt(lo * hi)
    else:
        status, lo, re_c = f"no shedding up to Re {hi:g}", hi, hi
    gzip_logs(base)                                   # keep the search mesh's logs with the run logs
    for f in base.glob("log.*.gz"):
        shutil.move(str(f), Path(a.data_dir) / "threshold" / "logs" / af.name / f"mesh.{f.name[4:]}")
    shutil.rmtree(work, ignore_errors=True)
    res = {"airfoil": af.name, "Re_c": re_c, "bracket": [lo, hi], "status": status, "runs": runs,
           "criterion": {"probe": "v, one chord behind the trailing edge", "shed_amp": C.SHED_AMP,
                         "shed_ratio": C.SHED_RATIO},
           "mesh": {"fine": a.search_fine, "far": a.search_far}, "t_search": a.t_search,
           "seconds": round(time.time() - t0, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    return res


# ======================================================================================
# 2. Dataset run
# ======================================================================================


def eval_weights(xy, dist, P):
    """Snapshot cells: denser near the airfoil and in the near wake (where PINNs fail first)."""
    w = 1.0 + 6.0 * np.exp(-dist / 0.15)
    xte, ymid = P[:, 0].max(), 0.5 * (P[:, 1].min() + P[:, 1].max())
    w += 3.0 * ((xy[:, 0] > xte) & (xy[:, 0] < xte + 3.0) & (np.abs(xy[:, 1] - ymid) < 0.6))
    return w / w.sum()


class Recorder:
    """Collects, while the solver runs: the sensor cells at every step, and the snapshot cells linearly
    interpolated to the exact snapshot times."""

    def __init__(self, sensor_cells, eval_cells, snap_times):
        self.sc, self.ec, self.snap = sensor_cells, eval_cells, snap_times
        self.t, self.s = [], []
        e = len(eval_cells)
        self.prev = (0.0, np.ones(e), np.zeros(e), np.zeros(e))      # t = 0: uniform flow U = (1, 0), p = 0
        self.snaps = [self.prev[1:]]                                  # snapshot t = 0
        self.k = 1
        self.last = None

    def __call__(self, t, U, p):
        self.t.append(t)
        self.s.append(np.stack([U[self.sc, 0], U[self.sc, 1], p[self.sc]]).astype(np.float32))
        cur = (t, U[self.ec, 0].copy(), U[self.ec, 1].copy(), p[self.ec].copy())
        t0 = self.prev[0]
        while self.k < len(self.snap) and self.snap[self.k] <= t + 1e-9:
            w = (self.snap[self.k] - t0) / (t - t0)
            self.snaps.append(tuple((1 - w) * a + w * b for a, b in zip(self.prev[1:], cur[1:])))
            self.k += 1
        self.prev = cur
        self.last = (np.array(U), np.array(p))                       # final field: sets the noise scale


def simulate(af: Airfoil, a):
    root = Path(a.data_dir)
    cj = root / "cases" / f"{af.name}.json"
    if cj.exists() and not a.overwrite and json.loads(cj.read_text()).get("status") == "ok":
        return json.loads(cj.read_text())
    thr_file = root / "threshold" / f"{af.name}.json"
    if not thr_file.exists():
        raise RuntimeError("no threshold result - run the 'threshold' step first")
    thr = json.loads(thr_file.read_text())
    Re = C.RE_FRACTION * thr["Re_c"]
    foam, P, t0 = Foam(a.foam_prefix), af.outline(), time.time()
    rng = np.random.default_rng(name_seed(af.name))

    # mesh
    d = Path(a.work_dir) / af.name
    cc, patches = build_case(d, P, 1.0 / Re, a.t_end, a.snap_dt / 4, a.fine, a.far, foam)
    t_mesh = time.time() - t0
    dist = sdf(cc, P)

    # sensors: draw the layouts, snap each sensor to its cell, record the union of the cells
    pos, layout_idx = airfoil_layouts(af.name, P, C.SENSOR_LEVELS, a.sensor_seed)
    cell_of = nearest_cells(cc, pos)
    cells, inv = np.unique(cell_of, return_inverse=True)
    layout_cells = {n: inv[i] for n, i in layout_idx.items()}

    # snapshot and collocation cells
    ev = rng.choice(len(cc), min(a.eval_points, len(cc)), replace=False, p=eval_weights(cc, dist, P))
    rest = np.setdiff1d(np.arange(len(cc)), ev)
    co = rest[rng.choice(len(rest), min(a.colloc_points, len(rest)), replace=False)]
    snap_times = np.round(np.arange(0.0, a.t_end + 1e-9, a.snap_dt), 10)

    rec = Recorder(cells, ev, snap_times)
    n_steps = run_streaming(foam, d, len(cc), rec)
    t_solve = time.time() - t0 - t_mesh
    # OpenFOAM stops once t is within half a step of endTime, so the last step may end just short of it
    if not rec.t or rec.t[-1] < a.t_end - a.snap_dt / 4:
        raise RuntimeError(f"solver stopped early (last time {rec.t[-1] if rec.t else None})")
    while len(rec.snaps) < len(snap_times):          # snapshot at t_end: the last step (< half a step away)
        rec.snaps.append(rec.prev[1:])

    # ---- fields ----
    surf, surf_n = sample_outline(P, a.surface_points, rng)
    snaps = np.array(rec.snaps, np.float32)          # (T, 3, E)
    bnd = {f"bnd_{k}_xy": v["centres"].astype(np.float32) for k, v in patches.items()
           if v["centres"] is not None and v["nFaces"]}
    (root / "fields").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "fields" / f"{af.name}.npz", times=snap_times,
                        eval_xy=cc[ev].astype(np.float32), eval_sdf=dist[ev].astype(np.float32),
                        u=snaps[:, 0], v=snaps[:, 1], p=snaps[:, 2],
                        colloc_xy=cc[co].astype(np.float32), colloc_sdf=dist[co].astype(np.float32),
                        surface_xy=surf.astype(np.float32), surface_normal=surf_n.astype(np.float32),
                        outline=P, **bnd)

    # ---- sensors ----
    S = np.array(rec.s)                              # (steps, 3, M)
    series = {"u": S[:, 0], "v": S[:, 1], "p": S[:, 2]}
    U, p = rec.last
    std = {"u": float(U[:, 0].std()), "v": float(U[:, 1].std()), "p": float(p.std())}
    noisy, sigma = add_noise(series, std, a.noise_levels, af.name)
    layout = {"placement": "random, stratified: one sensor drawn at random in each of n equal-area regions "
                           "of the fluid domain (centroidal Voronoi), inner 60 % of each region; "
                           "recorded at the cell centre containing the draw",
              "levels": list(C.SENSOR_LEVELS), "margin": C.SENSOR_MARGIN, "seed": a.sensor_seed,
              "noise": "sigma = level x std of the field over the domain at t_end", "noise_sigma": sigma}
    (root / "sensors").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "sensors" / f"{af.name}.npz", positions=cc[cells], drawn=pos,
                        times=np.array(rec.t), **series, **noisy,
                        n_levels=np.array(C.SENSOR_LEVELS), noise_levels=np.array(a.noise_levels),
                        **{f"idx_n{n:04d}": i for n, i in layout_cells.items()},
                        meta=json.dumps({"airfoil": af.name, **layout}))

    keep_logs(d, root / "openfoam" / af.name)
    meta = {"airfoil": af.name, "status": "ok", "role": af.role, "naca": af.code, "geometry": af.to_dict(),
            "Re": Re, "Re_c": thr["Re_c"], "re_fraction": C.RE_FRACTION, "threshold_status": thr["status"],
            "Re_definition": "U_inf * chord / nu", "nu": 1.0 / Re, "U_inf": 1.0, "chord": 1.0,
            "domain": {"x": list(C.DOMAIN[0]), "y": list(C.DOMAIN[1])}, "patches": PATCH_INFO,
            "initial_condition": "uniform flow U = (1, 0), p = 0 (impulsive start)",
            "t_end": a.t_end, "snap_dt": a.snap_dt, "n_snapshots": len(snap_times), "n_steps": n_steps,
            "n_cells": int(len(cc)), "n_eval": int(len(ev)), "n_colloc": int(len(co)),
            "n_probes": int(len(cells)), "sensors": layout,
            "mesh": {"fine": a.fine, "far": a.far, "max_co": C.MAX_CO}, "openfoam": foam.version,
            "seconds_mesh": round(t_mesh, 1), "seconds_solve": round(t_solve, 1),
            "seconds_total": round(time.time() - t0, 1), "quick": bool(a.quick)}
    cj.parent.mkdir(parents=True, exist_ok=True)
    cj.write_text(json.dumps(meta, indent=2))
    return meta


# ======================================================================================
# Driver
# ======================================================================================


def job(step, af, a):
    rec = {"airfoil": af.name, "role": af.role}
    try:
        if step in ("threshold", "all"):
            thr = find_threshold(af, a)
            rec.update(Re_c=thr["Re_c"], threshold_status=thr["status"])
        if step in ("simulate", "all"):
            rec.update(simulate(af, a))
        rec.setdefault("status", "ok")
    except Exception as e:  # noqa: BLE001 - one failed airfoil must not stop the others
        rec.update(status="failed", step=step, error=f"{type(e).__name__}: {e}",
                   traceback=traceback.format_exc(limit=3))
        if step in ("simulate", "all"):
            f = Path(a.data_dir) / "cases" / f"{af.name}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(rec, indent=2))
    return rec


def write_index(data_dir):
    root = Path(data_dir)
    cases = [json.loads(f.read_text()) for f in sorted((root / "cases").glob("*.json"))]
    man = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_ok": sum(c.get("status") == "ok" for c in cases),
           "n_ok_train": sum(c.get("status") == "ok" and c.get("role") == "train" for c in cases),
           "n_ok_test": sum(c.get("status") == "ok" and c.get("role") == "test" for c in cases),
           "n_failed": sum(c.get("status") != "ok" for c in cases),
           "cases": [{k: c.get(k) for k in ("airfoil", "role", "status", "naca", "Re", "Re_c", "n_cells", "n_steps",
                                            "seconds_total", "error")} for c in cases]}
    tmp = root / f".manifest.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(man, indent=2))
    os.replace(tmp, root / "manifest.json")
    import csv                                     # the same table as a spreadsheet: summary.csv
    tmp = root / f".summary.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(man["cases"][0]) if man["cases"] else ["airfoil"])
        w.writeheader()
        w.writerows(man["cases"])
    os.replace(tmp, root / "summary.csv")
    return man


def check(afs, a):
    """Verify every selected airfoil's output files; print what is missing or broken."""
    from sensors import load_sensors
    root, problems, ok = Path(a.data_dir), {}, 0
    for af in afs:
        try:
            meta = json.loads((root / "cases" / f"{af.name}.json").read_text())
            if meta.get("status") != "ok":
                raise RuntimeError(f"failed: {meta.get('error')}")
            f = np.load(root / "fields" / f"{af.name}.npz")
            assert f["u"].shape == (meta["n_snapshots"], meta["n_eval"]) and np.isfinite(f["u"]).all()
            for n in C.SENSOR_LEVELS:
                for noise in a.noise_levels:
                    s = load_sensors(root / "sensors" / f"{af.name}.npz", n, noise)
                    assert s["u"].shape == (meta["n_steps"], n) and np.isfinite(s["u"]).all()
            ok += 1
        except FileNotFoundError as e:
            problems[af.name] = f"missing {Path(e.filename).name}"
        except Exception as e:  # noqa: BLE001
            problems[af.name] = str(e) or type(e).__name__
    print(f"{ok}/{len(afs)} airfoils complete")
    for k, v in problems.items():
        print(f"  {k}: {v}")
    return not problems


def main():
    ap = argparse.ArgumentParser(description="CFD ground truth for the 400-airfoil study.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("step", nargs="?", default="all", choices=["all", "threshold", "simulate", "index", "check", "list"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--work-dir", help="where cases run (node-local scratch is fastest); default <data-dir>/work")
    ap.add_argument("--foam-prefix", default=os.environ.get("FOAM_PREFIX", ""))
    ap.add_argument("--n-train", type=int, default=C.N_TRAIN)
    ap.add_argument("--n-test", type=int, default=C.N_TEST)
    ap.add_argument("--only", nargs="+", help="only these airfoils, e.g. afl_000 afl_250")
    ap.add_argument("--role", choices=["train", "test"], help="only the training or the test airfoils")
    ap.add_argument("--shard", help="K/N: every N-th airfoil starting at K (Slurm array tasks)")
    ap.add_argument("--jobs", type=int, default=1, help="airfoils run in parallel (each OpenFOAM run is serial)")
    ap.add_argument("--overwrite", action="store_true", help="redo airfoils that already have results")
    ap.add_argument("--quick", action="store_true", help="tiny meshes and short runs: pipeline test only")
    ap.add_argument("--sensor-seed", type=int, default=0, help="change to draw different sensor layouts")
    ap.add_argument("--noise-levels", type=float, nargs="+", default=list(C.NOISE_LEVELS))
    a = ap.parse_args()
    a.work_dir = a.work_dir or str(Path(a.data_dir) / "work")
    for k, v in dict(search_fine=C.SEARCH_FINE, search_far=C.SEARCH_FAR, t_search=C.T_SEARCH,
                     bisect_iters=C.BISECT_ITERS, fine=C.MESH_FINE, far=C.MESH_FAR, t_end=C.T_END,
                     snap_dt=C.SNAP_DT, eval_points=C.EVAL_POINTS, colloc_points=C.COLLOC_POINTS,
                     surface_points=C.SURFACE_POINTS).items():
        setattr(a, k, C.QUICK[k] if a.quick else v)

    afs = all_airfoils(a.n_train, a.n_test)
    root = Path(a.data_dir)
    if not (root / "airfoils.json").exists() or a.step == "list":
        save_list(afs, root / "airfoils.json")
        preview(afs, root / "airfoils.png")
    if a.only:
        unknown = set(a.only) - {x.name for x in afs}
        if unknown:
            raise SystemExit(f"unknown airfoils: {' '.join(sorted(unknown))}")
        afs = [x for x in afs if x.name in a.only]
    if a.role:
        afs = [x for x in afs if x.role == a.role]
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        afs = afs[k::n]

    if a.step == "list":
        for x in afs:
            print(f"{x.name}  {x.role:5s}  {x.code}  AoA {x.aoa_deg:+6.2f}")
        print(f"{len(afs)} airfoils ({sum(x.role == 'train' for x in afs)} train, "
              f"{sum(x.role == 'test' for x in afs)} test)")
        return
    if a.step == "index":
        man = write_index(root)
        print(f"manifest: {man['n_ok']} ok ({man['n_ok_train']} train, {man['n_ok_test']} test), "
              f"{man['n_failed']} failed")
        return
    if a.step == "check":
        sys.exit(0 if check(afs, a) else 1)

    Foam(a.foam_prefix)                     # fail early if OpenFOAM is missing
    print(f"{a.step}: {len(afs)} airfoils, {a.jobs} at a time{' [quick]' if a.quick else ''}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(job, a.step, x, a) for x in afs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            head = f"[{i}/{len(afs)}] {r['airfoil']} ({r['role']}):"
            if r["status"] != "ok":
                print(f"{head} FAILED in {r.get('step')} - {r['error']}", flush=True)
            elif a.step == "threshold":
                print(f"{head} Re_c ~ {r['Re_c']:.0f} ({r['threshold_status']})", flush=True)
            else:
                print(f"{head} Re {r['Re']:.0f} (Re_c ~ {r['Re_c']:.0f}), {r['n_cells']} cells, {r['n_steps']} steps, "
                      f"{r['n_probes']} probes, {r['seconds_total']:.0f} s", flush=True)
    if Path(a.work_dir).is_dir() and not any(Path(a.work_dir).iterdir()):
        Path(a.work_dir).rmdir()
    man = write_index(root)
    print(f"done in {(time.time() - t0) / 60:.1f} min; dataset: {man['n_ok']} ok "
          f"({man['n_ok_train']} train, {man['n_ok_test']} test), {man['n_failed']} failed")


if __name__ == "__main__":
    main()
