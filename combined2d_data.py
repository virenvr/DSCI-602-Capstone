#!/usr/bin/env python3
"""
combined2d_data.py - 2D transient airfoil dataset for the combined study.

Everything is planar: an airfoil is a closed outline (n, 2), the flow domain a rectangle, sensors and
cells are (x, y) points. The only place the third dimension appears is the OpenFOAM mesh itself, which
is the standard one-cell-thick slab with empty front/back faces (built by the same foam_common helpers
as Tracks B and C, and read back as 2D cell centres by foam_common.read_poly_mesh).

For each of the 100 airfoils of the geometry bank:

  1. threshold  vortex-shedding onset Reynolds number Re_c from short transient runs: log-bisection
                between --re-min and --re-max. A run "sheds" if the cross-stream velocity one chord
                behind the trailing edge keeps oscillating (amplitude in the last quarter >= --shed-amp
                and not decaying vs the quarter before). -> threshold/<case>.json
  2. simulate   Re = --re-fraction x Re_c (just below shedding), impulsive start from uniform flow,
                --t-end time units (U_inf = chord = 1). Records
                  - sensors at EVERY time step, placed at RANDOM but covering the whole flow field
                    evenly: for each sensor count in --sensor-levels (5, 10, 15, 20, 25) the fluid
                    domain is split into that many equal-area regions and one sensor is drawn at
                    random inside each region (kept --sensor-margin away from the body). Every
                    airfoil gets its own random draw; one fixed noise draw per noise level,
                    sigma = level x std of each field over the domain
                  - field snapshots every --snap-dt on --eval-points cells (weighted to body and wake,
                    for the failure maps)
                  - a collocation pool and outline samples for the PINN, with distance features
  3. index      manifest.json

Output: data/combined2d/airfoils/
    threshold/<case>.json  Re_c search: every run, its oscillation amplitudes, the bracket
    fields/<case>.npz      times, eval_xy, eval_dist, u v p (n_times x n_points), colloc_xy, colloc_dist,
                           surface_xy, surface_normal, body_P (the outline polygon)
    sensors/<case>.npz     positions (M, 2) = union of the layouts, times, u v p (n_steps x M), noisy
                           copies u_noise0.01 ..., n_levels, idx_n0005 ... idx_n0025 (columns of
                           each layout); read with load_sensors()
    cases/<case>.json      metadata          openfoam_cases/<case>/    manifest.json

Usage
    python combined2d_data.py all --foam-prefix "$FOAM_PREFIX" --jobs 36
    python combined2d_data.py simulate --shard 3/4 --jobs 36
    python combined2d_data.py all --only afl_000 --quick          # pipeline test (minutes)
    python combined2d_data.py sensors --only afl_000              # preview the sensor layouts (no CFD)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import DZ, Foam, bodies_stl, foam_file, parse_entry, read_poly_mesh, snappy_dict  # noqa: E402
from geom2d import polygon_distance, random_uniform_points, sample_outline  # noqa: E402
from geometry_bank import DEFAULT_SEED, airfoil_polygon, by_family, load_or_make_bank  # noqa: E402

OUT = "combined2d/airfoils"
DOMAIN = ((-2.5, 6.5), (-2.5, 2.5))   # chords; leading edge at the origin
INSIDE_POINT = (DOMAIN[0][0] + 0.3137, DOMAIN[1][0] + 0.2913)   # a fluid point (for snappyHexMesh)
SENSOR_LEVELS = (5, 10, 15, 20, 25)   # allowed sensor counts: 5 to 25 in steps of 5
PATCHES = {"inlet": "x = x0, U = (1, 0)", "outlet": "x = x1, p = 0", "sides": "y = y0 and y1, slip",
           "obstacle": "the airfoil, no-slip"}


def case_seed(name):
    """Deterministic per-airfoil seed (sensor draw, noise, evaluation sampling)."""
    import hashlib
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)


def airfoil_outline(g):
    """(outline polygon (n, 2), airfoil parameters) of a bank geometry, leading edge at the origin."""
    b = g.bodies[0]["params"]
    return airfoil_polygon(b["m"], b["p"], b["t"], b["aoa_deg"], (0.0, 0.0)), b


# ======================================================================================
# 2D OpenFOAM case
# ======================================================================================


def graded_axis(a0, a1, c0, c1, fine, coarse):
    """Cells and blockMesh multi-grading for one axis: spacing 1/fine inside the core [c0, c1],
    growing geometrically to 1/coarse at the domain ends. Returns (n_cells, grading string)."""
    hf, hc = 1.0 / fine, 1.0 / coarse
    secs = []
    for L, toward_core in ((c0 - a0, True), (c1 - c0, None), (a1 - c1, False)):
        if L <= 1e-9:
            continue
        if toward_core is None:
            secs.append((L, max(1, round(L / hf)), 1.0))
        else:
            n = max(1, round(L / (0.5 * (hf + hc))))
            secs.append((L, n, (hf / hc) if toward_core else (hc / hf)))
    n = sum(s[1] for s in secs)
    g = "(" + " ".join(f"({L / (a1 - a0):.6g} {k / n:.6g} {r:.6g})" for L, k, r in secs) + ")"
    return n, g


def block_mesh_2d(P, fine, far):
    """Background mesh of the rectangle: fine (1/fine) around the body and near wake, graded to 1/far at
    the outer boundary, one cell (DZ) thick."""
    (x0, x1), (y0, y1) = DOMAIN
    nx, gx = graded_axis(x0, x1, min(-0.5, P[:, 0].min() - 0.5), min(x1 - 0.5, P[:, 0].max() + 2.5), fine, far)
    ny, gy = graded_axis(y0, y1, P[:, 1].min() - 0.6, P[:, 1].max() + 0.6, fine, far)
    v = [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0), (x0, y0, DZ), (x1, y0, DZ), (x1, y1, DZ), (x0, y1, DZ)]
    patch = lambda name, typ, faces: (f"    {name} {{ type {typ}; faces ("  # noqa: E731
                                      + " ".join("(" + " ".join(map(str, f)) + ")" for f in faces) + "); }")
    body = ("convertToMeters 1;\nvertices\n(\n" + "\n".join(f"    ({a:.10g} {b:.10g} {c:.10g})" for a, b, c in v)
            + f"\n);\nblocks\n(\n    hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading ({gx} {gy} 1)\n);\n"
            "edges ();\nboundary\n(\n"
            + "\n".join([patch("inlet", "patch", [(0, 4, 7, 3)]), patch("outlet", "patch", [(1, 2, 6, 5)]),
                         patch("sides", "patch", [(0, 1, 5, 4), (3, 7, 6, 2)]),
                         patch("frontAndBack", "empty", [(0, 3, 2, 1), (4, 5, 6, 7)])])
            + "\n);\nmergePatchPairs ();\n")
    return foam_file("dictionary", "blockMeshDict", body)


BC_U = {"inlet": "type fixedValue; value uniform (1 0 0);",
        "outlet": "type inletOutlet; inletValue uniform (0 0 0); value uniform (1 0 0);",
        "sides": "type slip;", "frontAndBack": "type empty;", "obstacle": "type noSlip;"}
BC_P = {"outlet": "type fixedValue; value uniform 0;", "frontAndBack": "type empty;"}


def initial_fields():
    """Uniform flow U = (1, 0), p = 0 everywhere (impulsive start)."""
    u = "\n".join(f"    {n} {{ {v} }}" for n, v in BC_U.items())
    p = "\n".join(f"    {n} {{ {BC_P.get(n, 'type zeroGradient;')} }}" for n in BC_U)
    return {"0/U": foam_file("volVectorField", "U", f"dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (1 0 0);\n"
                                                    f"boundaryField\n{{\n{u}\n}}"),
            "0/p": foam_file("volScalarField", "p", f"dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\n"
                                                    f"boundaryField\n{{\n{p}\n}}")}


def control_dict(t_end, write_dt, probes, functions=True, max_co=0.9):
    """pimpleFoam controlDict. probes: (M, 2) sensor positions, recorded every time step by the probes
    function object. functions=False: no function object; fields are written every time step instead
    and the sensors are sampled from them (for OpenFOAM builds whose function objects fail)."""
    fobj = ""
    if functions and len(probes):
        pts = "\n".join(f"            ({x:.8g} {y:.8g} {DZ / 2:.8g})" for x, y in probes)
        fobj = f"""functions
{{
    probes
    {{
        type            probes;
        libs            ("libsampling.so");
        writeControl    timeStep;
        writeInterval   1;
        fields          (U p);
        probeLocations
        (
{pts}
        );
    }}
}}"""
    return foam_file("dictionary", "controlDict", f"""
application     pimpleFoam;
solver          incompressibleFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {t_end:g};
deltaT          0.001;
adjustTimeStep  yes;
maxCo           {max_co:g};
maxDeltaT       {write_dt / 4:g};
writeControl    {"adjustableRunTime" if functions else "timeStep"};
writeInterval   {f"{write_dt:g}" if functions else "1"};
purgeWrite      0;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable false;
{fobj}
""")


def solver_dicts(nu):
    schemes = foam_file("dictionary", "fvSchemes", """
ddtSchemes      { default backward; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
""")
    solution = foam_file("dictionary", "fvSolution", """
solvers
{
    p      { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.01; }
    pFinal { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }
""")
    nu_txt = f"nu [0 2 -1 0 0 0 0] {nu:.10g};"
    return {"system/fvSchemes": schemes, "system/fvSolution": solution,   # both OpenFOAM lines:
            "constant/transportProperties": foam_file("dictionary", "transportProperties",       # .com / older
                                                      f"transportModel Newtonian;\n{nu_txt}"),
            "constant/physicalProperties": foam_file("dictionary", "physicalProperties",         # Foundation 10+
                                                     f"viscosityModel constant;\n{nu_txt}"),
            "constant/turbulenceProperties": foam_file("dictionary", "turbulenceProperties", "simulationType laminar;"),
            "constant/momentumTransport": foam_file("dictionary", "momentumTransport", "simulationType laminar;")}


def build_case(d, P, nu, t_end, write_dt, probes, fine, far, foam):
    """Write and mesh one 2D case around outline P. Returns the cell centres (N, 2)."""
    d = Path(d)
    if d.exists():
        shutil.rmtree(d)
    for s in ("0", "constant/triSurface", "system"):
        (d / s).mkdir(parents=True, exist_ok=True)
    files = {"system/blockMeshDict": block_mesh_2d(P, fine, far),
             "system/snappyHexMeshDict": snappy_dict(SimpleNamespace(inside_point=INSIDE_POINT)),
             "system/controlDict": control_dict(t_end, write_dt, probes, FUNCTIONS_OK is not False),
             "constant/triSurface/obstacle.stl": bodies_stl([{"polygon": P}]),
             **solver_dicts(nu), **initial_fields()}
    for rel, txt in files.items():
        (d / rel).write_text(txt)
    foam.run(["blockMesh"], d, "blockMesh")
    foam.run(["snappyHexMesh", "-overwrite"], d, "snappyHexMesh")    # level 0: stays one cell thick
    cc, patches = read_poly_mesh(d)
    if "obstacle" not in patches or not patches["obstacle"]["nFaces"]:
        raise RuntimeError("snappyHexMesh did not cut the airfoil out of the mesh")
    return cc


FUNCTIONS_OK = None   # None = unknown; False once this OpenFOAM build's function objects have failed


def run_transient(foam, d, t_end, write_dt, probes):
    """Run pimpleFoam (or foamRun) with the probes function object; if this build cannot load function
    objects, rewrite the case to write every time step and run again. True if probes were used."""
    global FUNCTIONS_OK
    cmd = ["pimpleFoam"] if foam._has("pimpleFoam") else ["foamRun", "-solver", "incompressibleFluid"]
    if FUNCTIONS_OK is not False:
        try:
            foam.run(cmd, d, "solver")
            FUNCTIONS_OK = True
            return True
        except RuntimeError:
            log = (Path(d) / "log.solver").read_text(errors="replace")
            if "sha1" not in log and "functionObject" not in log:
                raise
            FUNCTIONS_OK = False
            print("  note: this OpenFOAM build cannot run function objects - sampling sensors from "
                  "fields written every time step instead", flush=True)
    (Path(d) / "system/controlDict").write_text(control_dict(t_end, write_dt, probes, functions=False))
    for t, tdir in time_dirs(d):
        if t > 0:
            shutil.rmtree(tdir)
    foam.run(cmd, d, "solver")
    return False


def time_dirs(d):
    return sorted((float(p.name), p) for p in Path(d).iterdir()
                  if p.is_dir() and re.fullmatch(r"[0-9.eE+-]+", p.name))


def read_field(tdir, n_cells):
    """(U (N, 2), p (N,)) of one time folder."""
    U = parse_entry((tdir / "U").read_text())
    p = parse_entry((tdir / "p").read_text())
    U = np.broadcast_to(U, (n_cells, 3)) if np.ndim(U) == 1 else U
    p = np.full(n_cells, float(p)) if np.ndim(p) == 0 else p
    return np.asarray(U)[:, :2], np.asarray(p)


def read_probes(d):
    """Sensor time series from the probes function object: times (K,), u v p (K, M)."""
    out = {}
    for field in ("U", "p"):
        files = sorted((Path(d) / "postProcessing" / "probes").glob(f"*/{field}"), key=lambda f: float(f.parent.name))
        rows = {}
        for f in files:                                   # restarts may repeat a time: last one wins
            for line in f.read_text().splitlines():
                if line and not line.startswith("#"):
                    t, rest = line.split(None, 1)
                    v = np.array(re.findall(r"[-+0-9.eE]+", rest), float)
                    rows[float(t)] = v.reshape(-1, 3)[:, :2] if field == "U" else v
        out[field] = rows
    times = np.array(sorted(set(out["U"]) & set(out["p"])))
    U = np.stack([out["U"][t] for t in times])
    return times, U[..., 0], U[..., 1], np.stack([out["p"][t] for t in times])


def series_from_fields(d, cc, probes):
    """Sensor time series from fields written every time step: the cell containing each probe."""
    from scipy.spatial import cKDTree
    _, cell = cKDTree(cc).query(probes)
    ts, us, vs, ps = [], [], [], []
    for t, tdir in time_dirs(d):
        if t > 0:
            U, p = read_field(tdir, len(cc))
            ts.append(t)
            us.append(U[cell, 0])
            vs.append(U[cell, 1])
            ps.append(p[cell])
    return np.array(ts), np.array(us), np.array(vs), np.array(ps)


def clear_results(d, keep_logs=True):
    """Delete time folders (and, unless keep_logs, everything but postProcessing and logs)."""
    for sub in Path(d).iterdir():
        if sub.is_dir() and re.fullmatch(r"[0-9.eE+-]+", sub.name) and sub.name != "0":
            shutil.rmtree(sub)
        elif not keep_logs and sub.name != "postProcessing" and not sub.name.startswith("log."):
            shutil.rmtree(sub) if sub.is_dir() else sub.unlink()


# ======================================================================================
# 1. Shedding threshold
# ======================================================================================


def shedding_run(P, Re, args, foam, work):
    """One short transient run; oscillation amplitude of v one chord behind the trailing edge."""
    d = Path(work) / f"Re{Re:.1f}"
    te = P[np.argmax(P[:, 0])]
    probe = np.array([[te[0] + 1.0, te[1]]])
    cc = build_case(d, P, 1.0 / Re, args.t_search, args.t_search, probe, args.density2d, args.density2d_far, foam)
    if run_transient(foam, d, args.t_search, args.t_search, probe):
        t, _, v, _ = read_probes(d)
    else:
        t, _, v, _ = series_from_fields(d, cc, probe)
    v, T_ = v[:, 0], t[-1]

    def amp(a, b):
        s = v[(t >= a) & (t <= b)]
        return float(0.5 * (s.max() - s.min())) if len(s) > 3 else 0.0
    a3, a4 = amp(0.5 * T_, 0.75 * T_), amp(0.75 * T_, T_)
    if not args.keep_2d:
        clear_results(d, keep_logs=False)
    return {"Re": Re, "amp_q3": a3, "amp_q4": a4, "sheds": bool(a4 >= args.shed_amp and a4 >= args.shed_ratio * a3),
            "t_end": float(T_)}


def find_threshold(g, args):
    out = Path(args.data_dir) / OUT / "threshold" / f"{g.name}.json"
    if out.exists() and not args.overwrite:
        return json.loads(out.read_text())
    foam = Foam(args.foam_prefix)
    P, b = airfoil_outline(g)
    work = Path(args.data_dir) / OUT / "work_2d" / g.name
    t0 = time.time()
    lo, hi = args.re_min, args.re_max
    runs = [shedding_run(P, hi, args, foam, work)]
    if runs[0]["sheds"]:
        status = "bracketed"
        for _ in range(args.bisect_iters):
            mid = math.sqrt(lo * hi)
            runs.append(shedding_run(P, mid, args, foam, work))
            lo, hi = (lo, mid) if runs[-1]["sheds"] else (mid, hi)
        re_c = math.sqrt(lo * hi)
    else:
        status, lo, re_c = f"no shedding up to Re {hi:g}", hi, hi
    res = {"case": g.name, "Re_c": re_c, "bracket": [lo, hi], "status": status, "runs": runs, "airfoil": b,
           "t_search": args.t_search, "density2d": args.density2d,
           "criterion": {"shed_amp": args.shed_amp, "shed_ratio": args.shed_ratio},
           "seconds": round(time.time() - t0, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    if not args.keep_2d:
        shutil.rmtree(work, ignore_errors=True)
    return res


# ======================================================================================
# 2. Dataset run
# ======================================================================================


def sensor_layouts(P, levels, margin, name, seed=0):
    """One random, field-covering layout per sensor count (geom2d.random_uniform_points; the draw
    depends on the airfoil name and --sensor-seed), and their union (each probe recorded once).
    Returns (positions (M, 2), {n: column indices into positions})."""
    layouts = {n: random_uniform_points(DOMAIN, n, P, margin, np.random.default_rng([case_seed(name), seed, n]))
               for n in sorted(set(levels))}
    allp = np.concatenate(list(layouts.values()))
    pos, inv = np.unique(np.round(allp, 9), axis=0, return_inverse=True)
    idx, k = {}, 0
    for n, L in layouts.items():
        idx[n] = inv.ravel()[k:k + len(L)]
        k += len(L)
    return pos, idx


def load_sensors(path, n, noise=0.0):
    """The n-sensor uniform layout from a sensors/<case>.npz file: positions (n, 2), times (K,) and
    u v p (K, n) (noisy at the given level) plus clean copies u_clean v_clean p_clean."""
    s = np.load(path)
    levels = [int(v) for v in s["n_levels"]]
    if n not in levels:
        raise ValueError(f"{Path(path).name}: no {n}-sensor layout; recorded layouts: {levels}")
    idx = s[f"idx_n{n:04d}"]
    key = f"_noise{noise:.2f}" if noise else ""
    if noise and f"u{key}" not in s.files:
        raise ValueError(f"{Path(path).name}: noise level {noise} not stored")
    out = {"positions": s["positions"][idx], "times": s["times"]}
    for q in ("u", "v", "p"):
        out[q] = s[f"{q}{key}"][:, idx]
        out[f"{q}_clean"] = s[q][:, idx]
    return out


def sample_weights(xy, dist, P):
    """Evaluation points: denser near the body and in the near wake (for the failure maps)."""
    xmax, ymid = P[:, 0].max(), 0.5 * (P[:, 1].min() + P[:, 1].max())
    w = 1.0 + 6.0 * np.exp(-dist / 0.15)
    w += 3.0 * ((xy[:, 0] > xmax) & (xy[:, 0] < xmax + 3.0) & (np.abs(xy[:, 1] - ymid) < 0.6))
    return w / w.sum()


def simulate_case(g, args):
    name = g.name
    root = Path(args.data_dir) / OUT
    cj = root / "cases" / f"{name}.json"
    if cj.exists() and not args.overwrite and json.loads(cj.read_text()).get("status") == "ok":
        return json.loads(cj.read_text())
    thr_file = root / "threshold" / f"{name}.json"
    if not thr_file.exists():
        raise RuntimeError(f"no threshold result for {name} - run the 'threshold' step first")
    thr = json.loads(thr_file.read_text())
    Re = args.re_fraction * thr["Re_c"]
    foam = Foam(args.foam_prefix)
    P, b = airfoil_outline(g)
    rng = np.random.default_rng(case_seed(name))
    t0 = time.time()

    probes, layout_idx = sensor_layouts(P, args.sensor_levels, args.sensor_margin, name, args.sensor_seed)
    d = root / "openfoam_cases" / name
    cc = build_case(d, P, 1.0 / Re, args.t_end, args.snap_dt, probes, args.density, args.density_far, foam)
    t_mesh = time.time() - t0
    used_probes = run_transient(foam, d, args.t_end, args.snap_dt, probes)
    t_solve = time.time() - t0 - t_mesh

    # ---- field snapshots ----------------------------------------------------------------------
    all_times = time_dirs(d)
    if len(all_times) < 2 or all_times[-1][0] < args.t_end - args.snap_dt / 4 - 1e-9:
        raise RuntimeError(f"solver stopped early (last time {all_times[-1][0] if all_times else None})")
    if used_probes:
        times = all_times
    else:                       # every time step was written: keep the ones nearest the snapshot times
        tv = np.array([t for t, _ in all_times])
        want = np.arange(0.0, args.t_end + 1e-9, args.snap_dt)
        times = [all_times[i] for i in sorted({int(np.argmin(np.abs(tv - w))) for w in want})]
    dist, _ = polygon_distance(cc, P)
    ev = rng.choice(len(cc), min(args.eval_points, len(cc)), replace=False, p=sample_weights(cc, dist, P))
    rest = np.setdiff1d(np.arange(len(cc)), ev)
    co = rest[rng.choice(len(rest), min(args.colloc_points, len(rest)), replace=False)] if len(rest) else ev
    snaps = {"u": [], "v": [], "p": []}
    for _, tdir in times:                 # the last one read is the final field (sets the noise scale)
        U, p = read_field(tdir, len(cc))
        for k, a in (("u", U[ev, 0]), ("v", U[ev, 1]), ("p", p[ev])):
            snaps[k].append(np.asarray(a, np.float32))
    surf, surf_n = sample_outline(P, args.surface_points, rng)
    (root / "fields").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "fields" / f"{name}.npz", times=np.array([t for t, _ in times]),
                        eval_xy=cc[ev].astype(np.float32), eval_dist=dist[ev].astype(np.float32),
                        **{k: np.stack(v) for k, v in snaps.items()},
                        colloc_xy=cc[co].astype(np.float32), colloc_dist=dist[co].astype(np.float32),
                        surface_xy=surf.astype(np.float32), surface_normal=surf_n.astype(np.float32), body_P=P)

    # ---- sensors: every time step, uniform layouts ---------------------------------------------
    ts, su, sv, sp = read_probes(d) if used_probes else series_from_fields(d, cc, probes)
    sens = {"positions": probes, "times": ts, "u": su, "v": sv, "p": sp,
            "n_levels": np.array(sorted(layout_idx)), "noise_levels": np.array(args.noise_levels),
            **{f"idx_n{n:04d}": i for n, i in layout_idx.items()}}
    field_std = {"u": float(U[:, 0].std()), "v": float(U[:, 1].std()), "p": float(p.std())}
    sigma = {}
    for i, lvl in enumerate(args.noise_levels):    # sigma = level x std of the field over the domain
        if not lvl:                                # (final time), as in Tracks A-C
            continue
        nr = np.random.default_rng([case_seed(name), 1000 + i])     # one draw over every probe and step
        for q in ("u", "v", "p"):
            s = field_std[q]
            sigma.setdefault(f"{lvl:.2f}", {})[q] = lvl * s
            sens[f"{q}_noise{lvl:.2f}"] = (sens[q] + lvl * s * nr.standard_normal(sens[q].shape)).astype(np.float32)
    layout = {"placement": "random, stratified: one sensor drawn at random in each of n equal-area "
                           "regions of the fluid domain (covers the whole field)",
              "levels": sorted(layout_idx), "margin": args.sensor_margin, "seed": args.sensor_seed,
              "method": "geom2d.random_uniform_points (centroidal Voronoi regions, inner 60% of each)"}
    (root / "sensors").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "sensors" / f"{name}.npz", **sens,
                        meta=json.dumps({"case": name, **layout, "noise_sigma": sigma}))
    meta = {"case": name, "status": "ok", "family": "airfoil", "dim": 2, "Re": Re, "Re_c": thr["Re_c"],
            "re_fraction": args.re_fraction, "threshold_status": thr["status"], "nu": 1.0 / Re, "U_inf": 1.0,
            "chord": 1.0, "airfoil": b, "domain": {"x": list(DOMAIN[0]), "y": list(DOMAIN[1])},
            "patches": PATCHES, "initial_condition": "uniform flow U=(1,0), p=0 (impulsive start)",
            "t_end": args.t_end, "snap_dt": args.snap_dt, "n_snapshots": len(times), "n_cells": int(len(cc)),
            "n_eval": int(len(ev)), "n_colloc": int(len(co)), "sensors": layout, "n_probes": int(len(probes)),
            "n_sensor_steps": int(len(ts)),
            "mesh": {"density": args.density, "density_far": args.density_far},
            "sensor_source": "probes function object" if used_probes else "cells of per-step fields",
            "openfoam": foam.version, "seconds_mesh": round(t_mesh, 1), "seconds_solve": round(t_solve, 1),
            "seconds_total": round(time.time() - t0, 1)}
    cj.parent.mkdir(parents=True, exist_ok=True)
    cj.write_text(json.dumps(meta, indent=2))
    if args.clean_cases:
        clear_results(d)
    return meta


# ======================================================================================
# Driver
# ======================================================================================


def write_index(data_dir):
    root = Path(data_dir) / OUT
    cases = [json.loads(f.read_text()) for f in sorted((root / "cases").glob("*.json"))] if (root / "cases").exists() else []
    man = {"dataset": OUT, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_cases_ok": sum(c.get("status") == "ok" for c in cases),
           "cases": [{k: c.get(k) for k in ("case", "status", "Re", "Re_c", "n_cells", "n_snapshots", "error")}
                     for c in cases]}
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f".manifest.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(man, indent=2))
    os.replace(tmp, root / "manifest.json")
    return man


def _job(step, g, args):
    try:
        return find_threshold(g, args) if step == "threshold" else simulate_case(g, args)
    except Exception as e:  # noqa: BLE001 - one failed airfoil must not stop the others
        rec = {"case": g.name, "status": "failed", "step": step, "error": str(e)}
        if step == "simulate":
            f = Path(args.data_dir) / OUT / "cases" / f"{g.name}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(rec, indent=2))
        return rec


def run_step(step, geos, args):
    print(f"\n=== {step}: {len(geos)} airfoils, {args.jobs} at a time", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_job, step, g, args): g.name for g in geos}
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r.get("status") == "failed":
                print(f"[{k}/{len(geos)}] {r['case']}: FAILED - {r['error']}", flush=True)
            elif step == "threshold":
                print(f"[{k}/{len(geos)}] {r['case']}: Re_c ~ {r['Re_c']:.0f}  ({r['status']})", flush=True)
            else:
                print(f"[{k}/{len(geos)}] {r['case']}: Re {r['Re']:.0f}, {r['n_cells']} cells, {r['n_snapshots']} "
                      f"snapshots, {r['n_probes']} probes x {r['n_sensor_steps']} steps, {r['seconds_total']} s",
                      flush=True)
    man = write_index(args.data_dir)
    print(f"manifest: {man['n_cases_ok']} 2D cases ok")


def preview_sensors(geos, args):
    """Plot the uniform layouts of the first few airfoils (no CFD needed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.data_dir) / OUT / "sensor_layouts.png"
    levels = sorted(set(args.sensor_levels))
    geos = geos[:3]
    fig, axes = plt.subplots(len(geos), len(levels), figsize=(4.6 * len(levels), 2.8 * len(geos)), squeeze=False)
    for i, g in enumerate(geos):
        P, _ = airfoil_outline(g)
        pos, idx = sensor_layouts(P, levels, args.sensor_margin, g.name, args.sensor_seed)
        for j, n in enumerate(levels):
            ax = axes[i, j]
            ax.fill(P[:, 0], P[:, 1], color="0.2")
            ax.plot(pos[idx[n], 0], pos[idx[n], 1], "o", ms=3, color="tab:blue")
            ax.set_xlim(*DOMAIN[0])
            ax.set_ylim(*DOMAIN[1])
            ax.set_aspect("equal")
            ax.set_title(f"{g.name}: {n} sensors", fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"sensor layouts -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("step", choices=["threshold", "simulate", "all", "index", "sensors"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--foam-prefix", default=os.environ.get("FOAM_PREFIX", ""))
    ap.add_argument("--n-geometries", type=int, default=400)
    ap.add_argument("--bank-seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max-cases", type=int)
    ap.add_argument("--shard", help="K/N: every N-th airfoil starting at K (Slurm arrays)")
    ap.add_argument("--jobs", type=int, default=1, help="airfoils processed in parallel (each run is serial)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny meshes and short times - pipeline test only")
    g = ap.add_argument_group("shedding threshold")
    g.add_argument("--re-min", type=float, default=40.0)
    g.add_argument("--re-max", type=float, default=10000.0)
    g.add_argument("--bisect-iters", type=int, default=6)
    g.add_argument("--t-search", type=float, default=40.0)
    g.add_argument("--density2d", type=float, default=48.0, help="search mesh: cells per chord near the body")
    g.add_argument("--density2d-far", type=float, default=8.0)
    g.add_argument("--shed-amp", type=float, default=5e-3)
    g.add_argument("--shed-ratio", type=float, default=0.9)
    g.add_argument("--keep-2d", action="store_true", help="keep the search runs' case folders")
    d = ap.add_argument_group("dataset run")
    d.add_argument("--re-fraction", type=float, default=0.9, help="Re = this x Re_c (just below shedding)")
    d.add_argument("--t-end", type=float, default=10.0)
    d.add_argument("--snap-dt", type=float, default=0.1, help="field snapshot interval")
    d.add_argument("--density", type=float, default=64.0, help="cells per chord near the body / wake")
    d.add_argument("--density-far", type=float, default=8.0)
    d.add_argument("--sensor-levels", type=int, nargs="+", default=list(SENSOR_LEVELS), choices=SENSOR_LEVELS,
                   metavar="N", help="sensor counts (5 to 25 in steps of 5); each gets its own random layout "
                                     "covering the whole field")
    d.add_argument("--sensor-margin", type=float, default=0.05, help="minimum sensor distance from the body")
    d.add_argument("--sensor-seed", type=int, default=0, help="change to draw different random layouts")
    d.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 0.01, 0.05])
    d.add_argument("--eval-points", type=int, default=20000)
    d.add_argument("--colloc-points", type=int, default=40000)
    d.add_argument("--surface-points", type=int, default=2000)
    d.add_argument("--clean-cases", action="store_true", help="delete time folders after export")
    args = ap.parse_args()
    if args.quick:
        args.density2d, args.density2d_far, args.t_search, args.bisect_iters = 6.0, 4.0, 4.0, 1
        args.density, args.density_far, args.t_end, args.snap_dt = 8.0, 4.0, min(args.t_end, 1.0), 0.25
        args.eval_points, args.colloc_points, args.surface_points = 2000, 3000, 400
    if args.step == "index":
        print(json.dumps(write_index(args.data_dir), indent=1)[:2000])
        return
    bank = load_or_make_bank(Path(args.data_dir) / "geometry_bank", args.n_geometries, args.bank_seed, preview=False)
    geos = by_family(bank)["airfoil"]
    if args.only:
        geos = [g for g in geos if g.name in args.only]
    geos = geos[:args.max_cases] if args.max_cases else geos
    if args.shard:
        k, nsh = (int(v) for v in args.shard.split("/"))
        geos = geos[k::nsh]
    if args.step == "sensors":
        return preview_sensors(geos, args)
    print(f"{len(geos)} airfoils" + (" [--quick]" if args.quick else ""))
    for step in (["threshold", "simulate"] if args.step == "all" else [args.step]):
        run_step(step, geos, args)


if __name__ == "__main__":
    main()
