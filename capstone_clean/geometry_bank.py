"""
geometry_bank.py - random airfoils for the PINN studies (Tracks B and C and the combined study), plus an
independent validator.

Each geometry is a random NACA 4-digit section (camber 0-6%, thickness 9-18%) at -4..12 deg angle of
attack, chord 1, in a 4 x 2 free-stream box with slip far-field walls (Track B's domain; the combined
study re-meshes the same outline in its own wider domain).

Placement: every candidate is checked by validate(); invalid candidates are rejected and resampled. The
finished bank is saved, reloaded from JSON and re-validated from scratch, so the reported invalid count
(which must be 0) is an independent check. validate() tests: a simple polygon, a minimum resolvable
thickness, clearance from the domain walls (in mesh cells), a single connected fluid region
(rasterized), a valid snappy inside point, and a cell budget.

Airfoil k is reproducible from (seed, k) alone and does not change with the bank size: afl_000 ...
afl_099 are the same airfoils as in the earlier four-family bank, so existing datasets stay valid, and
more airfoils (afl_100, ...) continue the same random sequence.

Usage:
    python geometry_bank.py                         # 100 airfoils -> data/geometry_bank
    python geometry_bank.py --n 400                 # 400 airfoils (afl_000 ... afl_399)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import Geometry, background_cells  # noqa: E402

FAMILIES = ("airfoil",)
PREFIX = {"airfoil": "afl"}
DENSITY = {"airfoil": 56}        # background cells per chord (Track B mesh)
DEFAULT_SEED = 20261019
SEED_STREAM = 2                  # the airfoil family's stream in the original four-family bank: keeps
                                 # afl_000 ... identical to the airfoils generated before

# Validity thresholds, in background cells (h = 1 / density)
WALL_CLEARANCE = 6       # body to domain boundary
BODY_CLEARANCE = 8       # body to body
MIN_BLOCK = 4            # smallest block edge
MIN_THICKNESS = 2.0      # 2*area/perimeter of a body (~ half its thinnest dimension) in cells
INSIDE_CLEARANCE = 3     # snappy inside point to any boundary
MIN_OPEN_FRACTION = 0.4  # (channels only; kept for the validator)
MAX_CELLS = 120_000

# ======================================================================================
# Airfoil sections
# ======================================================================================


def _rotate(P, angle, about=(0.0, 0.0)):
    c, s = np.cos(angle), np.sin(angle)
    return (np.asarray(P) - about) @ np.array([[c, -s], [s, c]]).T + about


def naca4(m, p, t, n=100):
    """Closed-trailing-edge NACA 4-digit section, chord 1, LE at origin. Counter-clockwise."""
    beta = np.linspace(0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0:
        yc, dyc = np.zeros_like(x), np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    # TE -> upper -> LE -> lower -> (TE), without duplicating LE / TE
    return np.r_[np.c_[xu, yu][::-1], np.c_[xl, yl][1:-1]]


def airfoil_polygon(m, p, t, aoa_deg, le, chord=1.0):
    """Positive angle of attack = nose up (rotation about the quarter chord)."""
    P = naca4(m, p, t) * chord
    P = _rotate(P, -np.deg2rad(aoa_deg), about=(0.25 * chord, 0.0))
    return P + le


def naca_code(m, p, t):
    return f"NACA{int(round(m * 100))}{int(round(p * 10)) if m > 0 else 0}{int(round(t * 100)):02d}"


# ======================================================================================
# Polygon geometry helpers (numpy only; matplotlib/scipy used if present for speed)
# ======================================================================================


def _edges(P):
    return P, np.roll(P, -1, axis=0)


def _point_segment_dist(pts, A, B):
    AB = B - A
    AP = pts[:, None, :] - A[None]
    t = np.clip((AP * AB).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-300), 0, 1)
    return np.linalg.norm(AP - t[..., None] * AB, axis=-1)


def poly_distance(P, Q):
    return min(_point_segment_dist(P, *_edges(Q)).min(), _point_segment_dist(Q, *_edges(P)).min())


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _segments_cross(A1, B1, A2, B2):
    """(n1, n2) bool: proper crossings between segment sets."""
    a1, b1, a2, b2 = A1[:, None], B1[:, None], A2[None], B2[None]
    d1, d2 = _cross(a2, b2, a1), _cross(a2, b2, b1)
    d3, d4 = _cross(a1, b1, a2), _cross(a1, b1, b2)
    return (d1 * d2 < 0) & (d3 * d4 < 0)


def self_intersecting(P):
    A, B = _edges(P)
    X = _segments_cross(A, B, A, B)
    n = len(P)
    i, j = np.indices((n, n))
    adjacent = (np.abs(i - j) <= 1) | (np.abs(i - j) == n - 1)
    return bool((X & ~adjacent).any())


def points_in_polygon(pts, P):
    try:
        from matplotlib.path import Path as MPath
        return MPath(P).contains_points(pts)
    except ImportError:  # ray casting
        x, y = pts[:, 0], pts[:, 1]
        inside = np.zeros(len(pts), bool)
        A, B = _edges(P)
        for (xa, ya), (xb, yb) in zip(A, B):
            cond = (ya > y) != (yb > y)
            xi = xa + (y - ya) * (xb - xa) / np.where(yb == ya, 1e-300, yb - ya)
            inside ^= cond & (x < xi)
        return inside


def polygons_overlap(P, Q):
    if _segments_cross(*_edges(P), *_edges(Q)).any():
        return True
    return bool(points_in_polygon(P[:1], Q)[0] or points_in_polygon(Q[:1], P)[0])


def area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def perimeter(P):
    return float(np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1).sum())


def solid_polygons(geo: Geometry):
    """Body polygons plus rectangles of the removed (solid) blocks."""
    polys = [np.asarray(b["polygon"], float) for b in geo.bodies]
    for i, j in geo.removed:
        x0, x1, y0, y1 = geo.xs[i], geo.xs[i + 1], geo.ys[j], geo.ys[j + 1]
        polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
    return polys


def fluid_raster(geo: Geometry, cells_per_h=2):
    """Boolean fluid mask (ny, nx) on a grid twice as fine as the mesh, and its spacing."""
    h = 1.0 / (geo.density * cells_per_h)
    xs = np.arange(geo.xs[0] + h / 2, geo.xs[-1], h)
    ys = np.arange(geo.ys[0] + h / 2, geo.ys[-1], h)
    X, Y = np.meshgrid(xs, ys)
    pts = np.c_[X.ravel(), Y.ravel()]
    solid = np.zeros(len(pts), bool)
    for P in solid_polygons(geo):
        lo, hi = P.min(0), P.max(0)
        box = (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
        if box.any():
            solid[box] |= points_in_polygon(pts[box], P)
    return ~solid.reshape(X.shape), h


def n_components(mask):
    try:
        from scipy.ndimage import label
        return int(label(mask)[1])
    except ImportError:  # BFS
        from collections import deque
        seen = np.zeros_like(mask)
        count = 0
        ny, nx = mask.shape
        for s in zip(*np.nonzero(mask)):
            if seen[s]:
                continue
            count += 1
            q = deque([s])
            seen[s] = True
            while q:
                j, i = q.popleft()
                for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a, b = j + dj, i + di
                    if 0 <= a < ny and 0 <= b < nx and mask[a, b] and not seen[a, b]:
                        seen[a, b] = True
                        q.append((a, b))
        return count


# ======================================================================================
# Validator
# ======================================================================================


def validate(geo: Geometry):
    """Return a list of problems; an empty list means the geometry is valid."""
    probs = []
    h = 1.0 / geo.density
    x0, x1, y0, y1 = geo.xs[0], geo.xs[-1], geo.ys[0], geo.ys[-1]

    if np.any(np.diff(geo.xs) <= 0) or np.any(np.diff(geo.ys) <= 0):
        return ["block edges not strictly increasing"]
    if min(np.diff(geo.xs).min(), np.diff(geo.ys).min()) < MIN_BLOCK * h - 1e-12:
        probs.append(f"block thinner than {MIN_BLOCK} cells")
    ncx, ncy = background_cells(geo)
    solid_set = {tuple(b) for b in geo.removed}
    cells = sum(ncx[i] * ncy[j] for j in range(len(ncy)) for i in range(len(ncx)) if (i, j) not in solid_set)
    if cells > MAX_CELLS:
        probs.append(f"{cells} cells > budget {MAX_CELLS}")
    if len(solid_set) >= len(ncx) * len(ncy):
        probs.append("all blocks solid")

    bodies = [np.asarray(b["polygon"], float) for b in geo.bodies]
    if not bodies:
        probs.append("no airfoil placed")
    if bodies and (len(geo.xs) != 2 or len(geo.ys) != 2):
        probs.append("bodies require a single-block background")
    for k, P in enumerate(bodies):
        if len(P) < 3 or area(P) <= 0:
            probs.append(f"body {k}: degenerate polygon")
            continue
        if self_intersecting(P):
            probs.append(f"body {k}: self-intersecting")
        if 2 * area(P) / perimeter(P) < MIN_THICKNESS * h:
            probs.append(f"body {k}: thinner than mesh can resolve")
        # domain is convex, so the closest point of the body to the boundary is a vertex
        gap = min((P[:, 0] - x0).min(), (x1 - P[:, 0]).min(), (P[:, 1] - y0).min(), (y1 - P[:, 1]).min())
        if gap < WALL_CLEARANCE * h:
            probs.append(f"body {k}: {gap / h:.1f} cells from the boundary (< {WALL_CLEARANCE})")
    for a in range(len(bodies)):
        for b in range(a + 1, len(bodies)):
            if polygons_overlap(bodies[a], bodies[b]):
                probs.append(f"bodies {a},{b} overlap")
            elif poly_distance(bodies[a], bodies[b]) < BODY_CLEARANCE * h:
                probs.append(f"bodies {a},{b} closer than {BODY_CLEARANCE} cells")

    if bodies:
        ip = geo.inside_point
        if ip is None:
            probs.append("missing inside point")
        else:
            q = np.array([ip], float)
            if not (x0 < ip[0] < x1 and y0 < ip[1] < y1):
                probs.append("inside point outside domain")
            elif any(points_in_polygon(q, P)[0] for P in bodies):
                probs.append("inside point inside a body")
            else:
                d = min([_point_segment_dist(q, *_edges(P)).min() for P in bodies] +
                        [ip[0] - x0, x1 - ip[0], ip[1] - y0, y1 - ip[1]])
                if d < INSIDE_CLEARANCE * h:
                    probs.append("inside point too close to a boundary")

    mask, hr = fluid_raster(geo)
    if not mask.any():
        probs.append("no fluid")
        return probs
    nc = n_components(mask)
    if nc != 1:
        probs.append(f"fluid region split into {nc} parts")
    if geo.kind in ("channel", "freestream"):
        if not mask[:, 0].any() or not mask[:, -1].any():
            probs.append("inlet or outlet fully blocked")
        if geo.kind == "channel":
            open_h = mask.sum(0) * hr
            inlet_h = mask[:, 0].sum() * hr
            if abs(inlet_h - geo.L_ref) > 2 * h:
                probs.append(f"inlet height {inlet_h:.3f} != L_ref {geo.L_ref}")
            if open_h.min() < MIN_OPEN_FRACTION * inlet_h - 1e-9:
                probs.append(f"cross-section only {open_h.min() / inlet_h:.0%} open (< {MIN_OPEN_FRACTION:.0%})")
    return probs


# ======================================================================================
# Sampler
# ======================================================================================


def pick_inside_point(geo: Geometry):
    """Background cell centre in the fluid with the largest clearance from bodies and walls."""
    ncx, ncy = background_cells(geo)
    dx = (geo.xs[-1] - geo.xs[0]) / ncx[0]
    dy = (geo.ys[-1] - geo.ys[0]) / ncy[0]
    step = max(1, min(ncx[0], ncy[0]) // 40)
    xc = geo.xs[0] + (np.arange(0, ncx[0], step) + 0.5) * dx
    yc = geo.ys[0] + (np.arange(0, ncy[0], step) + 0.5) * dy
    X, Y = np.meshgrid(xc, yc)
    pts = np.c_[X.ravel(), Y.ravel()]
    d = np.minimum.reduce([pts[:, 0] - geo.xs[0], geo.xs[-1] - pts[:, 0],
                           pts[:, 1] - geo.ys[0], geo.ys[-1] - pts[:, 1]])
    for b in geo.bodies:
        P = np.asarray(b["polygon"], float)
        dist = _point_segment_dist(pts, *_edges(P)).min(1)
        dist[points_in_polygon(pts, P)] = -1
        d = np.minimum(d, dist)
    return [float(v) for v in pts[d.argmax()]]


def sample_airfoil(rng, name):
    dens = DENSITY["airfoil"]
    m = 0.0 if rng.random() < 0.3 else float(rng.uniform(0.01, 0.06))
    p = float(rng.uniform(0.25, 0.55))
    t = float(rng.uniform(0.09, 0.18))
    aoa = float(rng.uniform(-4, 12))
    le = (float(rng.uniform(0.9, 1.2)), float(rng.uniform(0.85, 1.15)))
    P = airfoil_polygon(m, p, t, aoa, le)
    code = naca_code(m, p, t)
    body = {"shape": "naca4", "params": {"code": code, "m": m, "p": p, "t": t, "aoa_deg": aoa,
                                         "leading_edge": list(le), "chord": 1.0},
            "polygon": np.round(P, 10).tolist()}
    g = Geometry(name, "freestream", [0.0, 4.0], [0.0, 2.0], [], dens, 1.0,
                 {"family": "airfoil", "subtype": code, "aoa_deg": aoa}, [body])
    g.inside_point = pick_inside_point(g)
    return g


# ======================================================================================
# Bank
# ======================================================================================


def make_geometry(family="airfoil", index=0, seed=DEFAULT_SEED, max_attempts=500):
    """Sample airfoil `index` until valid. Returns (geometry, n_rejected, Counter of rejection reasons)."""
    if family != "airfoil":
        raise ValueError(f"the geometry bank makes airfoils only (asked for {family!r})")
    import re
    reasons = Counter()
    for attempt in range(max_attempts):
        rng = np.random.default_rng([seed, SEED_STREAM, index, attempt])
        g = sample_airfoil(rng, f"{PREFIX['airfoil']}_{index:03d}")
        probs = validate(g)
        if not probs:
            g.params["sample_attempts"] = attempt + 1
            return g, attempt, reasons
        reasons.update(re.sub(r"[\d.]+", "#", p.split(":")[-1].strip().split(" (")[0]) for p in probs)
    raise RuntimeError(f"could not place a valid airfoil #{index}")


def geometry_from_dict(d):
    d = dict(d)
    d["removed"] = [tuple(r) for r in d.get("removed", [])]
    return Geometry(**d)


def make_bank(n_total=100, seed=DEFAULT_SEED, verbose=True):
    """Airfoils afl_000 ... afl_<n_total-1>."""
    t0, rejected, reasons, bank = time.time(), 0, Counter(), []
    for i in range(n_total):
        g, rej, why = make_geometry("airfoil", i, seed)
        bank.append(g)
        rejected += rej
        reasons += why
    stats = {"airfoil": {"accepted": n_total, "rejected_candidates": rejected,
                         "top_rejection_reasons": dict(reasons.most_common(5)),
                         "symmetric": sum(g.bodies[0]["params"]["m"] == 0 for g in bank),
                         "seconds": round(time.time() - t0, 1)}}
    if verbose:
        print(f"  airfoils {n_total} accepted, {rejected} rejected candidates ({stats['airfoil']['seconds']} s)", file=sys.stderr)
    return bank, stats


def validate_bank(bank):
    invalid = {g.name: probs for g in bank if (probs := validate(g))}
    names = [g.name for g in bank]
    dupes = [n for n, c in Counter(names).items() if c > 1]
    return {"n_geometries": len(bank), "n_invalid": len(invalid), "invalid": invalid,
            "duplicate_names": dupes,
            "per_family": dict(Counter(g.params["family"] for g in bank))}


def save_bank(bank, out_dir, seed, stats):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bank.json").write_text(json.dumps(
        {"seed": seed, "n_total": len(bank), "airfoils_only": True, "geometries": [asdict(g) for g in bank]},
        indent=1))
    reloaded = load_bank(out / "bank.json")             # independent check on what was written
    report = validate_bank(reloaded)
    report.update(seed=seed, sampling=stats, thresholds_in_cells={
        "wall_clearance": WALL_CLEARANCE, "body_clearance": BODY_CLEARANCE, "min_block": MIN_BLOCK,
        "min_thickness_2A_over_P": MIN_THICKNESS, "inside_point_clearance": INSIDE_CLEARANCE},
        min_open_fraction=MIN_OPEN_FRACTION, max_cells=MAX_CELLS, density=DENSITY)
    (out / "validation_report.json").write_text(json.dumps(report, indent=2))
    return report


def load_bank(path):
    d = json.loads(Path(path).read_text())
    return [geometry_from_dict(g) for g in d["geometries"]]


def load_or_make_bank(out_dir, n_total=100, seed=DEFAULT_SEED, preview=True):
    """Reuse data/geometry_bank/bank.json if it is an airfoil bank of this size and seed, otherwise
    build it (an older four-family bank.json is replaced; its airfoils come out identical)."""
    path = Path(out_dir) / "bank.json"
    if path.exists():
        d = json.loads(path.read_text())
        if d.get("seed") == seed and d.get("n_total") == n_total and d.get("airfoils_only"):
            return [geometry_from_dict(g) for g in d["geometries"]]
    print(f"building geometry bank: {n_total} airfoils (seed {seed})", file=sys.stderr)
    bank, stats = make_bank(n_total, seed)
    report = save_bank(bank, out_dir, seed, stats)
    print(f"  validation: {report['n_geometries']} geometries, {report['n_invalid']} invalid -> {out_dir}", file=sys.stderr)
    if report["n_invalid"]:
        raise SystemExit(f"invalid geometries in bank: {report['invalid']}")
    if preview:
        save_previews(bank, out_dir)
    return bank


def by_family(bank):
    """{"airfoil": [...]} (kept for the track scripts, which select by family)."""
    return {"airfoil": [g for g in bank if g.params.get("family") == "airfoil"]}


def save_previews(bank, out_dir, max_n=100):
    """preview_airfoil.png with every airfoil drawn (needs matplotlib; skipped otherwise)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MPoly
        from matplotlib.patches import Rectangle
    except ImportError:
        return
    geos = bank[:max_n]
    if not geos:
        return
    cols = 5
    rows = int(np.ceil(len(geos) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 1.3 * rows), squeeze=False)
    for ax, g in zip(axes.ravel(), geos):
        ax.add_patch(Rectangle((g.xs[0], g.ys[0]), g.xs[-1] - g.xs[0], g.ys[-1] - g.ys[0], fill=False, lw=0.6))
        for P in solid_polygons(g):
            ax.add_patch(MPoly(P, closed=True, color="0.25", lw=0))
        ax.set_xlim(g.xs[0], g.xs[-1])
        ax.set_ylim(g.ys[0], g.ys[-1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{g.name} {g.params['subtype']} {g.params['aoa_deg']:.1f} deg", fontsize=6)
    for ax in axes.ravel()[len(geos):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "preview_airfoil.png", dpi=110)
    plt.close(fig)


# ======================================================================================
# Helpers shared by the track scripts
# ======================================================================================

DATASETS = {"airfoil": "airfoils"}           # each track writes data/<track>/airfoils/
FAMILY_RE_DEF = {"airfoil": "U_inf * chord / nu"}


def add_bank_args(p, n_default=100):
    p.add_argument("--n-geometries", type=int, default=n_default,
                   help="airfoils in the bank (afl_000 ...); a larger bank only adds airfoils")
    p.add_argument("--bank-seed", type=int, default=DEFAULT_SEED, help="geometry bank seed")
    p.add_argument("--no-sensors", action="store_true", help="skip writing nested sensor sets")
    p.add_argument("--family", nargs="*", choices=list(DATASETS.values()), metavar="DATASET",
                   help="kept for older commands: the only dataset is airfoils")


def bank_for(args):
    return load_or_make_bank(Path(args.data_dir) / "geometry_bank", args.n_geometries, args.bank_seed)


def split_label(name, splits=(("train", 0.8), ("val", 0.1), ("test", 0.1))):
    """Deterministic split from the geometry name (stable across runs and bank sizes)."""
    import hashlib
    u = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 2**32
    acc = 0.0
    for label, frac in splits:
        acc += frac
        if u < acc:
            return label
    return splits[-1][0]


def run_by_family(track, cases, args):
    """Run a track's airfoil cases as the dataset data/<track>/airfoils/{fields, sensors, openfoam_cases,
    manifest.json}, plus data/<track>/index.json."""
    from foam_common import run_track, write_nested_sensors
    root = Path(args.data_dir).resolve() / track
    name = DATASETS["airfoil"]
    cases = [c for c in cases if c.tags.get("family") == "airfoil"]
    if not cases:
        return
    for c in cases:
        c.tags["dataset"] = name
    print(f"\n=== {track} / {name} ===")
    metas = run_track(f"{track}/{name}", cases, args)
    if args.list or args.dry_run:
        return
    if metas and not args.no_sensors:
        write_nested_sensors(root / name, metas)
    man = json.loads((root / name / "manifest.json").read_text())["cases"]
    index = json.loads((root / "index.json").read_text()) if (root / "index.json").exists() else {}
    index[name] = {"family": "airfoil", "path": name, "n_cases": len(man),
                   "n_ok": sum(c["status"] != "failed" for c in man),
                   "n_converged": sum(bool(c.get("converged")) for c in man),
                   "Re_definition": FAMILY_RE_DEF["airfoil"]}
    (root / "index.json").write_text(json.dumps(index, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="number of airfoils")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default="data/geometry_bank")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()
    bank, stats = make_bank(args.n, args.seed)
    report = save_bank(bank, args.out, args.seed, stats)
    if not args.no_preview:
        save_previews(bank, args.out)
    print(f"{report['n_geometries']} airfoils, {report['n_invalid']} invalid -> {args.out}")


if __name__ == "__main__":
    main()
