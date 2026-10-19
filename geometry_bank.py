"""
geometry_bank.py - random 2D geometries for the PINN geometry studies, plus an independent validator.

Four families (100 each by default -> 400 geometries):
    cavity    lid-driven cavity, random aspect ratio 0.75-1.5, with 1-3 shapes inside
    channel   no-slip channel (6 x 1), parabolic inlet, 1-3 shapes inside
    airfoil   random NACA 4-digit section (camber 0-6%, thickness 9-18%) at -4..12 deg,
              slip far-field walls
    step      backward-facing step, forward-facing step, wall rib(s), open groove (exact blockMesh)
Shapes: circle, ellipse, square, rectangle, triangle - random size, aspect ratio and rotation.

Placement: every candidate geometry is checked by validate(); invalid candidates are rejected
and resampled. The finished bank is then saved, reloaded from JSON and re-validated from
scratch, so the reported invalid count (which must be 0) is an independent check. validate()
tests: simple polygons, minimum resolvable thickness, clearance of every body from walls and
from other bodies (in mesh cells), a single connected fluid region (rasterized), a minimum
open fraction in every channel cross-section, a valid snappy inside point, and a cell budget.

Every geometry is reproducible from (seed, family, index): geometry i does not change when the
bank size changes.

Usage:
    python geometry_bank.py                         # 400 geometries -> data/geometry_bank
    python geometry_bank.py --n 40 --out /tmp/bank  # smaller bank
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import Geometry, background_cells  # noqa: E402

FAMILIES = ("cavity", "channel", "airfoil", "step")
PREFIX = {"cavity": "cav", "channel": "chn", "airfoil": "afl", "step": "stp"}
DENSITY = {"cavity": 128, "channel": 64, "airfoil": 56, "step": 48}   # cells per unit length
SHAPES = ("circle", "ellipse", "square", "rectangle", "triangle")
DEFAULT_SEED = 20261019

# Validity thresholds, in background cells (h = 1 / density)
WALL_CLEARANCE = 6       # body to domain boundary
BODY_CLEARANCE = 8       # body to body
MIN_BLOCK = 4            # smallest block edge (steps)
MIN_THICKNESS = 2.0      # 2*area/perimeter of a body (~ half its thinnest dimension) in cells
INSIDE_CLEARANCE = 3     # snappy inside point to any boundary
MIN_OPEN_FRACTION = 0.4  # channel/step: fluid fraction of every cross-section vs inlet height
MAX_CELLS = 120_000

# ======================================================================================
# Shapes
# ======================================================================================


def _rotate(P, angle, about=(0.0, 0.0)):
    c, s = np.cos(angle), np.sin(angle)
    return (np.asarray(P) - about) @ np.array([[c, -s], [s, c]]).T + about


def shape_polygon(shape, center, size, aspect=1.0, angle=0.0, n_round=96):
    """size = diameter / side / circumscribed diameter (triangle); aspect applies to ellipse, rectangle."""
    a = size / 2
    if shape in ("circle", "ellipse"):
        b = a * (aspect if shape == "ellipse" else 1.0)
        t = np.linspace(0, 2 * np.pi, n_round, endpoint=False)
        P = np.c_[a * np.cos(t), b * np.sin(t)]
    elif shape in ("square", "rectangle"):
        b = a * (aspect if shape == "rectangle" else 1.0)
        P = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
    elif shape == "triangle":
        t = np.deg2rad([90, 210, 330])
        P = np.c_[a * np.cos(t), a * np.sin(t)]
    else:
        raise ValueError(shape)
    return _rotate(P, angle) + center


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
    if geo.params.get("family") in ("cavity", "channel", "airfoil") and not bodies and geo.params.get("subtype") != "plain":
        probs.append("no body placed")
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
# Family samplers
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


def _body(shape, center, size, aspect, angle):
    P = shape_polygon(shape, center, size, aspect, angle)
    return {"shape": shape, "params": {"center": [float(center[0]), float(center[1])], "size": float(size),
                                       "aspect": float(aspect), "angle_deg": float(np.rad2deg(angle))},
            "polygon": np.round(P, 10).tolist()}


def _place_shapes(rng, n, box, size_range, h, others=None, tries=200):
    """Place up to n random shapes inside box=(x0, x1, y0, y1) with clearance; returns bodies."""
    bodies = []
    for _ in range(n):
        for _ in range(tries):
            shape = SHAPES[rng.integers(len(SHAPES))]
            size = rng.uniform(*size_range)
            aspect = rng.uniform(0.4, 0.8)
            angle = rng.uniform(0, np.pi)
            m = size / 2 + WALL_CLEARANCE * h
            if box[1] - box[0] <= 2 * m or box[3] - box[2] <= 2 * m:
                continue
            c = (rng.uniform(box[0] + m, box[1] - m), rng.uniform(box[2] + m, box[3] - m))
            b = _body(shape, c, size, aspect, angle)
            P = np.asarray(b["polygon"])
            lo, hi = P.min(0), P.max(0)   # corners of rotated shapes reach beyond size/2
            if (lo[0] - box[0] < WALL_CLEARANCE * h or box[1] - hi[0] < WALL_CLEARANCE * h or
                    lo[1] - box[2] < WALL_CLEARANCE * h or box[3] - hi[1] < WALL_CLEARANCE * h):
                continue
            if all(not polygons_overlap(P, np.asarray(o["polygon"])) and
                   poly_distance(P, np.asarray(o["polygon"])) >= BODY_CLEARANCE * h for o in bodies):
                bodies.append(b)
                break
    return bodies


def sample_cavity(rng, name):
    dens = DENSITY["cavity"]
    W, H = 1.0, float(rng.uniform(0.75, 1.5))
    n = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
    smax = 0.32 / (1 + 0.25 * (n - 1))
    bodies = _place_shapes(rng, n, (0, W, 0, H), (0.10 * min(W, H), smax * min(W, H)), 1 / dens)
    g = Geometry(name, "cavity", [0.0, W], [0.0, H], [], dens, W,
                 {"family": "cavity", "subtype": f"{len(bodies)}_shapes", "aspect_ratio": H / W,
                  "shapes": [b["shape"] for b in bodies]}, bodies)
    g.inside_point = pick_inside_point(g)
    return g


def sample_channel(rng, name):
    dens = DENSITY["channel"]
    L, H = 6.0, 1.0
    n = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
    smax = 0.35 / (1 + 0.15 * (n - 1))
    bodies = _place_shapes(rng, n, (0.8, 3.8, 0.0, H), (0.10, smax), 1 / dens)
    g = Geometry(name, "channel", [0.0, L], [0.0, H], [], dens, H,
                 {"family": "channel", "subtype": f"{len(bodies)}_shapes", "length": L, "height": H,
                  "shapes": [b["shape"] for b in bodies]}, bodies, inlet="parabolic")
    g.inside_point = pick_inside_point(g)
    return g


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


def blocks_from_rects(x_range, y_range, rects):
    """Block grid whose solid blocks are exactly the union of axis-aligned rects (x0, x1, y0, y1)."""
    xs = sorted({x_range[0], x_range[1], *[v for r in rects for v in r[:2]]})
    ys = sorted({y_range[0], y_range[1], *[v for r in rects for v in r[2:]]})
    removed = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cx, cy = 0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])
            if any(r[0] < cx < r[1] and r[2] < cy < r[3] for r in rects):
                removed.append((i, j))
    return [float(v) for v in xs], [float(v) for v in ys], removed


def sample_step(rng, name):
    dens = DENSITY["step"]
    q = lambda v: round(float(v), 4)  # noqa: E731  (tidy block coordinates)
    sub = ("bfs", "ffs", "rib", "groove")[rng.integers(4)]
    if sub == "bfs":
        s, l_in, l_out = q(rng.uniform(0.3, 1.0)), q(rng.uniform(1.0, 2.0)), q(rng.uniform(6.0, 10.0))
        L = q(l_in + l_out)
        xs, ys, rm = blocks_from_rects((0, L), (0, q(s + 1)), [(0, l_in, 0, s)])
        params = {"step_height": s, "inlet_length": l_in, "expansion_ratio": (s + 1) / 1}
    elif sub == "ffs":
        s, xs_ = q(rng.uniform(0.2, 0.5)), q(rng.uniform(2.0, 4.0))
        L = q(xs_ + rng.uniform(5.0, 7.0))
        xs, ys, rm = blocks_from_rects((0, L), (0, 1), [(xs_, L, 0, s)])
        params = {"step_height": s, "step_x": xs_, "contraction_ratio": 1 / (1 - s)}
    elif sub == "rib":
        L = 10.0
        xr, w, hr = q(rng.uniform(2.0, 3.5)), q(rng.uniform(0.1, 1.0)), q(rng.uniform(0.15, 0.45))
        rects = [(xr, q(xr + w), 0, hr)]
        params = {"ribs": [{"wall": "bottom", "x": xr, "width": w, "height": hr}]}
        if rng.random() < 0.5:
            xt, wt, ht = q(xr + rng.uniform(-0.5, 2.0)), q(rng.uniform(0.1, 1.0)), q(rng.uniform(0.15, 0.45))
            rects.append((xt, q(xt + wt), q(1 - ht), 1.0))
            params["ribs"].append({"wall": "top", "x": xt, "width": wt, "height": ht})
        xs, ys, rm = blocks_from_rects((0, L), (0, 1), rects)
    else:
        L = 10.0
        d, xa, w = q(rng.uniform(0.2, 1.0)), q(rng.uniform(2.0, 3.0)), q(rng.uniform(0.4, 2.0))
        xs, ys, rm = blocks_from_rects((0, L), (-d, 1), [(0, xa, -d, 0), (q(xa + w), L, -d, 0)])
        params = {"groove_depth": d, "groove_x": xa, "groove_width": w}
    params.update(family="step", subtype=sub)
    return Geometry(name, "channel", xs, ys, rm, dens, 1.0, params, [], None, "parabolic")


SAMPLERS = {"cavity": sample_cavity, "channel": sample_channel, "airfoil": sample_airfoil, "step": sample_step}

# ======================================================================================
# Bank
# ======================================================================================


def make_geometry(family, index, seed=DEFAULT_SEED, max_attempts=500):
    """Sample until valid. Returns (geometry, n_rejected, Counter of rejection reasons)."""
    reasons = Counter()
    for attempt in range(max_attempts):
        rng = np.random.default_rng([seed, FAMILIES.index(family), index, attempt])
        g = SAMPLERS[family](rng, f"{PREFIX[family]}_{index:03d}")
        probs = validate(g)
        if not probs:
            g.params["sample_attempts"] = attempt + 1
            return g, attempt, reasons
        reasons.update(re.sub(r"[\d.]+", "#", p.split(":")[-1].strip().split(" (")[0]) for p in probs)
    raise RuntimeError(f"could not place a valid {family} geometry #{index}")


def geometry_from_dict(d):
    d = dict(d)
    d["removed"] = [tuple(r) for r in d.get("removed", [])]
    return Geometry(**d)


def make_bank(n_total=400, seed=DEFAULT_SEED, verbose=True):
    if n_total % len(FAMILIES):
        raise ValueError(f"n_total must be a multiple of {len(FAMILIES)}")
    per = n_total // len(FAMILIES)
    bank, stats = [], {}
    for fam in FAMILIES:
        t0, rejected, reasons = time.time(), 0, Counter()
        for i in range(per):
            g, rej, why = make_geometry(fam, i, seed)
            bank.append(g)
            rejected += rej
            reasons += why
        stats[fam] = {"accepted": per, "rejected_candidates": rejected,
                      "top_rejection_reasons": dict(reasons.most_common(5)),
                      "subtypes": dict(Counter(g.params["subtype"] for g in bank if g.params["family"] == fam)),
                      "seconds": round(time.time() - t0, 1)}
        if verbose:
            print(f"  {fam:8s} {per} accepted, {rejected} rejected candidates ({stats[fam]['seconds']} s)")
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
        {"seed": seed, "n_total": len(bank), "geometries": [asdict(g) for g in bank]}, indent=1))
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


def load_or_make_bank(out_dir, n_total=400, seed=DEFAULT_SEED, preview=True):
    """Reuse data/geometry_bank/bank.json if it matches (n_total, seed), otherwise build it."""
    path = Path(out_dir) / "bank.json"
    if path.exists():
        d = json.loads(path.read_text())
        if d.get("seed") == seed and d.get("n_total") == n_total:
            return [geometry_from_dict(g) for g in d["geometries"]]
    print(f"building geometry bank: {n_total} geometries (seed {seed})")
    bank, stats = make_bank(n_total, seed)
    report = save_bank(bank, out_dir, seed, stats)
    print(f"  validation: {report['n_geometries']} geometries, {report['n_invalid']} invalid -> {out_dir}")
    if report["n_invalid"]:
        raise SystemExit(f"invalid geometries in bank: {report['invalid']}")
    if preview:
        save_previews(bank, out_dir)
    return bank


def by_family(bank):
    out = {f: [] for f in FAMILIES}
    for g in bank:
        out[g.params["family"]].append(g)
    return out


def save_previews(bank, out_dir, max_per_family=100):
    """One PNG per family with every geometry drawn (needs matplotlib; skipped otherwise)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MPoly
        from matplotlib.patches import Rectangle
    except ImportError:
        return
    for fam, geos in by_family(bank).items():
        geos = geos[:max_per_family]
        if not geos:
            continue
        cols = 10 if fam in ("cavity",) else 5
        rows = int(np.ceil(len(geos) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, (1.3 if fam != "cavity" else 2.2) * rows),
                                 squeeze=False)
        for ax, g in zip(axes.ravel(), geos):
            ax.add_patch(Rectangle((g.xs[0], g.ys[0]), g.xs[-1] - g.xs[0], g.ys[-1] - g.ys[0],
                                   fill=False, lw=0.6))
            for P in solid_polygons(g):
                ax.add_patch(MPoly(P, closed=True, color="0.25", lw=0))
            if g.inside_point:
                ax.plot(*g.inside_point, ".", color="tab:red", ms=2)
            ax.set_xlim(g.xs[0], g.xs[-1])
            ax.set_ylim(g.ys[0], g.ys[-1])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{g.name} {g.params['subtype']}", fontsize=6)
        for ax in axes.ravel()[len(geos):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(Path(out_dir) / f"preview_{fam}.png", dpi=110)
        plt.close(fig)


# ======================================================================================
# Helpers shared by the track scripts
# ======================================================================================

# Each family is written as its own dataset folder inside a track
DATASETS = {"cavity": "shapes_in_cavity", "channel": "shapes_in_channel", "airfoil": "airfoils", "step": "steps"}

FAMILY_RE_DEF = {"cavity": "U_lid * width / nu", "channel": "U_mean * channel height / nu",
                 "airfoil": "U_inf * chord / nu", "step": "U_mean * inlet height / nu"}


def add_bank_args(p, n_default=400):
    p.add_argument("--n-geometries", type=int, default=n_default,
                   help="size of the shared geometry bank (multiple of 4; 100 per family by default)")
    p.add_argument("--bank-seed", type=int, default=DEFAULT_SEED, help="geometry bank seed")
    p.add_argument("--no-sensors", action="store_true", help="skip writing nested sensor sets")
    p.add_argument("--family", nargs="*", choices=list(DATASETS.values()), metavar="DATASET",
                   help=f"run only these datasets: {', '.join(DATASETS.values())} (default: all four)")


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
    """Run a track as four separate datasets: data/<track>/<dataset>/{fields, sensors,
    openfoam_cases, manifest.json}, plus data/<track>/index.json summarising them."""
    from foam_common import run_track, write_nested_sensors
    root = Path(args.data_dir).resolve() / track
    wanted = set(args.family or DATASETS.values())
    for fam in FAMILIES:
        name = DATASETS[fam]
        fam_cases = [c for c in cases if c.tags["family"] == fam]
        if name not in wanted or not fam_cases:
            continue
        for c in fam_cases:
            c.tags["dataset"] = name
        print(f"\n=== {track} / {name} ===")
        metas = run_track(f"{track}/{name}", fam_cases, args)
        if args.list or args.dry_run:
            continue
        if metas and not args.no_sensors:
            write_nested_sensors(root / name, metas)
        man = json.loads((root / name / "manifest.json").read_text())["cases"]
        # re-read right before writing: other datasets may be running in parallel (e.g. tmux)
        index = json.loads((root / "index.json").read_text()) if (root / "index.json").exists() else {}
        index[name] = {"family": fam, "path": name, "n_cases": len(man),
                       "n_ok": sum(c["status"] != "failed" for c in man),
                       "n_converged": sum(bool(c.get("converged")) for c in man),
                       "Re_definition": FAMILY_RE_DEF[fam]}
        (root / "index.json").write_text(json.dumps(index, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--n", type=int, default=400, help="total geometries (multiple of 4)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default="data/geometry_bank")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()
    bank, stats = make_bank(args.n, args.seed)
    report = save_bank(bank, args.out, args.seed, stats)
    if not args.no_preview:
        save_previews(bank, args.out)
    print(f"{report['n_geometries']} geometries, {report['n_invalid']} invalid -> {args.out}")


if __name__ == "__main__":
    main()