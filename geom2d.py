"""
geom2d.py - 2D geometry for the combined study. Everything here is planar (x, y); nothing is
airfoil-specific, any closed outline (n, 2) works.

  polygon_distance()     distance + unit normal from points to the outline
  inside_polygon()       point-in-polygon test
  sample_outline()       points + outward normals spaced evenly along the outline
  geometry_descriptor()  fixed-size code: signed distance on a grid over the padded bounding box
  uniform_points()       n points spread evenly (deterministic) over a rectangle, outside the body
  random_uniform_points() n random points covering the field evenly: one per equal-area region
  equal_area_regions()   the equal-area split both of them use (centroidal Voronoi tessellation)
"""
from __future__ import annotations

import numpy as np


def _ccw(P):
    P = np.asarray(P, float)
    x, y = P[:, 0], P[:, 1]
    area = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return P if area > 0 else P[::-1]


def polygon_distance(Q, P, chunk=20000):
    """Distance from points Q (N, 2) to the polygon edges, and the unit vector from the nearest
    outline point to Q. Returns (dist (N,), normal (N, 2))."""
    Q = np.asarray(Q, float)
    A = np.asarray(P, float)
    B = np.roll(A, -1, 0)
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-300)
    dist = np.empty(len(Q))
    nrm = np.empty((len(Q), 2))
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk, None, :]
        t = np.clip(((q - A) * AB).sum(-1) / L2, 0, 1)
        C = A + t[..., None] * AB
        d2 = ((q - C) ** 2).sum(-1)
        j = d2.argmin(1)
        c = C[np.arange(len(q)), j]
        d = np.sqrt(d2[np.arange(len(q)), j])
        dist[s:s + chunk] = d
        nrm[s:s + chunk] = (q[:, 0] - c) / np.maximum(d, 1e-12)[:, None]
    return dist, nrm


def inside_polygon(Q, P):
    """True for points inside the polygon (even-odd rule)."""
    Q = np.asarray(Q, float)
    x, y = Q[:, 0], Q[:, 1]
    xa, ya = P[:, 0], P[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    inside = np.zeros(len(Q), bool)
    for i in range(len(P)):
        cond = (ya[i] > y) != (yb[i] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = xa[i] + (y - ya[i]) * (xb[i] - xa[i]) / (yb[i] - ya[i])
        inside ^= cond & (x < xc)
    return inside


def sample_outline(P, n, rng=None):
    """n points spaced evenly (randomly jittered if rng is given) along the outline, with outward
    unit normals."""
    P = _ccw(P)
    B = np.roll(P, -1, 0)
    seg = np.linalg.norm(B - P, axis=1)
    s = np.r_[0, np.cumsum(seg)]
    u = (np.arange(n) + (rng.random(n) if rng is not None else 0.5)) / n * s[-1]
    k = np.clip(np.searchsorted(s, u, side="right") - 1, 0, len(P) - 1)
    t = (u - s[k]) / np.maximum(seg[k], 1e-300)
    pts = P[k] + t[:, None] * (B[k] - P[k])
    e = (B[k] - P[k]) / np.maximum(seg[k], 1e-300)[:, None]
    nrm = np.c_[e[:, 1], -e[:, 0]]                    # right of a CCW edge = outward
    return pts, nrm


def geometry_descriptor(P, grid=(32, 16), pad=0.3):
    """Fixed-size code for a body outline: signed distance (negative inside) on a regular grid over
    the padded bounding box, scaled by the box diagonal, followed by the box. Same length for any
    polygon, so one network can take any body."""
    P = np.asarray(P, float)
    lo, hi = P.min(0), P.max(0)
    span = np.maximum(hi - lo, 1e-3)
    lo, hi = lo - pad * span, hi + pad * span
    gx, gy = (np.linspace(lo[k], hi[k], grid[k]) for k in range(2))
    G = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    d, _ = polygon_distance(G, P)
    d[inside_polygon(G, P)] *= -1
    diag = float(np.linalg.norm(hi - lo))
    return np.r_[np.clip(d / diag, -1, 1), lo, hi].astype(np.float32)


def _fluid_filter(P, margin):
    def fluid(G):
        if P is None:
            return G
        d, _ = polygon_distance(G, P)
        return G[~inside_polygon(G, P) & (d > margin)]
    return fluid


def _lattice(bounds, nx, ny, fluid, phase=(0.0, 0.0)):
    (x0, x1), (y0, y1) = bounds
    gx = x0 + (np.arange(nx) + 0.5 + phase[0]) * (x1 - x0) / nx
    gy = y0 + (np.arange(ny) + 0.5 + phase[1]) * (y1 - y0) / ny
    return fluid(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2))


def _start_lattice(bounds, n, fluid, phase=(0.0, 0.0)):
    """The near-square cell-centred lattice leaving the fewest fluid points >= n (exact match first)."""
    (x0, x1), (y0, y1) = bounds
    W, H = x1 - x0, y1 - y0
    best, nx = None, 1
    while nx <= 4 * np.sqrt(n * W / H) + 4:
        for ny in {max(1, int(np.floor(nx * H / W))), max(1, int(np.ceil(nx * H / W)))}:
            if nx * ny >= n and 2 / 3 <= (W / nx) / (H / ny) <= 3 / 2:
                G = _lattice(bounds, nx, ny, fluid, phase)
                if len(G) == n:
                    return G
                if len(G) > n and (best is None or len(G) < len(best)):
                    best = G
        nx += 1
    if best is None:
        raise ValueError(f"cannot place {n} points in {bounds}")
    return best


def equal_area_regions(bounds, n, P=None, margin=0.0, iters=80, phase=(0.0, 0.0)):
    """Split the fluid part of the rectangle into n regions of (nearly) equal area: a centroidal Voronoi
    tessellation by Lloyd iterations on a fine sample of the fluid region.
    Returns (centres (n, 2), samples (S, 2), region of each sample (S,))."""
    (x0, x1), (y0, y1) = bounds
    W, H = x1 - x0, y1 - y0
    fluid = _fluid_filter(P, margin)
    best = _start_lattice(bounds, n, fluid, phase)
    m = int(np.sqrt(400 * n * W / H)) + 1                    # ~400 samples per region
    S = _lattice(bounds, m, max(1, int(m * H / W)), fluid)
    C = best[np.round(np.linspace(0, len(best) - 1, n)).astype(int)].copy()
    try:
        from scipy.spatial import cKDTree
        nearest = lambda C: cKDTree(C).query(S)[1]  # noqa: E731
    except ImportError:
        nearest = lambda C: np.concatenate([((S[s:s + 4096, None] - C[None]) ** 2).sum(-1).argmin(1)  # noqa: E731
                                            for s in range(0, len(S), 4096)])
    for _ in range(iters):
        own = nearest(C)
        cnt = np.bincount(own, minlength=n)
        newC = np.stack([np.bincount(own, S[:, k], minlength=n) for k in range(2)], 1)
        ok = cnt > 0
        newC[ok] /= cnt[ok, None]
        newC[~ok] = C[~ok]
        moved = np.abs(newC - C).max()
        C = newC
        if moved < 1e-4 * max(W, H):
            break
    return C, S, nearest(C)


def uniform_points(bounds, n, P=None, margin=0.0, seed=0, iters=80):
    """n points spread evenly (deterministically) over the rectangle bounds = ((x0, x1), (y0, y1)),
    outside the body P and at least `margin` from its outline: an exact lattice if one fits, else the
    centres of n equal-area regions. seed > 0 shifts the starting lattice. Returns (n, 2)."""
    phase = (0.0, 0.0) if not seed else np.random.default_rng([seed, 4242]).uniform(-0.5, 0.5, 2)
    fluid = _fluid_filter(P, margin)
    G = _start_lattice(bounds, n, fluid, phase)
    if len(G) == n:
        return G
    C, _, _ = equal_area_regions(bounds, n, P, margin, iters, phase)
    return C[np.lexsort((C[:, 0], C[:, 1]))]


def random_uniform_points(bounds, n, P=None, margin=0.0, rng=None, spread=0.6):
    """n RANDOM points that still cover the whole field evenly (stratified sampling).

    The fluid part of the rectangle (outside the body, `margin` from its outline) is split into n
    equal-area regions and one point is drawn at random inside each region, so every part of the field
    gets a sensor but the exact positions are random. The draw is restricted to the inner `spread`
    fraction of each region (by distance from its centre) so two neighbours never end up side by side
    on a shared border; spread = 1 allows the whole region. Returns (n, 2) in raster order."""
    rng = np.random.default_rng(rng)
    C, S, own = equal_area_regions(bounds, n, P, margin)
    out = np.empty((n, 2))
    for k in range(n):
        Sk = S[own == k]
        r = np.hypot(*(Sk - C[k]).T)
        cand = Sk[r <= spread * r.max()] if len(Sk) > 1 else Sk
        out[k] = cand[rng.integers(len(cand))] if len(cand) else C[k]
    return out[np.lexsort((out[:, 0], out[:, 1]))]
