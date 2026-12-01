#!/usr/bin/env python3
"""
sensors.py - random but stratified sensor layouts (5, 10, 15, 20, 25 sensors per airfoil).

For n sensors the fluid part of the domain (outside the airfoil, at least SENSOR_MARGIN from its
surface) is split into n regions of equal area - a centroidal Voronoi tessellation, computed by Lloyd
iterations on a fine sample of the fluid - and ONE sensor is drawn at random inside each region
(restricted to the inner 60 % of the region, measured from its centre, so neighbours never sit side by
side on a shared border). Every part of the field therefore gets a sensor, but the positions are random.

The draw is seeded by the airfoil's name, the sensor count and a layout seed, so each airfoil gets its
own layouts and they can be rebuilt at any time. Layouts for different counts are drawn independently;
the CFD run records the union of all of them (every probe once), at every solver time step.

Noise: for each level (1 %, 5 %) one Gaussian draw over all probes and time steps, with
sigma = level x the standard deviation of that field (u, v or p) over the whole domain at the final time.

    load_sensors(path, n, noise)   read one layout back from data/sensors/<airfoil>.npz

Usage (preview, no CFD needed)
    python sensors.py --airfoils afl_000 afl_250 --out data/sensor_layouts.png
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

import config as C
from airfoils import distance, inside


def name_seed(name):
    """Deterministic integer seed from an airfoil name."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)


def fluid_samples(P, bounds=C.DOMAIN, margin=C.SENSOR_MARGIN, n=60000):
    """A fine cell-centred lattice over the domain, keeping fluid points at least `margin` from P."""
    (x0, x1), (y0, y1) = bounds
    W, H = x1 - x0, y1 - y0
    nx = int(np.sqrt(n * W / H))
    ny = max(1, int(nx * H / W))
    gx = x0 + (np.arange(nx) + 0.5) * W / nx
    gy = y0 + (np.arange(ny) + 0.5) * H / ny
    S = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    near = (S[:, 0] > P[:, 0].min() - 2 * margin - 0.1) & (S[:, 0] < P[:, 0].max() + 2 * margin + 0.1) & \
           (S[:, 1] > P[:, 1].min() - 2 * margin - 0.1) & (S[:, 1] < P[:, 1].max() + 2 * margin + 0.1)
    keep = np.ones(len(S), bool)
    Sn = S[near]
    d, _ = distance(Sn, P)
    keep[np.flatnonzero(near)] = ~inside(Sn, P) & (d > margin)
    return S[keep]


def equal_area_regions(S, n, rng, iters=100):
    """Centroidal Voronoi tessellation of the samples S into n regions of (nearly) equal area.
    Returns (centres (n, 2), region of each sample (len(S),))."""
    from scipy.spatial import cKDTree
    # start from a random, well-spread subset (k-means++ style), then Lloyd iterations
    c = [S[rng.integers(len(S))]]
    d2 = ((S - c[0]) ** 2).sum(1)
    for _ in range(n - 1):
        c.append(S[rng.choice(len(S), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((S - c[-1]) ** 2).sum(1))
    Cn = np.array(c)
    for _ in range(iters):
        own = cKDTree(Cn).query(S)[1]
        cnt = np.bincount(own, minlength=n)
        new = np.stack([np.bincount(own, S[:, k], minlength=n) for k in range(2)], 1)
        ok = cnt > 0
        new[ok] /= cnt[ok, None]
        new[~ok] = Cn[~ok]
        moved = np.abs(new - Cn).max()
        Cn = new
        if moved < 1e-4:
            break
    return Cn, cKDTree(Cn).query(S)[1]


def stratified_layout(P, n, rng, S=None, spread=C.SENSOR_SPREAD):
    """n random sensors, one per equal-area region of the fluid. Returns (n, 2), sorted by y then x."""
    S = fluid_samples(P) if S is None else S
    Cn, own = equal_area_regions(S, n, rng)
    out = np.empty((n, 2))
    for k in range(n):
        Sk = S[own == k]
        r = np.hypot(*(Sk - Cn[k]).T)
        cand = Sk[r <= spread * r.max()] if len(Sk) > 1 else Sk
        out[k] = cand[rng.integers(len(cand))] if len(cand) else Cn[k]
    return out[np.lexsort((out[:, 0], out[:, 1]))]


def airfoil_layouts(name, P, levels=C.SENSOR_LEVELS, seed=0):
    """One layout per sensor count, and their union.
    Returns (positions (M, 2), {n: indices of that layout's sensors in positions})."""
    S = fluid_samples(P)
    layouts = {n: stratified_layout(P, n, np.random.default_rng([name_seed(name), seed, n]), S)
               for n in sorted(set(levels))}
    allp = np.concatenate(list(layouts.values()))
    pos, inv = np.unique(np.round(allp, 9), axis=0, return_inverse=True)
    idx, k = {}, 0
    for n, L in layouts.items():
        idx[n] = inv.ravel()[k:k + len(L)]
        k += len(L)
    return pos, idx


def add_noise(series, field_std, levels, name):
    """{f"{q}_noise{lvl:.2f}": noisy copy} for q in u, v, p and every non-zero level, plus the sigmas."""
    out, sigma = {}, {}
    for i, lvl in enumerate(levels):
        if not lvl:
            continue
        rng = np.random.default_rng([name_seed(name), 1000 + i])
        for q in ("u", "v", "p"):
            s = lvl * field_std[q]
            sigma.setdefault(f"{lvl:.2f}", {})[q] = s
            out[f"{q}_noise{lvl:.2f}"] = (series[q] + s * rng.standard_normal(series[q].shape)).astype(np.float32)
    return out, sigma


def load_sensors(path, n, noise=0.0):
    """The n-sensor layout of one airfoil: positions (n, 2), times (K,), u v p (K, n) at the given noise
    level, and the clean u_clean v_clean p_clean."""
    s = np.load(path)
    if n not in [int(v) for v in s["n_levels"]]:
        raise ValueError(f"{Path(path).name}: no {n}-sensor layout (have {list(s['n_levels'])})")
    idx = s[f"idx_n{n:04d}"]
    key = f"_noise{noise:.2f}" if noise else ""
    if noise and f"u{key}" not in s.files:
        raise ValueError(f"{Path(path).name}: noise level {noise} not stored")
    out = {"positions": s["positions"][idx], "times": s["times"]}
    for q in ("u", "v", "p"):
        out[q] = s[f"{q}{key}"][:, idx]
        out[f"{q}_clean"] = s[q][:, idx]
    return out


def coverage(P, pos, S=None):
    """Largest distance from any fluid point to its nearest sensor (smaller = better coverage)."""
    from scipy.spatial import cKDTree
    S = fluid_samples(P) if S is None else S
    return float(cKDTree(pos).query(S)[0].max())


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from airfoils import sample
    ap = argparse.ArgumentParser(description="Preview the stratified random sensor layouts.")
    ap.add_argument("--airfoils", nargs="+", default=["afl_000", "afl_150", "afl_399"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/sensor_layouts.png")
    a = ap.parse_args()
    levels = sorted(C.SENSOR_LEVELS)
    fig, axes = plt.subplots(len(a.airfoils), len(levels), figsize=(3.6 * len(levels), 2.3 * len(a.airfoils)),
                             squeeze=False)
    for i, name in enumerate(a.airfoils):
        af = sample(int(name.split("_")[1]))
        P = af.outline()
        S = fluid_samples(P)
        pos, idx = airfoil_layouts(name, P, levels, a.seed)
        for j, n in enumerate(levels):
            ax = axes[i, j]
            Cn, _ = equal_area_regions(S, n, np.random.default_rng([name_seed(name), a.seed, n]))
            from scipy.spatial import cKDTree                 # the regions: nearest region centre
            (x0, x1), (y0, y1) = C.DOMAIN
            X, Y = np.meshgrid(np.linspace(x0, x1, 360), np.linspace(y0, y1, 200))
            lab = cKDTree(Cn).query(np.c_[X.ravel(), Y.ravel()])[1].reshape(X.shape)
            ax.imshow(lab % 10, extent=(x0, x1, y0, y1), origin="lower", cmap="tab10", vmin=0, vmax=9,
                      alpha=0.25, interpolation="nearest")
            ax.fill(P[:, 0], P[:, 1], color="0.15")
            ax.plot(*pos[idx[n]].T, "o", ms=3.5, mfc="w", mec="k")
            ax.set_xlim(*C.DOMAIN[0])
            ax.set_ylim(*C.DOMAIN[1])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name}: {n} sensors (gap {coverage(P, pos[idx[n]], S):.2f})", fontsize=8)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f"sensor layouts -> {a.out}")


if __name__ == "__main__":
    main()
