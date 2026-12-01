#!/usr/bin/env python3
"""
airfoils.py - the 400 airfoils of the study, and the 2D geometry helpers the rest of the code uses.

Each airfoil is a random NACA 4-digit section (chord 1) at a random angle of attack, rotated about its
quarter chord, leading edge at the origin:
    m  max camber        0 with probability 0.3, else uniform 1 - 6 %
    p  camber position   uniform 0.25 - 0.55
    t  thickness         uniform 9 - 18 %
    angle of attack      uniform -4 to 12 deg (nose up)
Airfoil k is drawn from its own random stream default_rng([SEED, 2, k, attempt]), so the list is
reproducible, any airfoil can be rebuilt on its own, and adding airfoils never changes earlier ones.
(Same streams as the earlier geometry bank: afl_000 ... afl_099 are the same sections as before.)

    afl_000 ... afl_099   role "train"  (N_TRAIN = 100)
    afl_100 ... afl_399   role "test"   (N_TEST  = 300)

Usage
    python airfoils.py                       # write data/airfoils.json and data/airfoils.png
    python airfoils.py --n-test 50 --out somewhere
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import config as C

STREAM = 2   # the airfoil stream of the original geometry bank


# ======================================================================================
# NACA 4-digit sections
# ======================================================================================


def naca4(m, p, t, n=C.OUTLINE_POINTS):
    """Closed-trailing-edge NACA 4-digit outline, chord 1, leading edge at the origin, counter-clockwise
    (trailing edge -> upper surface -> leading edge -> lower surface)."""
    beta = np.linspace(0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))                        # cosine spacing: dense at both edges
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0:
        yc = dyc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.r_[np.c_[xu, yu][::-1], np.c_[xl, yl][1:-1]]


def naca_code(m, p, t):
    return f"NACA{round(m * 100)}{round(p * 10) if m > 0 else 0}{round(t * 100):02d}"


@dataclass
class Airfoil:
    name: str
    index: int
    role: str          # "train" or "test"
    code: str          # NACA designation (rounded)
    m: float
    p: float
    t: float
    aoa_deg: float

    def outline(self):
        """(n, 2) outline in the flow frame: rotated nose-up by aoa_deg about the quarter chord."""
        a = -np.deg2rad(self.aoa_deg)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = np.array([0.25, 0.0])
        return (naca4(self.m, self.p, self.t) - q) @ R.T + q

    def to_dict(self):
        return asdict(self)


def is_valid(P):
    """A usable outline: no two non-adjacent edges cross, and thick enough to be meshed."""
    A, B = P, np.roll(P, -1, 0)
    d = B - A
    r = A[None, :, :] - A[:, None, :]                     # r[i, j] = A[j] - A[i]
    den = d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (r[..., 0] * d[None, :, 1] - r[..., 1] * d[None, :, 0]) / den
        u = (r[..., 0] * d[:, None, 1] - r[..., 1] * d[:, None, 0]) / den
    n = len(P)
    i, j = np.indices((n, n))
    gap = np.abs(i - j)
    far = (gap > 1) & (gap < n - 1)                      # skip an edge and its two neighbours
    hit = far & (np.abs(den) > 1e-14) & (s > 0) & (s < 1) & (u > 0) & (u < 1)
    return (not hit.any()) and polygon_area(P) > 0.02


def sample(index, seed=C.SEED, n_train=C.N_TRAIN, max_attempts=100):
    """Airfoil number `index` (deterministic)."""
    for attempt in range(max_attempts):
        rng = np.random.default_rng([seed, STREAM, index, attempt])
        m = 0.0 if rng.random() < C.P_SYMMETRIC else float(rng.uniform(*C.CAMBER))
        p = float(rng.uniform(*C.CAMBER_POS))
        t = float(rng.uniform(*C.THICKNESS))
        aoa = float(rng.uniform(*C.AOA_DEG))
        a = Airfoil(f"afl_{index:03d}", index, "train" if index < n_train else "test", naca_code(m, p, t),
                    m, p, t, aoa)
        if is_valid(a.outline()):
            return a
    raise RuntimeError(f"no valid airfoil #{index} in {max_attempts} attempts")


def all_airfoils(n_train=C.N_TRAIN, n_test=C.N_TEST, seed=C.SEED):
    return [sample(k, seed, n_train) for k in range(n_train + n_test)]


def from_dict(d):
    return Airfoil(**{k: d[k] for k in Airfoil.__dataclass_fields__})


# ======================================================================================
# 2D geometry helpers
# ======================================================================================


def polygon_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside(Q, P):
    """Point-in-polygon test (even-odd rule) for points Q (N, 2)."""
    Q = np.asarray(Q, float)
    x, y = Q[:, 0:1], Q[:, 1:2]
    ax, ay = P[:, 0], P[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    cross = (ay > y) != (by > y)
    xint = ax + (y - ay) * (bx - ax) / np.where(by == ay, 1e-300, by - ay)
    return (cross & (x < xint)).sum(1) % 2 == 1


def distance(Q, P, chunk=20000):
    """Distance from points Q (N, 2) to the outline P, and the unit vector from the nearest outline
    point to Q (the outward normal for points outside). Returns (dist (N,), normal (N, 2))."""
    Q = np.asarray(Q, float)
    A, B = P, np.roll(P, -1, 0)
    AB = B - A
    L2 = np.maximum((AB**2).sum(1), 1e-300)
    dist, normal = np.empty(len(Q)), np.empty((len(Q), 2))
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk, None, :]
        tt = np.clip(((q - A) * AB).sum(-1) / L2, 0, 1)
        near = A + tt[..., None] * AB
        d2 = ((q - near) ** 2).sum(-1)
        k = d2.argmin(1)
        r = np.arange(len(k))
        vec = q[:, 0] - near[r, k]
        d = np.sqrt(d2[r, k])
        dist[s:s + chunk] = d
        normal[s:s + chunk] = vec / np.maximum(d, 1e-12)[:, None]
    return dist, normal


def signed_distance(Q, P):
    """Distance to the outline, negative inside the airfoil."""
    d, _ = distance(Q, P)
    return np.where(inside(Q, P), -d, d)


def sample_outline(P, n, rng=None):
    """n points spaced evenly along the outline (random start), with outward unit normals."""
    rng = np.random.default_rng(rng)
    if polygon_area(P) < 0:
        P = P[::-1]
    A, B = P, np.roll(P, -1, 0)
    seg = np.hypot(*(B - A).T)
    cum = np.r_[0, np.cumsum(seg)]
    s = (rng.random() + np.arange(n)) / n * cum[-1]
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    f = ((s - cum[k]) / seg[k])[:, None]
    pts = A[k] + f * (B[k] - A[k])
    tan = (B[k] - A[k]) / seg[k][:, None]
    return pts, np.c_[tan[:, 1], -tan[:, 0]]          # counter-clockwise outline: normal = tangent x z


# ======================================================================================
# CLI
# ======================================================================================


def save_list(airfoils, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": C.SEED, "n_train": sum(a.role == "train" for a in airfoils),
                               "n_test": sum(a.role == "test" for a in airfoils),
                               "airfoils": [a.to_dict() for a in airfoils]}, indent=1))


def preview(airfoils, out, n=40):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = airfoils[:n // 2] + airfoils[-(n // 2):] if len(airfoils) > n else airfoils
    cols = 8
    rows = -(-len(pick) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 1.2 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, a in zip(axes.ravel(), pick):
        P = a.outline()
        ax.fill(P[:, 0], P[:, 1], color="tab:blue" if a.role == "train" else "tab:orange")
        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(-0.35, 0.35)
        ax.set_aspect("equal")
        ax.set_title(f"{a.name} {a.code} {a.aoa_deg:+.1f}°", fontsize=7)
    fig.suptitle(f"{len(airfoils)} airfoils (blue: train, orange: test; first and last {len(pick) // 2})")
    fig.tight_layout()
    fig.savefig(out, dpi=90)


def main():
    ap = argparse.ArgumentParser(description="Generate the study's airfoil list.")
    ap.add_argument("--n-train", type=int, default=C.N_TRAIN)
    ap.add_argument("--n-test", type=int, default=C.N_TEST)
    ap.add_argument("--out", default="data", help="output folder")
    a = ap.parse_args()
    afs = all_airfoils(a.n_train, a.n_test)
    save_list(afs, Path(a.out) / "airfoils.json")
    preview(afs, Path(a.out) / "airfoils.png")
    t = np.array([x.t for x in afs])
    aoa = np.array([x.aoa_deg for x in afs])
    print(f"{len(afs)} airfoils ({a.n_train} train + {a.n_test} test) -> {a.out}/airfoils.json, airfoils.png")
    print(f"  symmetric {sum(x.m == 0 for x in afs)}, thickness {t.min():.3f}-{t.max():.3f}, "
          f"AoA {aoa.min():+.1f} to {aoa.max():+.1f} deg")


if __name__ == "__main__":
    main()
