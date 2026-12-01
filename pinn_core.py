#!/usr/bin/env python3
"""
pinn_core.py - shared PINN engine for the flow-reconstruction experiments.

Used by three track scripts (keep all of them next to foam_common.py):
    pinn_trackb.py     Track B  - per-case reconstruction across the four geometry datasets
    pinn_trackc.py     Track C  - Reynolds-conditioned PINN per geometry, evaluated on hold-out Re
    pinn_combined.py   Track A-B-C-D - Re-conditioned PINNs swept over sensor count x noise,
                       summarised by family x geometry split x Re split

Physics (nondimensional data, kinematic pressure, nu = U_ref * L_ref / Re from each case's meta):
    u u_x + v u_y + p_x - nu (u_xx + u_yy) = 0
    u v_x + v v_y + p_y - nu (v_xx + v_yy) = 0
    u_x + v_y = 0                         (exact with --formulation streamfunction)
Training points: nested sensor sets (sensors/<case>.npz), OpenFOAM boundary face centres
(lid/inlet profiles, no-slip walls and bodies, outlet p = 0, slip sides v = 0), and the mesh cell
centres as collocation points (their values are never used). Evaluation is against the full CFD field.

This file can also render a training movie for a finished run that has snapshots:
    python pinn_core.py animate --run results/<track>/<dataset>/<run> --field Umag vorticity
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import load_sensor_set  # noqa: E402

# ======================================================================================
# Data
# ======================================================================================


class Case:
    """One CFD case: dense field, boundary targets, sensors."""

    def __init__(self, dataset: Path, name: str):
        d = np.load(dataset / "fields" / f"{name}.npz")
        self.name = name
        self.meta = json.loads(d["meta"].item())
        self.x, self.y = d["x"], d["y"]
        self.u, self.v, self.p = d["u"], d["v"], d["p"]
        self.nu = float(self.meta["nu"])
        self.Re = float(self.meta["Re"])
        self.tags = self.meta.get("tags", {})
        self.dataset = Path(dataset)
        self.sensor_file = self.dataset / "sensors" / f"{name}.npz"
        self.h = 1.0 / float(self.meta["geometry"]["density"])

        U = float(self.meta["U_ref"])
        uv_xy, uv_val, p0_xy, v0_xy = [], [], [], []
        for k in d.files:
            m = re.match(r"bnd_(\w+)_x$", k)
            if not m:
                continue
            name_p = m.group(1)
            xy = np.c_[d[f"bnd_{name_p}_x"], d[f"bnd_{name_p}_y"]]
            if name_p in ("lid", "inlet"):
                ub = d[f"bnd_{name_p}_u"] if f"bnd_{name_p}_u" in d.files else np.full(len(xy), U)
                uv_xy.append(xy)
                uv_val.append(np.c_[ub, np.zeros(len(xy))])
            elif name_p == "outlet":
                p0_xy.append(xy)
            elif name_p == "sides":
                v0_xy.append(xy)
            else:  # walls, obstacle: no-slip
                uv_xy.append(xy)
                uv_val.append(np.zeros((len(xy), 2)))
        cat = lambda a, w: np.concatenate(a) if a else np.zeros((0, w))  # noqa: E731
        self.bc_uv_xy, self.bc_uv_val = cat(uv_xy, 2), cat(uv_val, 2)
        self.bc_p0_xy, self.bc_v0_xy = cat(p0_xy, 2), cat(v0_xy, 2)

    def sensors(self, n, strategy, seed, noise):
        """Nested sets (Tracks B/C/ABCD: sensors/<case>.npz) or, if absent, Track A's independent
        sets (sparse/<case>/<strategy>_nXXXX_noiseY.YY_seedZ.npz)."""
        if self.sensor_file.exists():
            return load_sensor_set(self.sensor_file, n, strategy, seed, noise)
        f = self.independent_sensor_file(n, strategy, seed, noise)
        if not f.exists():
            raise FileNotFoundError(f"no sensor set {f} (Track A stores only the generated grid of "
                                    f"n / noise / strategy / seed - see trackA_sparse_data.py)")
        d = np.load(f)
        return {k: d[k] for k in ("idx", "x", "y", "u", "v", "p", "u_clean", "v_clean", "p_clean")}

    def independent_sensor_file(self, n, strategy, seed, noise):
        return self.dataset / "sparse" / self.name / f"{strategy}_n{n:04d}_noise{noise:.2f}_seed{seed}.npz"


def manifest_cases(dataset: Path, split=None, geometry=None, converged_only=True):
    cases = json.loads((dataset / "manifest.json").read_text())["cases"]
    out = []
    for c in cases:
        if c["status"] == "failed" or (converged_only and not c.get("converged")):
            continue
        tags = c.get("tags", {})
        if split and tags.get("split") != split and tags.get("geom_split") != split:
            continue
        if geometry and tags.get("geometry") != geometry:
            continue
        out.append(c["case"])
    return sorted(out)


# ======================================================================================
# Network and physics
# ======================================================================================


class PINN(nn.Module):
    """MLP on normalized inputs (x, y[, log Re]); optional Fourier features on (x, y)."""

    def __init__(self, lo, hi, n_out, width=128, depth=6, fourier_sigma=0.0, n_fourier=64, seed=0):
        super().__init__()
        lo, hi = torch.as_tensor(lo, dtype=torch.get_default_dtype()), torch.as_tensor(hi, dtype=torch.get_default_dtype())
        self.register_buffer("center", (lo + hi) / 2)
        self.register_buffer("halfwidth", torch.clamp((hi - lo) / 2, min=1e-8))
        n_in = len(lo)
        if fourier_sigma > 0:
            g = torch.Generator().manual_seed(seed)
            B = torch.randn(2, n_fourier, generator=g) * fourier_sigma
            self.register_buffer("B", B.to(torch.get_default_dtype()))
            first = 2 * n_fourier + (n_in - 2)
        else:
            self.B = None
            first = n_in
        layers, w = [], first
        for _ in range(depth):
            layers += [nn.Linear(w, width), nn.Tanh()]
            w = width
        layers.append(nn.Linear(w, n_out))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, X):
        Z = (X - self.center) / self.halfwidth
        if self.B is not None:
            proj = math.pi * Z[:, :2] @ self.B
            Z = torch.cat([torch.sin(proj), torch.cos(proj), Z[:, 2:]], dim=1)
        return self.net(Z)


def _grad(f, X):
    return torch.autograd.grad(f, X, torch.ones_like(f), create_graph=True)[0]


def uvp(model, X, formulation):
    if not X.requires_grad:
        X = X.requires_grad_(True)
    out = model(X)
    if formulation == "primitive":
        return out[:, 0], out[:, 1], out[:, 2]
    g = _grad(out[:, 0], X)            # stream function: u = psi_y, v = -psi_x
    return g[:, 1], -g[:, 0], out[:, 1]


def ns_residuals(model, X, nu, formulation):
    X = X.requires_grad_(True)
    u, v, p = uvp(model, X, formulation)
    gu, gv, gp = _grad(u, X), _grad(v, X), _grad(p, X)
    u_x, u_y, v_x, v_y = gu[:, 0], gu[:, 1], gv[:, 0], gv[:, 1]
    u_xx, u_yy = _grad(u_x, X)[:, 0], _grad(u_y, X)[:, 1]
    v_xx, v_yy = _grad(v_x, X)[:, 0], _grad(v_y, X)[:, 1]
    r_x = u * u_x + v * u_y + gp[:, 0] - nu * (u_xx + u_yy)
    r_y = u * v_x + v * v_y + gp[:, 1] - nu * (v_xx + v_yy)
    return r_x, r_y, u_x + v_y


# ======================================================================================
# Training problem: tensors for sensors / boundaries / collocation (any number of cases)
# ======================================================================================


def densify_boundary(xy, vals, rounds):
    """Improved boundary sampling: insert a point halfway between each boundary point and its nearest
    neighbour (values averaged), `rounds` times - roughly doubling the density each round. Pairs further
    apart than 1.5x the median spacing (e.g. across a thin trailing edge or between patches) are skipped."""
    if rounds <= 0 or len(xy) < 3:
        return xy, vals
    from scipy.spatial import cKDTree
    for _ in range(rounds):
        d, j = cKDTree(xy).query(xy, k=2)
        d, j = d[:, 1], j[:, 1]
        i = np.arange(len(xy))
        keep = (d < 1.5 * np.median(d)) & (i < j)
        pairs = {(a, b) for a, b in zip(i[keep], j[keep])}
        # also the mutual-nearest pairs seen from the other side
        keep2 = (d < 1.5 * np.median(d)) & (i > j)
        pairs |= {(b, a) for a, b in zip(i[keep2], j[keep2])}
        if not pairs:
            break
        a, b = np.array(sorted(pairs)).T
        xy = np.r_[xy, 0.5 * (xy[a] + xy[b])]
        vals = np.r_[vals, 0.5 * (vals[a] + vals[b])]
    return xy, vals


class Problem:
    """Stacks points from one or more cases. Inputs are (x, y) or, if parametric, (x, y, log Re)."""

    def __init__(self, cases, data_cases, args, device, parametric):
        self.parametric = parametric
        dt = torch.get_default_dtype()
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731

        def with_re(xy, case):
            if not parametric:
                return xy
            return np.c_[xy, np.full(len(xy), math.log(case.Re))]

        S_X, S_uv, S_p, self.sensor_idx = [], [], [], {}
        for c in data_cases:
            s = c.sensors(args.n, args.strategy, args.seed, args.noise)
            S_X.append(with_re(np.c_[s["x"], s["y"]], c))
            S_uv.append(np.c_[s["u"], s["v"]])
            S_p.append(s["p"])
            self.sensor_idx[c.name] = s["idx"]
        self.S_X = T(np.concatenate(S_X)) if S_X else None
        self.S_uv = T(np.concatenate(S_uv)) if S_uv else None
        self.S_p = T(np.concatenate(S_p)) if S_p else None

        refine = int(getattr(args, "bnd_refine", 0) or 0)

        def stack(attr, val_attr=None):
            X, V = [], []
            for c in cases:
                xy = getattr(c, attr)
                if len(xy):
                    vals = getattr(c, val_attr) if val_attr else np.zeros((len(xy), 0))
                    xy, vals = densify_boundary(xy, vals, refine)          # improved boundary sampling
                    X.append(with_re(xy, c))
                    V.append(vals)
            if not X:
                return None, None, None
            Xn, Vn = np.concatenate(X), np.concatenate(V)
            return T(Xn), (T(Vn) if val_attr else None), (Xn, Vn)

        self.B_uv_X, self.B_uv, uv_np = stack("bc_uv_xy", "bc_uv_val")
        self.B_p0_X, _, _ = stack("bc_p0_xy")
        self.B_v0_X, _, _ = stack("bc_v0_xy")

        C_X, C_nu = [], []
        for c in cases:
            C_X.append(with_re(np.c_[c.x, c.y], c))
            C_nu.append(np.full(len(c.x), c.nu))
        C_np = np.concatenate(C_X)
        self.C_X, self.C_nu = T(C_np), T(np.concatenate(C_nu))
        # distance of every collocation point to the nearest no-slip boundary point (walls / bodies),
        # and to its nearest collocation neighbour (local mesh spacing) - used by the samplers
        self.C_wall_d = np.full(len(C_np), np.inf)
        if uv_np is not None:
            from scipy.spatial import cKDTree
            ns = np.all(np.abs(uv_np[1]) < 1e-12, axis=1)
            if ns.any():
                self.C_wall_d = cKDTree(uv_np[0][ns]).query(C_np)[0]
        if len(C_np) > 1:
            from scipy.spatial import cKDTree
            self.C_spacing = cKDTree(C_np[:, :2]).query(C_np[:, :2], k=2)[0][:, 1]
        else:
            self.C_spacing = np.ones(len(C_np))
        self.n_sensors_pts = 0 if self.S_X is None else len(self.S_X)

        allX = torch.cat([t for t in (self.C_X, self.B_uv_X, self.B_p0_X, self.B_v0_X) if t is not None])
        pad = 0.02 * (allX.max(0).values - allX.min(0).values)
        self.lo, self.hi = (allX.min(0).values - pad).cpu(), (allX.max(0).values + pad).cpu()


def loss_terms(model, P, args, colloc_idx):
    terms = {}
    if P.S_X is not None:
        u, v, p = uvp(model, P.S_X.clone(), args.formulation)
        l = ((u - P.S_uv[:, 0]) ** 2 + (v - P.S_uv[:, 1]) ** 2).mean()
        if args.use_pressure:
            l = l + ((p - P.S_p) - (p - P.S_p).mean()).pow(2).mean()  # pressure up to a constant
        terms["data"] = l
    bc = 0.0
    if P.B_uv_X is not None:
        u, v, _ = uvp(model, P.B_uv_X.clone(), args.formulation)
        bc = bc + ((u - P.B_uv[:, 0]) ** 2 + (v - P.B_uv[:, 1]) ** 2).mean()
    if P.B_p0_X is not None:
        _, _, p = uvp(model, P.B_p0_X.clone(), args.formulation)
        bc = bc + (p ** 2).mean()
    if P.B_v0_X is not None:
        _, v, _ = uvp(model, P.B_v0_X.clone(), args.formulation)
        bc = bc + (v ** 2).mean()
    terms["bc"] = bc
    X = P.C_X[colloc_idx].clone()
    rx, ry, rc = ns_residuals(model, X, P.C_nu[colloc_idx], args.formulation)
    terms["pde"] = (rx ** 2 + ry ** 2).mean() + (0.0 if args.formulation == "streamfunction" else (rc ** 2).mean())
    return terms


def _f(v):
    return float(v.detach()) if torch.is_tensor(v) else float(v)


def grad_stats(model, terms):
    """Max and mean |dL/dtheta| for each loss term (for adaptive weights and diagnostics)."""
    params = [p for p in model.parameters() if p.requires_grad]
    out = {}
    for k, l in terms.items():
        if not torch.is_tensor(l) or not l.requires_grad:
            continue
        g = torch.autograd.grad(l, params, retain_graph=True, allow_unused=True)
        flat = torch.cat([gi.abs().flatten() for gi in g if gi is not None])
        out[k] = (flat.max().item(), flat.mean().item())
    return out


# ======================================================================================
# Mitigation machinery: collocation samplers (near-wall, RAR) and NTK loss weights
# ======================================================================================


class CollocSampler:
    """Draws collocation batches.
      uniform                      default
      near-wall (improved boundary sampling)   P ~ 1 + alpha exp(-d_wall / delta)
      RAR (residual-adaptive refinement, Lu et al. 2021; RAR-D, Wu et al. 2023): every
          --rar-every iterations the PDE residual is evaluated on every collocation point and
          (a) the sampling density is set to  P ~ base x (r^k / E[r^k] + c), and
          (b) --rar-add new points are inserted around the highest-residual points (jittered within
              0.4 x the local mesh spacing), so the refinement grows the training set where the
              network violates the equations most."""

    def __init__(self, P, args, gen):
        self.P, self.args, self.gen = P, args, gen
        a = float(getattr(args, "near_wall_alpha", 0.0) or 0.0)
        dl = float(getattr(args, "near_wall_delta", 0.05) or 0.05)
        d = np.where(np.isfinite(P.C_wall_d), P.C_wall_d, 1e9)
        self.base = 1.0 + a * np.exp(-d / dl) if a > 0 else np.ones(len(d))
        self.rar_w = np.ones(len(d))
        self.n_added = 0
        self._update()

    def _update(self):
        w = self.base * self.rar_w
        self.prob = torch.as_tensor(w / w.sum(), dtype=torch.float64)
        self.uniform = bool(np.allclose(w, w[0]))

    def draw(self, n):
        nC = len(self.P.C_X)
        if self.uniform:
            if nC <= n:
                return torch.arange(nC, device=self.P.C_X.device)
            return torch.randint(0, nC, (n,), generator=self.gen).to(self.P.C_X.device)
        return torch.multinomial(self.prob, n, replacement=True, generator=self.gen).to(self.P.C_X.device)

    def residuals(self, model, chunk=8192):
        P, out = self.P, []
        for s in range(0, len(P.C_X), chunk):
            X = P.C_X[s:s + chunk].detach().clone()
            rx, ry, rc = ns_residuals(model, X, P.C_nu[s:s + chunk], self.args.formulation)
            out.append(torch.sqrt(rx ** 2 + ry ** 2 + rc ** 2).detach().cpu().numpy())
        return np.concatenate(out)

    def refine(self, model):
        """One RAR step. Returns a dict for the training log."""
        a = self.args
        r = self.residuals(model)
        k, c = float(getattr(a, "rar_k", 2.0)), float(getattr(a, "rar_c", 1.0))
        rk = r ** k
        self.rar_w = rk / max(rk.mean(), 1e-30) + c
        n_add = int(getattr(a, "rar_add", 0) or 0)
        cap = int(getattr(a, "rar_max_added", 20000) or 0)
        n_add = max(0, min(n_add, cap - self.n_added))
        if n_add:
            P = self.P
            top = np.argsort(r)[-n_add:]
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=self.gen)))
            h = 0.4 * P.C_spacing[top]
            Xc = P.C_X[top].detach().cpu().numpy().copy()
            Xc[:, 0] += rng.uniform(-1, 1, n_add) * h
            Xc[:, 1] += rng.uniform(-1, 1, n_add) * h
            dev, dt = P.C_X.device, P.C_X.dtype
            P.C_X = torch.cat([P.C_X, torch.as_tensor(Xc, dtype=dt, device=dev)])
            P.C_nu = torch.cat([P.C_nu, P.C_nu[torch.as_tensor(top, device=dev)]])
            P.C_wall_d = np.r_[P.C_wall_d, P.C_wall_d[top]]
            P.C_spacing = np.r_[P.C_spacing, P.C_spacing[top]]
            self.base = np.r_[self.base, self.base[top]]
            self.rar_w = np.r_[self.rar_w, self.rar_w[top]]
            self.n_added += n_add
        self._update()
        top10 = np.sort(r)[-max(1, len(r) // 10):]
        return {"rar_res_mean": float(r.mean()), "rar_top10_share": float((top10 ** 2).sum() / max((r ** 2).sum(), 1e-30)),
                "rar_points_added": self.n_added}


def ntk_traces(model, P, args, gen, m=32):
    """Per-term mean NTK trace, tr(K_k)/n_k = E_i ||d r_i / d theta||^2, estimated on m random points
    per term (Wang, Yu & Perdikaris 2022, 'When and why PINNs fail to train: an NTK perspective')."""
    params = [p for p in model.parameters() if p.requires_grad]

    def sq_norm(r):
        g = torch.autograd.grad(r, params, retain_graph=True, allow_unused=True)
        return sum(float((x ** 2).sum()) for x in g if x is not None)

    def pick(X, n):
        return torch.randint(0, len(X), (min(n, len(X)),), generator=gen).to(X.device)

    tr = {}
    if P.S_X is not None:
        X = P.S_X[pick(P.S_X, m)].clone()
        u, v, _ = uvp(model, X, args.formulation)
        tr["data"] = float(np.mean([sq_norm(u[i]) + sq_norm(v[i]) for i in range(len(X))]))
    vals = []
    for Xb, comps in ((P.B_uv_X, (0, 1)), (P.B_p0_X, (2,)), (P.B_v0_X, (1,))):
        if Xb is None:
            continue
        X = Xb[pick(Xb, max(4, m // 3))].clone()
        out = uvp(model, X, args.formulation)
        vals += [sum(sq_norm(out[c][i]) for c in comps) for i in range(len(X))]
    if vals:
        tr["bc"] = float(np.mean(vals))
    idx = pick(P.C_X, m)
    rx, ry, rc = ns_residuals(model, P.C_X[idx].clone(), P.C_nu[idx], args.formulation)
    use_c = args.formulation != "streamfunction"
    tr["pde"] = float(np.mean([sq_norm(rx[i]) + sq_norm(ry[i]) + (sq_norm(rc[i]) if use_c else 0.0)
                               for i in range(len(idx))]))
    return tr


def ntk_weights(traces, base):
    """lambda_k = sum_j tr_j / tr_k (x the user's base weight): terms whose NTK block is small - the ones
    gradient descent would learn slowly - are boosted so all terms converge at similar rates."""
    total = sum(traces.values())
    return {k: base.get(k, 1.0) * total / max(t, 1e-30) for k, t in traces.items()}


# ======================================================================================
# Prediction / evaluation
# ======================================================================================


def predict(model, case, formulation, parametric, device, chunk=8192, residual=True):
    dt = torch.get_default_dtype()
    XY = np.c_[case.x, case.y]
    if parametric:
        XY = np.c_[XY, np.full(len(XY), math.log(case.Re))]
    U, V, Pp, R = [], [], [], []
    for s in range(0, len(XY), chunk):
        X = torch.as_tensor(XY[s:s + chunk], dtype=dt, device=device)
        if residual:
            rx, ry, rc = ns_residuals(model, X, case.nu, formulation)
            R.append(torch.sqrt(rx ** 2 + ry ** 2 + rc ** 2).detach().cpu().numpy())
        u, v, p = uvp(model, X.detach().clone(), formulation)
        U.append(u.detach().cpu().numpy())
        V.append(v.detach().cpu().numpy())
        Pp.append(p.detach().cpu().numpy())
    return np.concatenate(U), np.concatenate(V), np.concatenate(Pp), (np.concatenate(R) if R else None)


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1e-12))


def evaluate(case, up, vp, pp, res, sensor_idx=None, fail_threshold=0.1):
    mag_t, mag_p = np.hypot(case.u, case.v), np.hypot(up, vp)
    pt, pq = case.p - case.p.mean(), pp - pp.mean()
    m = {"rel_l2_u": rel_l2(up, case.u), "rel_l2_v": rel_l2(vp, case.v),
         "rel_l2_Umag": rel_l2(mag_p, mag_t), "rel_l2_p": rel_l2(pq, pt),
         "max_abs_err_Umag": float(np.abs(mag_p - mag_t).max())}
    if sensor_idx is not None and len(sensor_idx):
        mask = np.ones(len(case.u), bool)
        mask[sensor_idx] = False
        m["rel_l2_Umag_unseen"] = rel_l2(mag_p[mask], mag_t[mask])
    if res is not None:
        m["pde_residual_mean"] = float(res.mean())
        m["pde_residual_p95"] = float(np.percentile(res, 95))
    m["failed"] = bool(m["rel_l2_Umag"] > fail_threshold)
    return m


# ======================================================================================
# Training loop
# ======================================================================================


def train(model, P, args, monitor=None, snapshot=None):
    """Adam (+ optional L-BFGS). monitor(model) -> dict of metrics logged every --log-every;
    snapshot(model, iteration, phase, losses) records the predicted field (for the training movie)."""
    weights = {"data": args.w_data, "bc": args.w_bc, "pde": args.w_pde}
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gamma = (args.lr_final / args.lr) ** (1.0 / max(args.iters, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    history, t0 = [], time.time()
    snap_every = getattr(args, "snapshot_every", 0)
    sampler = CollocSampler(P, args, gen)
    use_rar = bool(getattr(args, "rar", False))
    rar_every = int(getattr(args, "rar_every", 1000) or 1000)
    use_ntk = bool(getattr(args, "ntk", False))
    ntk_every = int(getattr(args, "ntk_every", 1000) or 1000)
    base_w = dict(weights)
    extra = {}                      # latest RAR / NTK numbers, added to the log rows

    def batch():
        return sampler.draw(args.batch)

    if snapshot:
        snapshot(model, 0, "init", {k: _f(v) for k, v in loss_terms(model, P, args, batch()).items()})

    for it in range(1, args.iters + 1):
        if use_rar and it % rar_every == 0:
            extra.update(sampler.refine(model))
        if use_ntk and (it == 1 or it % ntk_every == 0):
            tr = ntk_traces(model, P, args, gen)
            new = ntk_weights(tr, base_w)
            for k, v in new.items():        # smoothed, like the annealing scheme
                weights[k] = v if it == 1 else 0.5 * weights[k] + 0.5 * v
            extra.update({f"ntk_trace_{k}": v for k, v in tr.items()})
        terms = loss_terms(model, P, args, batch())
        log_now = it == 1 or it % args.log_every == 0 or it == args.iters
        adapt_now = args.adaptive and not use_ntk and it % args.adapt_every == 0
        gstats = grad_stats(model, terms) if (log_now or adapt_now) else {}
        if adapt_now and "pde" in gstats:  # learning-rate annealing (Wang, Teng & Perdikaris 2021)
            gmax = gstats["pde"][0]
            for k in ("data", "bc"):
                if k in gstats and gstats[k][1] > 0:
                    weights[k] = 0.9 * weights[k] + 0.1 * (gmax / gstats[k][1])
        loss = sum(weights[k] * v for k, v in terms.items() if torch.is_tensor(v))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            history.append({"iter": it, "note": "non-finite loss - stopped"})
            break
        if snapshot and (it % snap_every == 0 or it == args.iters):
            snapshot(model, it, "adam", {k: _f(v) for k, v in terms.items()})
        if log_now:
            row = {"iter": it, "time_s": round(time.time() - t0, 1), "loss": loss.item(),
                   **{f"L_{k}": _f(v) for k, v in terms.items()},
                   **{f"w_{k}": weights[k] for k in terms},
                   **{f"gmean_{k}": g[1] for k, g in gstats.items()},
                   "lr": sched.get_last_lr()[0], **extra}
            if monitor:
                row.update(monitor(model))
            history.append(row)
            print("  " + "  ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in row.items() if k in ("iter", "loss", "L_data", "L_bc", "L_pde")
                                   or k.startswith("err")), flush=True)

    if args.lbfgs > 0:
        if use_rar:
            extra.update(sampler.refine(model))
        nC = len(P.C_X)
        if nC > args.lbfgs_points or not sampler.uniform:
            # fixed collocation subset for the deterministic L-BFGS phase (drawn with the same
            # near-wall / residual-adaptive density as the Adam batches)
            idx = sampler.draw(args.lbfgs_points)
        else:
            idx = torch.arange(nC, device=P.C_X.device)
        # with snapshots, L-BFGS runs in short chunks (its state carries over) so the movie shows it too
        chunk = min(args.lbfgs, max(10, snap_every // 10)) if snapshot else args.lbfgs
        lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=chunk, history_size=50,
                               line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            lb.zero_grad()
            t = loss_terms(model, P, args, idx)
            l = sum(weights[k] * v for k, v in t.items() if torch.is_tensor(v))
            l.backward()
            return l
        done = 0
        while done < args.lbfgs:
            lb.param_groups[0]["max_iter"] = min(chunk, args.lbfgs - done)
            lb.step(closure)
            n = lb.state[lb._params[0]].get("n_iter", done)
            if n <= done:   # converged / no further progress
                break
            done = n
            if snapshot:
                snapshot(model, args.iters + done, "lbfgs",
                         {k: _f(v) for k, v in loss_terms(model, P, args, idx).items()})
        terms = loss_terms(model, P, args, idx)
        row = {"iter": args.iters + done, "time_s": round(time.time() - t0, 1), "phase": "lbfgs",
               **{f"L_{k}": _f(v) for k, v in terms.items()}}
        if monitor:
            row.update(monitor(model))
        history.append(row)
        print("  after L-BFGS: " + "  ".join(f"{k}={v:.3g}" for k, v in row.items()
                                              if isinstance(v, float) and k != "time_s"), flush=True)
    return history, weights


class SnapshotRecorder:
    """Records the predicted (u, v, p, PDE residual) on every cell of each case during training."""

    def __init__(self, cases, formulation, parametric, device):
        self.cases, self.formulation, self.parametric, self.device = cases, formulation, parametric, device
        self.iters, self.phase, self.losses = [], [], []
        self.fields = {c.name: {"u": [], "v": [], "p": [], "r": []} for c in cases}
        self.sensor_idx = {}

    def __call__(self, model, it, phase, losses=None):
        for c in self.cases:
            u, v, p, r = predict(model, c, self.formulation, self.parametric, self.device)
            f = self.fields[c.name]
            for k, a in (("u", u), ("v", v), ("p", p), ("r", r)):
                f[k].append(a.astype(np.float32))
        self.iters.append(it)
        self.phase.append(phase)
        self.losses.append(losses or {})

    def save(self, path):
        arrays = {"iters": np.array(self.iters), "phase": np.array(self.phase)}
        for k in sorted({k for l in self.losses for k in l}):
            arrays[f"loss_{k}"] = np.array([l.get(k, np.nan) for l in self.losses])
        for name, f in self.fields.items():
            for q, lst in f.items():
                arrays[f"{q}__{name}"] = np.stack(lst)
        for name, idx in self.sensor_idx.items():
            arrays[f"sensors__{name}"] = np.asarray(idx)
        np.savez_compressed(path, **arrays)


# ======================================================================================
# Output
# ======================================================================================


def save_history(path, history):
    keys = sorted({k for r in history for k in r}, key=lambda k: (k != "iter", k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(history)


# ---- sharding: split a sweep over parallel jobs (Slurm arrays) -------------------------------
# Each shard (apply_shard) or tagged job (environment PINN_LOG_TAG, e.g. "task3") appends to its own
# summary/log file - summary_single.task3.csv - so parallel jobs never write the same file; readers merge them.
SHARD_SUFFIX = f".{os.environ['PINN_LOG_TAG']}" if os.environ.get("PINN_LOG_TAG") else ""


def parse_shard(spec):
    try:
        k, n = (int(v) for v in str(spec).split("/"))
    except ValueError:
        raise SystemExit(f"--shard must look like K/N (e.g. 0/8), got {spec!r}")
    if not 0 <= k < n:
        raise SystemExit(f"--shard {spec}: K must be in 0..N-1")
    return k, n


def apply_shard(items, spec):
    """Every N-th item starting at K for --shard K/N. Also makes this process append to
    shard-specific summary files, so parallel shards never write the same file."""
    global SHARD_SUFFIX
    if not spec:
        return items
    k, n = parse_shard(spec)
    if n > 1:
        SHARD_SUFFIX = f".shard{k}of{n}"
    return items[k::n]


def summary_variants(path):
    """The summary/log file and its shard variants, oldest first."""
    path = Path(path)
    files = [path] if path.exists() else []
    files += [f for f in path.parent.glob(f"{path.stem}.*{path.suffix}") if f.is_file()]
    return sorted(files, key=lambda f: f.stat().st_mtime)


def append_summary(path, row):
    path = Path(path)
    if SHARD_SUFFIX:
        path = path.with_name(f"{path.stem}{SHARD_SUFFIX}{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def plot_case(path, case, up, vp, res, sensors_xy, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
    except ImportError:
        return
    tri = mtri.Triangulation(case.x, case.y)
    t = tri.triangles
    edge = np.max([np.hypot(case.x[t[:, a]] - case.x[t[:, b]], case.y[t[:, a]] - case.y[t[:, b]])
                   for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    tri.set_mask(edge > 3 * case.h)  # don't draw across bodies / steps
    mt, mp = np.hypot(case.u, case.v), np.hypot(up, vp)
    panels = [("CFD |U|", mt, "viridis"), ("PINN |U|", mp, "viridis"),
              ("| |U|_PINN - |U|_CFD |", np.abs(mp - mt), "magma"), ("PDE residual", res, "magma")]
    W, H = np.ptp(case.x), np.ptp(case.y)
    if W / H > 2:   # long channels / steps: stack the four panels
        fig, axes = plt.subplots(4, 1, figsize=(11, 4 * 10 * H / W + 2))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(11, 10 * H / W + 1.5))
    shared = np.linspace(0, max(mt.max(), mp.max(), 1e-12), 61)
    for ax, (name, val, cmap) in zip(np.ravel(axes), panels):
        cs = ax.tricontourf(tri, val, shared if name in ("CFD |U|", "PINN |U|") else 60, cmap=cmap)
        fig.colorbar(cs, ax=ax, shrink=0.8)
        if name == "CFD |U|" and sensors_xy is not None:
            ax.plot(sensors_xy[:, 0], sensors_xy[:, 1], "w.", ms=3)
        ax.set_title(name, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_history(path, history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    h = [r for r in history if "L_pde" in r and r.get("phase") != "lbfgs"]
    if not h:
        return
    it = [r["iter"] for r in h]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for k in ("L_data", "L_bc", "L_pde"):
        if k in h[0]:
            ax[0].semilogy(it, [r[k] for r in h], label=k[2:])
    ax[0].set_xlabel("iteration")
    ax[0].set_title("loss terms")
    ax[0].legend()
    errs = [k for k in h[0] if k.startswith("err")]
    for k in errs:
        ax[1].semilogy(it, [r[k] for r in h], label=k[4:])
    for k in ("gmean_data", "gmean_bc", "gmean_pde"):
        if k in h[0]:
            ax[1].semilogy(it, [r.get(k, np.nan) for r in h], "--", label=f"mean|grad| {k[6:]}")
    ax[1].set_xlabel("iteration")
    ax[1].set_title("error vs CFD / gradient norms")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make_model(P, args, n_out):
    return PINN(P.lo, P.hi, n_out, args.width, args.depth, args.fourier, seed=args.seed).to(P.C_X.device)



# ======================================================================================
# Training movie: watch the network reconstruct the flow, CFD-style
# ======================================================================================

FIELD_LABEL = {"Umag": "|U|", "u": "u", "v": "v", "p": "p (mean removed)", "vorticity": "vorticity"}


def _solids(meta):
    """Body polygons + removed-block rectangles from the stored geometry."""
    g = meta["geometry"]
    polys = [np.asarray(b["polygon"], float) for b in g.get("bodies", [])]
    for i, j in g.get("removed", []):
        x0, x1, y0, y1 = g["xs"][i], g["xs"][i + 1], g["ys"][j], g["ys"][j + 1]
        polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    return polys


def _masked_tri(case):
    import matplotlib.tri as mtri
    tri = mtri.Triangulation(case.x, case.y)
    t = tri.triangles
    edge = np.max([np.hypot(case.x[t[:, a]] - case.x[t[:, b]], case.y[t[:, a]] - case.y[t[:, b]])
                   for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    tri.set_mask(edge > 3 * case.h)
    return tri


def _field(tri, u, v, p, field):
    import matplotlib.tri as mtri
    if field == "Umag":
        return np.hypot(u, v)
    if field == "u":
        return u
    if field == "v":
        return v
    if field == "p":
        return p - p.mean()
    if field == "vorticity":
        du = mtri.CubicTriInterpolator(tri, u, kind="geom").gradient(tri.x, tri.y)
        dv = mtri.CubicTriInterpolator(tri, v, kind="geom").gradient(tri.x, tri.y)
        return np.ma.filled(dv[0] - du[1], 0.0)
    raise ValueError(field)


def animate_run(run_dir, case_name=None, field="Umag", fmt="gif", fps=8, streamlines=True,
                max_frames=150, dataset=None, out=None):
    """Render a training movie from <run_dir>/snapshots.npz.

    Panels: CFD reference | PINN prediction at the current iteration (streamlines, sensors) |
    error map | residual monitor (loss terms + |U| error vs iteration, like a CFD residual plot).
    Returns the path of the movie; also writes a static filmstrip PNG of a few frames.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib import animation
    from matplotlib.patches import Polygon as MPoly
    import shutil as _sh

    run_dir = Path(run_dir)
    if not (run_dir / "snapshots.npz").exists():
        raise SystemExit(f"{run_dir} has no snapshots.npz - train it with --animate (or --snapshot-every N) first")
    snap = np.load(run_dir / "snapshots.npz")
    info = json.loads((run_dir / "metrics.json").read_text())
    names = sorted(k.split("__", 1)[1] for k in snap.files if k.startswith("u__"))
    case_name = case_name or info.get("case") or names[0]
    if case_name not in names:
        raise SystemExit(f"no snapshots for {case_name}; available: {names}")
    ds = Path(dataset or info.get("dataset") or info["args"]["dataset"])
    case = Case(ds, case_name)
    tri = _masked_tri(case)
    solids = _solids(case.meta)
    iters, phase = snap["iters"], snap["phase"]
    U, V, P, R = (snap[f"{q}__{case_name}"] for q in ("u", "v", "p", "r"))
    sidx = snap[f"sensors__{case_name}"] if f"sensors__{case_name}" in snap.files else None
    n_adam = int(max([i for i, ph in zip(iters, phase) if ph != "lbfgs"] or [0]))

    frames = np.arange(len(iters))
    if len(frames) > max_frames:
        frames = np.unique(np.r_[np.linspace(0, len(iters) - 1, max_frames).round().astype(int), len(iters) - 1])

    ref = _field(tri, case.u, case.v, case.p, field)
    mag_ref = np.hypot(case.u, case.v)
    err_curve = np.array([rel_l2(np.hypot(U[k], V[k]), mag_ref) for k in range(len(iters))])
    if field == "Umag":
        vmin, vmax, cmap = 0.0, float(ref.max()), "viridis"
    elif field == "vorticity":
        a = float(np.percentile(np.abs(ref), 97))  # lid-corner singularities would saturate the scale
        vmin, vmax, cmap = -a, a, "RdBu_r"
    else:
        lo, hi = np.percentile(ref, [1, 99])
        pad = 0.05 * (hi - lo)
        vmin, vmax, cmap = float(lo - pad), float(hi + pad), ("RdBu_r" if lo < 0 < hi else "viridis")
    levels = np.linspace(vmin, vmax, 41)
    emax = 0.25 * (vmax - vmin)
    elevels = np.linspace(0, emax, 41)

    # streamline grid
    W, H = np.ptp(case.x), np.ptp(case.y)
    ng = 110
    gx = np.linspace(case.x.min(), case.x.max(), ng if W >= H else max(20, int(ng * W / H)))
    gy = np.linspace(case.y.min(), case.y.max(), ng if H >= W else max(20, int(ng * H / W)))
    GX, GY = np.meshgrid(gx, gy)

    # interpolation of cell values onto the streamline grid (built once, reused every frame)
    G = np.c_[GX.ravel(), GY.ravel()]
    outside = np.zeros(len(G), bool)
    from matplotlib.path import Path as MPath
    for P_ in solids:
        outside |= MPath(P_).contains_points(G)
    try:
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import Delaunay, cKDTree
        dtri = Delaunay(np.c_[case.x, case.y])
        outside |= cKDTree(np.c_[case.x, case.y]).query(G)[0] > 2 * case.h

        def to_grid(vals):
            out = LinearNDInterpolator(dtri, vals)(G)
            out[outside] = np.nan
            return out.reshape(GX.shape)
    except ImportError:
        def to_grid(vals):
            try:
                out = np.ma.filled(mtri.LinearTriInterpolator(tri, vals)(GX, GY), np.nan).ravel()
            except RuntimeError:  # degenerate triangles near snapped bodies: skip streamlines
                return np.full(GX.shape, np.nan)
            out[outside] = np.nan
            return out.reshape(GX.shape)

    def stream(ax, u, v):
        if not streamlines:
            return
        su, sv = to_grid(u), to_grid(v)
        if np.isfinite(su).sum() > 10:
            ax.streamplot(gx, gy, su, sv, density=1.1 if W / H < 2 else (2.2, 0.8), color="w",
                          linewidth=0.45, arrowsize=0.5, broken_streamlines=True)

    wide = W / H > 2
    if wide:
        fig = plt.figure(figsize=(11, 3 * 9.5 * H / W + 3.4))
        gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.25], width_ratios=[40, 1], hspace=0.35,
                              left=0.05, right=0.93, top=0.90, bottom=0.06)
        ax_ref, ax_pin, ax_err = (fig.add_subplot(gs[i, 0]) for i in range(3))
        cax_f, cax_e = fig.add_subplot(gs[0:2, 1]), fig.add_subplot(gs[2, 1])
        ax_mon = fig.add_subplot(gs[3, 0])
    else:
        fig = plt.figure(figsize=(13, 2 * 5.3 * H / W + 1.2))
        gs = fig.add_gridspec(2, 4, width_ratios=[30, 1.1, 7, 30], wspace=0.08, hspace=0.22,
                              left=0.03, right=0.98, top=0.92, bottom=0.07)
        ax_ref, cax_f = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_pin = fig.add_subplot(gs[0, 3])
        ax_err, cax_e = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
        ax_mon = fig.add_subplot(gs[1, 3])
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap)
    fig.colorbar(sm, cax=cax_f, label=FIELD_LABEL[field])
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, emax), cmap="magma"), cax=cax_e,
                 label=f"|error| in {FIELD_LABEL[field]}", extend="max")

    def dress(ax, title):
        for P_ in solids:
            ax.add_patch(MPoly(P_, closed=True, facecolor="0.55", edgecolor="0.2", lw=0.6, zorder=5))
        ax.set_xlim(case.x.min(), case.x.max())
        ax.set_ylim(case.y.min(), case.y.max())
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9)

    ax_ref.tricontourf(tri, ref, levels, cmap=cmap, extend="both")
    stream(ax_ref, case.u, case.v)
    dress(ax_ref, f"CFD (OpenFOAM) - {FIELD_LABEL[field]}")

    loss_keys = [k for k in ("loss_data", "loss_bc", "loss_pde") if k in snap.files]

    def draw(k):
        for ax in (ax_pin, ax_err, ax_mon):
            ax.cla()
        f = _field(tri, U[k], V[k], P[k], field)
        ax_pin.tricontourf(tri, f, levels, cmap=cmap, extend="both")
        stream(ax_pin, U[k], V[k])
        if sidx is not None:
            ax_pin.plot(case.x[sidx], case.y[sidx], "o", ms=2.2, mfc="w", mec="k", mew=0.3, zorder=6)
        dress(ax_pin, f"PINN - iteration {iters[k]} ({phase[k]})" + ("  · sensors" if sidx is not None else ""))
        ax_err.tricontourf(tri, np.abs(f - ref), elevels, cmap="magma", extend="max")
        dress(ax_err, "PINN vs CFD error")
        for key, c in zip(loss_keys, ("tab:blue", "tab:orange", "tab:green")):
            ax_mon.semilogy(iters, snap[key], color=c, lw=1, label=key[5:] + " loss")
        ax_mon.semilogy(iters, err_curve, "k-", lw=1.6, label="|U| rel. L2 error")
        ax_mon.axvline(iters[k], color="crimson", lw=1)
        ax_mon.plot(iters[k], err_curve[k], "o", color="crimson", ms=5)
        if n_adam < iters.max():
            ax_mon.axvspan(n_adam, iters.max(), color="0.9", zorder=0)
            ax_mon.text(n_adam, ax_mon.get_ylim()[0], " L-BFGS", va="bottom", fontsize=7, color="0.4")
        ax_mon.set_xlabel("iteration")
        ax_mon.set_title("residual monitor", fontsize=9)
        ax_mon.legend(fontsize=7, loc="lower left", framealpha=0.85)
        ax_mon.grid(alpha=0.3, which="both")
        fig.suptitle(f"{info.get('run', run_dir.name)}  |  {case_name} (Re {case.Re:g})  |  "
                     f"|U| rel. L2 error {err_curve[k]:.2%}", fontsize=10)

    out = Path(out) if out else run_dir / f"training_{case_name}_{field}.{fmt}"
    anim = animation.FuncAnimation(fig, draw, frames=frames, interval=1000 / fps)
    if fmt == "mp4" and _sh.which("ffmpeg"):
        anim.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=100)
    else:
        if fmt == "mp4":
            out = out.with_suffix(".gif")
            print("  ffmpeg not found - writing a GIF instead")
        anim.save(out, writer=animation.PillowWriter(fps=fps), dpi=80)
    plt.close(fig)

    # static filmstrip: PINN field at a few moments of training
    picks = np.unique(np.r_[0, [int(np.argmin(np.abs(err_curve - q))) for q in
                                 np.geomspace(err_curve[0], err_curve.min(), 4)[1:-1]], len(iters) - 1])
    picks = np.unique(np.r_[picks, frames[-1]])
    cols = len(picks) + 1
    fig, axes = plt.subplots(1, cols, figsize=(3.1 * cols, 3.1 * H / W + 0.9) if not wide else (2.8 * cols, 2.8 * H / W + 1.0))
    for ax, k in zip(axes[:-1], picks):
        ax.tricontourf(tri, _field(tri, U[k], V[k], P[k], field), levels, cmap=cmap, extend="both")
        stream(ax, U[k], V[k])
        dress(ax, f"iter {iters[k]}: {err_curve[k]:.1%}")
    axes[-1].tricontourf(tri, ref, levels, cmap=cmap, extend="both")
    stream(axes[-1], case.u, case.v)
    dress(axes[-1], "CFD reference")
    fig.suptitle(f"{case_name}: PINN {FIELD_LABEL[field]} during training (|U| rel. L2 error)", fontsize=9)
    fig.tight_layout()
    fig.savefig(run_dir / f"filmstrip_{case_name}_{field}.png", dpi=120)
    plt.close(fig)
    print(f"  movie -> {out}")
    return out

# ======================================================================================
# Reusable experiments (called by pinn_trackb.py / pinn_trackc.py / pinn_combined.py)
# ======================================================================================

DATASETS = ["shapes_in_cavity", "shapes_in_channel", "airfoils", "steps"]

SINGLE_COLS = ["run", "dataset", "family", "subtype", "case", "Re", "split", "n_sensors", "strategy", "seed",
               "noise", "formulation", "rel_l2_u", "rel_l2_v", "rel_l2_Umag", "rel_l2_Umag_unseen",
               "rel_l2_p", "pde_residual_mean", "failed", "train_time_s"]
PARAM_COLS = ["run", "dataset", "family", "subtype", "geometry", "geom_split", "case", "Re", "split",
              "had_sensors", "cfd_converged", "n_sensors", "strategy", "seed", "noise", "formulation",
              "rel_l2_u", "rel_l2_v", "rel_l2_Umag", "rel_l2_Umag_unseen", "rel_l2_p", "pde_residual_mean",
              "failed", "train_time_s"]


def dataset_cases(ds: Path, converged_only=True, **tags):
    """Case names in a dataset manifest whose tags match every given value (None = any)."""
    out = []
    for c in json.loads((Path(ds) / "manifest.json").read_text())["cases"]:
        if c["status"] == "failed" or (converged_only and not c.get("converged")):
            continue
        t = c.get("tags", {})
        if all(v is None or t.get(k) == v for k, v in tags.items()):
            out.append(c["case"])
    return sorted(out)


def dataset_geometries(ds: Path, **tags):
    geos = {c.get("tags", {}).get("geometry") for c in json.loads((Path(ds) / "manifest.json").read_text())["cases"]
            if all(v is None or c.get("tags", {}).get(k) == v for k, v in tags.items())}
    return sorted(g for g in geos if g)


def _with(args, **kw):
    a = argparse.Namespace(**vars(args))
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _row(cols, **vals):
    return {k: vals.get(k) for k in cols}


def reconstruct_case(ds: Path, name: str, args, device, out_root: Path, n: int, noise: float):
    """One PINN for one case: sensors + BCs + Navier-Stokes. Returns the summary row."""
    a = _with(args, n=n, noise=noise)
    case = Case(ds, name)
    run = f"{name}_{a.strategy}{n}_s{a.seed}_noise{noise:.2f}_{a.formulation}"
    d = Path(out_root) / run
    d.mkdir(parents=True, exist_ok=True)
    print(f"\n== {run}  (Re={case.Re:g}, {len(case.x)} cells) ==")
    torch.manual_seed(a.seed)
    P = Problem([case], [case], a, device, parametric=False)
    model = make_model(P, a, 3 if a.formulation == "primitive" else 2)
    rec = None
    if a.snapshot_every > 0:
        rec = SnapshotRecorder([case], a.formulation, False, device)
        rec.sensor_idx = P.sensor_idx
    sub = np.random.default_rng(0).choice(len(case.x), min(4000, len(case.x)), replace=False)

    def monitor(m):
        u, v, _, _ = predict(m, _subset(case, sub), a.formulation, False, device, residual=False)
        return {"err_Umag": rel_l2(np.hypot(u, v), np.hypot(case.u[sub], case.v[sub]))}
    t0 = time.time()
    history, weights = train(model, P, a, monitor, rec)
    up, vp, pp, res = predict(model, case, a.formulation, False, device)
    m = evaluate(case, up, vp, pp, res, P.sensor_idx[name], a.fail_threshold)
    info = {"run": run, "case": name, "dataset": str(Path(ds).resolve()), "Re": case.Re, "tags": case.tags,
            "n_sensors": n, "strategy": a.strategy, "seed": a.seed, "noise": noise, "formulation": a.formulation,
            "train_time_s": round(time.time() - t0, 1), "final_weights": weights, **m, "args": _jsonable(vars(a))}
    _write_run(d, info, history, case, up, vp, pp, res, P.sensor_idx[name])
    torch.save(model.state_dict(), d / "model.pt")
    if rec:
        rec.save(d / "snapshots.npz")
        if a.animate:
            for fld in a.anim_field:
                animate_run(d, name, fld, a.anim_format)
    row = _row(SINGLE_COLS, run=run, dataset=Path(ds).name, case=name, Re=case.Re, n_sensors=n,
               strategy=a.strategy, seed=a.seed, noise=noise, formulation=a.formulation,
               train_time_s=info["train_time_s"], **{k: case.tags.get(k) for k in ("family", "subtype", "split")},
               **{k: m.get(k) for k in m})
    append_summary(Path(out_root) / "summary_single.csv", row)
    print(f"  -> |U| rel L2 = {m['rel_l2_Umag']:.3e}   p rel L2 = {m['rel_l2_p']:.3e}"
          f"   {'FAILED' if m['failed'] else 'ok'}   ({d})")
    return row


def reconstruct_reynolds(ds: Path, geometry: str, args, device, out_root: Path, n: int, noise: float,
                         split_key="split", train_label="train", run_prefix="param"):
    """One Re-conditioned PINN (inputs x, y, log Re) for all Re cases of one geometry.
    Sensors come only from converged cases whose tags[split_key] == train_label; BCs and physics are
    enforced at every Re (unless --no-holdout-physics). Returns one summary row per Re case."""
    a = _with(args, n=n, noise=noise)
    names = dataset_cases(ds, converged_only=False, geometry=geometry)
    if not names:
        raise SystemExit(f"no cases for geometry {geometry!r} in {ds}")
    cases = [Case(ds, nm) for nm in names]
    split_of = lambda c: c.tags.get(split_key, train_label)  # noqa: E731
    train_cases = [c for c in cases if split_of(c) == train_label and c.meta.get("converged")]
    if not train_cases:
        print(f"  skip {geometry}: no converged '{train_label}' cases to take sensor data from")
        return []
    physics_cases = cases if a.holdout_physics else train_cases
    run = f"{run_prefix}_{geometry}_{a.strategy}{n}_s{a.seed}_noise{noise:.2f}_{a.formulation}"
    d = Path(out_root) / run
    d.mkdir(parents=True, exist_ok=True)
    print(f"\n== {run}: sensors from Re {[c.Re for c in train_cases]}, physics at "
          f"{'all' if a.holdout_physics else 'train'} Re ({len(physics_cases)} cases) ==")
    torch.manual_seed(a.seed)
    P = Problem(physics_cases, train_cases, a, device, parametric=True)
    model = make_model(P, a, 3 if a.formulation == "primitive" else 2)
    rec = None
    if a.snapshot_every > 0:
        rec = SnapshotRecorder(cases, a.formulation, True, device)
        rec.sensor_idx = P.sensor_idx
    rng = np.random.default_rng(0)
    subs = {c.name: rng.choice(len(c.x), min(2000, len(c.x)), replace=False) for c in cases}

    def monitor(m):
        out = {}
        for c in cases:
            s = subs[c.name]
            u, v, _, _ = predict(m, _subset(c, s), a.formulation, True, device, residual=False)
            out[f"err_Re{c.Re:g}"] = rel_l2(np.hypot(u, v), np.hypot(c.u[s], c.v[s]))
        return out
    t0 = time.time()
    history, weights = train(model, P, a, monitor, rec)
    train_time = round(time.time() - t0, 1)
    rows, per_case = [], []
    for c in cases:
        up, vp, pp, res = predict(model, c, a.formulation, True, device)
        m = evaluate(c, up, vp, pp, res, P.sensor_idx.get(c.name), a.fail_threshold)
        conv = bool(c.meta.get("converged"))
        per_case.append({"case": c.name, "Re": c.Re, "split": split_of(c), "cfd_converged": conv,
                         "had_sensors": c.name in P.sensor_idx, **m})
        np.savez_compressed(d / f"prediction_{c.name}.npz", x=c.x, y=c.y, u=up, v=vp, p=pp, residual=res)
        plot_case(d / f"fields_{c.name}.png", c, up, vp, res,
                  np.c_[c.x, c.y][P.sensor_idx[c.name]] if c.name in P.sensor_idx else None,
                  f"{run} | Re {c.Re:g} ({split_of(c)}) | |U| rel L2 {m['rel_l2_Umag']:.2e}")
        print(f"  Re {c.Re:<6g} {split_of(c):15s} |U| rel L2 = {m['rel_l2_Umag']:.3e}"
              f"{'' if conv else '  (CFD not converged - reference unreliable)'}")
        row = _row(PARAM_COLS, run=run, dataset=Path(ds).name, geometry=geometry, case=c.name, Re=c.Re,
                   split=split_of(c), had_sensors=c.name in P.sensor_idx, cfd_converged=conv, n_sensors=n,
                   strategy=a.strategy, seed=a.seed, noise=noise, formulation=a.formulation,
                   train_time_s=train_time, **{k: c.tags.get(k) for k in ("family", "subtype", "geom_split")},
                   **{k: m.get(k) for k in m})
        append_summary(Path(out_root) / "summary_parametric.csv", row)
        rows.append(row)
    info = {"run": run, "geometry": geometry, "dataset": str(Path(ds).resolve()), "split_key": split_key,
            "n_sensors": n, "strategy": a.strategy, "seed": a.seed, "noise": noise, "formulation": a.formulation,
            "holdout_physics": a.holdout_physics, "train_time_s": train_time, "final_weights": weights,
            "per_case": per_case, "args": _jsonable(vars(a))}
    (d / "metrics.json").write_text(json.dumps(info, indent=2))
    save_history(d / "history.csv", history)
    plot_history(d / "history.png", history)
    torch.save(model.state_dict(), d / "model.pt")
    if rec:
        rec.save(d / "snapshots.npz")
        if a.animate:
            for c in cases:
                for fld in a.anim_field:
                    animate_run(d, c.name, fld, a.anim_format)
    print(f"  results -> {d}")
    return rows


def aggregate(rows, group_cols, out_csv, title=None, only_converged=True):
    """Group result rows and write mean / median |U| error, p error and failure rate."""
    groups = {}
    for r in rows:
        if only_converged and r.get("cfd_converged") is False:
            continue  # CFD reference unreliable
        groups.setdefault(tuple(r.get(k) for k in group_cols), []).append(r)
    table = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        e = np.array([float(r["rel_l2_Umag"]) for r in g])
        ep = np.array([float(r["rel_l2_p"]) for r in g])
        table.append({**dict(zip(group_cols, key)), "n_runs": len(g), "mean_rel_l2_Umag": float(e.mean()),
                      "median_rel_l2_Umag": float(np.median(e)), "max_rel_l2_Umag": float(e.max()),
                      "mean_rel_l2_p": float(ep.mean()),
                      "fail_rate": float(np.mean([str(r["failed"]) in ("True", "1") for r in g]))})
    if not table:
        return []
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_name(f".{out_csv.name}.{os.getpid()}.tmp")   # atomic: parallel jobs may write too
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    os.replace(tmp, out_csv)
    if title:
        print(f"\n{title}  ({out_csv})")
        hdr = group_cols + ["n_runs", "median |U| err", "fail rate"]
        print("  " + " | ".join(f"{h:>14s}" for h in hdr))
        for t in table:
            vals = [str(t[k]) for k in group_cols] + [str(t["n_runs"]), f"{t['median_rel_l2_Umag']:.3e}",
                                                      f"{t['fail_rate']:.0%}"]
            print("  " + " | ".join(f"{v:>14s}" for v in vals))
    return table


def all_rows(track_out: Path, name: str):
    """Rows from <track_out>/<dataset>/<name> (+ shard files) for every dataset with results."""
    root = Path(track_out)
    if not root.is_dir():
        return []
    return [r for d in sorted(p for p in root.iterdir() if p.is_dir()) for r in read_rows(d / name)]


def read_rows(csv_path):
    """Rows of a summary file and its shard variants; a re-run of the same run/case replaces
    the earlier row (files are read oldest first)."""
    latest = {}
    for f in summary_variants(csv_path):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                r["cfd_converged"] = r.get("cfd_converged") not in ("False", "0")
                latest[(r.get("run"), r.get("case"))] = r
    return list(latest.values())


# ---- small helpers -------------------------------------------------------------------


class _Sub:
    pass


def _subset(case, idx):
    s = _Sub()
    s.x, s.y, s.Re, s.nu = case.x[idx], case.y[idx], case.Re, case.nu
    return s


def _jsonable(d):
    return {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in d.items()}


def _write_run(d, info, history, case, up, vp, pp, res, sidx):
    (d / "metrics.json").write_text(json.dumps(info, indent=2))
    save_history(d / "history.csv", history)
    np.savez_compressed(d / "prediction.npz", x=case.x, y=case.y, u=up, v=vp, p=pp, residual=res,
                        sensor_idx=sidx)
    plot_case(d / "fields.png", case, up, vp, res, np.c_[case.x, case.y][sidx],
              f"{info['run']} | |U| rel L2 {info['rel_l2_Umag']:.2e}")
    plot_history(d / "history.png", history)


# ======================================================================================
# Shared command-line options
# ======================================================================================


def add_common_args(p, n_sensors=(100,), noise=(0.0,), families=True, multi_sensor_axes=False):
    """Dataset selection, sensors, network, training and movie options shared by all tracks.
    multi_sensor_axes: --strategy / --seed take several values (swept by the caller)."""
    p.add_argument("--data-dir", default="data", help="root folder holding the track datasets")
    if families:
        p.add_argument("--family", nargs="*", choices=DATASETS, metavar="DATASET",
                       help=f"datasets to use: {', '.join(DATASETS)} (default: all four)")
    p.add_argument("--n-sensors", type=int, nargs="+", default=list(n_sensors),
                   help="nested sensor-set size(s) to sweep (any n up to 800)")
    p.add_argument("--noise", type=float, nargs="+", default=list(noise),
                   help="noise level(s) to sweep: 0, 0.01, 0.05, 0.1")
    if multi_sensor_axes:
        p.add_argument("--strategy", nargs="+", default=["random"], choices=["random", "rakes", "clustered"],
                       help="sensor placement(s) to sweep")
        p.add_argument("--seed", type=int, nargs="+", default=[0], help="sensor-set seed(s) to sweep "
                       "(also the network init seed)")
    else:
        p.add_argument("--strategy", default="random", choices=["random", "rakes", "clustered"])
        p.add_argument("--seed", type=int, default=0, help="sensor-set seed and network init seed")
    p.add_argument("--use-pressure", action="store_true", help="also fit pressure sensors")
    p.add_argument("--formulation", default="primitive", choices=["primitive", "streamfunction"])
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--fourier", type=float, default=0.0, help="Fourier-feature scale (0 = off; try 1-5)")
    p.add_argument("--iters", type=int, default=20000, help="Adam iterations")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-final", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=4096, help="collocation points per Adam step")
    p.add_argument("--lbfgs", type=int, default=1000,
                   help="L-BFGS iterations after Adam (0 = off); usually cuts the error several-fold")
    p.add_argument("--lbfgs-points", type=int, default=8192)
    p.add_argument("--w-data", type=float, default=1.0)
    p.add_argument("--w-bc", type=float, default=1.0)
    p.add_argument("--w-pde", type=float, default=1.0)
    p.add_argument("--adaptive", action="store_true", help="learning-rate-annealing loss weights")
    p.add_argument("--adapt-every", type=int, default=100)
    # mitigation methods (all off by default)
    p.add_argument("--rar", action="store_true", help="residual-adaptive refinement of the collocation points")
    p.add_argument("--rar-every", type=int, default=1000, help="RAR refresh interval (Adam iterations)")
    p.add_argument("--rar-add", type=int, default=500, help="new points added per RAR step around the worst residuals")
    p.add_argument("--rar-max-added", type=int, default=20000)
    p.add_argument("--rar-k", type=float, default=2.0, help="RAR-D exponent: density ~ r^k / E[r^k] + c")
    p.add_argument("--rar-c", type=float, default=1.0)
    p.add_argument("--ntk", action="store_true", help="NTK-trace loss weights (replaces --adaptive)")
    p.add_argument("--ntk-every", type=int, default=1000)
    p.add_argument("--bnd-refine", type=int, default=0,
                   help="improved boundary sampling: rounds of boundary-point densification (each ~2x)")
    p.add_argument("--near-wall-alpha", type=float, default=0.0,
                   help="improved boundary sampling: collocation density ~ 1 + alpha exp(-d_wall / delta)")
    p.add_argument("--near-wall-delta", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--fail-threshold", type=float, default=0.1, help="|U| rel L2 above this = failed")
    p.add_argument("--snapshot-every", type=int, default=0,
                   help="record the predicted field every N Adam iterations (0 = off)")
    p.add_argument("--animate", action="store_true",
                   help="record snapshots and render a training movie (+ filmstrip) after training")
    p.add_argument("--anim-field", nargs="+", default=["Umag"], choices=list(FIELD_LABEL))
    p.add_argument("--anim-format", default="gif", choices=["gif", "mp4"])
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps")
    p.add_argument("--double", action="store_true", help="float64 (slower, more accurate derivatives)")
    p.add_argument("--out", default="results", help="results root")
    p.add_argument("--dry-run", action="store_true", help="list the runs that would be trained and exit")
    p.add_argument("--shard", help="K/N: run only every N-th planned run starting at K (for Slurm arrays: "
                   "--shard $SLURM_ARRAY_TASK_ID/N)")


def setup(args):
    """Apply global options; returns the torch device."""
    if args.animate and args.snapshot_every == 0:
        args.snapshot_every = max(1, args.iters // 80)   # ~80 Adam frames + L-BFGS frames
    if args.double:
        torch.set_default_dtype(torch.float64)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    print(f"device: {device}  dtype: {torch.get_default_dtype()}")
    return device


def selected_datasets(args, track):
    root = Path(args.data_dir) / track
    out = []
    for name in (args.family or DATASETS):
        ds = root / name
        if (ds / "manifest.json").exists():
            out.append(ds)
        else:
            print(f"  (no dataset at {ds} - skipped)")
    if not out:
        raise SystemExit(f"no datasets found under {root} - generate them first")
    return out


# ======================================================================================
# CLI: render a movie for an existing run
# ======================================================================================


def main():
    ap = argparse.ArgumentParser(description="render a training movie from a run with snapshots.npz",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("animate", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    a.add_argument("--run", required=True, help="run folder containing snapshots.npz")
    a.add_argument("--case", help="case to show (Re-conditioned runs: one of the Re cases; default: first)")
    a.add_argument("--field", nargs="+", default=["Umag"], choices=list(FIELD_LABEL))
    a.add_argument("--format", default="gif", choices=["gif", "mp4"])
    a.add_argument("--fps", type=int, default=8)
    a.add_argument("--max-frames", type=int, default=150)
    a.add_argument("--no-streamlines", action="store_true")
    a.add_argument("--dataset", help="dataset folder, if it moved since training")
    args = ap.parse_args()
    for fld in args.field:
        animate_run(args.run, args.case, fld, args.format, args.fps, not args.no_streamlines,
                    args.max_frames, args.dataset)


if __name__ == "__main__":
    main()