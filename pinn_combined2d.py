#!/usr/bin/env python3
"""
pinn_combined2d.py - combined study (A-B-C-D): one geometry-agnostic, time-dependent PINN for
flow reconstruction around many bodies, its failure analysis, mitigation and generalization.

Data: combined2d_data.py -> data/combined2d/airfoils/ (100 airfoils, Re just below each one's shedding
onset, 10 time units from an impulsive start, 25 sensors recorded every time step).

Model (not tied to airfoils - any closed outline works)
  inputs   x, y, t, log Re, and a geometry code: the body's signed distance on a fixed 32 x 16 grid
           over its bounding box (geom2d.geometry_descriptor) through a learned encoder. The code is
           constant in space and time, so PDE derivatives stay exact.
  outputs  u, v, p    (u = U_inf + network output; the network starts from the free stream)
  losses   data  every sensor's full time series, initial condition to final time (n <= 25)
           ic    the CFD field at t_ic (first snapshot after the impulsive start)
           bc    no-slip on the body, inflow, outflow p = 0, slip sides
           pde   unsteady incompressible Navier-Stokes + continuity

Commands
  train      1. reconstruct the 20 training airfoils from their sensors (+ evaluate them)
  evaluate   2-3. PINN vs CFD by region (leading edge, near body, wake, upstream, far field, rest) x time,
                per-sensor histories, field plots -> what the PINN failed to recreate
  mitigate   4. diagnose -> interventions -> retrain on the SAME 20 -> before/after comparison
  unseen     5. the other 80 from the initial condition only: zero-shot and physics-only fine-tune
  report     summary of all of the above

Examples
  python pinn_combined2d.py train --iters 30000
  python pinn_combined2d.py mitigate --run results/combined2d/base_n25
  python pinn_combined2d.py unseen --run results/combined2d/base_n25_mitigated --shard 0/4
  python pinn_combined2d.py report --run results/combined2d/base_n25
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geom2d import geometry_descriptor, inside_polygon  # noqa: E402
import csv  # noqa: E402
import os  # noqa: E402


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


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


def read_csv_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def shard_list(items, spec):
    if not spec:
        return items
    k, n = (int(v) for v in spec.split("/"))
    return items[k::n]

DATASET = "combined2d/airfoils"
FIELDS = ("u", "v", "p")

# ======================================================================================
# Data
# ======================================================================================


class Case2D:
    def __init__(self, ds: Path, name: str, n_sensors: int, noise: float = 0.0):
        self.name = name
        self.meta = json.loads((ds / "cases" / f"{name}.json").read_text())
        f = np.load(ds / "fields" / f"{name}.npz")
        s = np.load(ds / "sensors" / f"{name}.npz")
        self.Re, self.nu, self.U = float(self.meta["Re"]), float(self.meta["nu"]), float(self.meta.get("U_inf", 1.0))
        dom = self.meta["domain"]
        self.bounds = np.array([dom["x"], dom["y"]], float)                     # (2, 2)
        self.times = f["times"].astype(float)
        self.xy, self.dist = f["eval_xy"].astype(float), f["eval_dist"].astype(float)
        self.snap = {k: f[k].astype(float) for k in FIELDS}                     # (S, N)
        self.colloc, self.colloc_dist = f["colloc_xy"].astype(float), f["colloc_dist"].astype(float)
        self.surface = f["surface_xy"].astype(float)
        self.P = f["body_P"].astype(float)
        if n_sensors > s["positions"].shape[0]:
            raise SystemExit(f"{name}: only {s['positions'].shape[0]} sensors recorded")
        self.sensor_xy = s["positions"][:n_sensors].astype(float)
        self.sensor_t = s["times"].astype(float)
        key = f"_noise{noise:.2f}" if noise else ""
        if noise and f"u{key}" not in s.files:
            raise SystemExit(f"{name}: noise level {noise} not stored")
        self.sensor = {k: s[f"{k}{key}"][:, :n_sensors].astype(float) for k in FIELDS}
        self.sensor_clean = {k: s[k][:, :n_sensors].astype(float) for k in FIELDS}
        self.body_lo, self.body_hi = self.P.min(0), self.P.max(0)
        self.front = self.P[np.argmin(self.P[:, 0])]                               # most upstream point
        self.code = geometry_descriptor(self.P)

    def ic_index(self, t_ic=None):
        if t_ic is None:
            return int(np.flatnonzero(self.times > 1e-9)[0])
        return int(np.argmin(np.abs(self.times - t_ic)))


def dataset_dir(args):
    return Path(args.data_dir) / DATASET


def all_cases(ds):
    return sorted(f.stem for f in (ds / "cases").glob("*.json")
                  if json.loads(f.read_text()).get("status") == "ok" and (ds / "fields" / f"{f.stem}.npz").exists())


# ======================================================================================
# Model
# ======================================================================================


class GeoPINN2D(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dt = torch.get_default_dtype()
        for k in ("coord_lo", "coord_hi", "code_mean", "code_std"):
            self.register_buffer(k.replace("coord_", ""), torch.tensor(cfg[k], dtype=dt))
        lat = cfg["latent"]
        self.encoder = nn.Sequential(nn.Linear(len(cfg["code_mean"]), 128), nn.Tanh(), nn.Linear(128, lat), nn.Tanh())
        if cfg["fourier"] > 0:
            g = torch.Generator().manual_seed(cfg["seed"])
            self.register_buffer("B", (torch.randn(3, cfg["n_fourier"], generator=g) * cfg["fourier"]).to(dt))
            first = 2 * cfg["n_fourier"] + 3
        else:
            self.B = None
            first = 3
        layers, w = [], first + 1 + lat
        for _ in range(cfg["depth"]):
            layers += [nn.Linear(w, cfg["width"]), nn.Tanh()]
            w = cfg["width"]
        layers.append(nn.Linear(w, 3))
        self.net = nn.Sequential(*layers)
        for m in list(self.net) + list(self.encoder):
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)              # start from the free stream

    def latent(self, codes):
        return self.encoder((codes - self.code_mean) / self.code_std)

    def forward(self, X, logre, lat):
        """X (n, 3) physical x y t; logre (n,); lat (n, latent) -> (n, 3) u v p."""
        Z = 2 * (X - self.lo) / (self.hi - self.lo) - 1
        feats = [Z]
        if self.B is not None:
            proj = math.pi * Z @ self.B
            feats = [torch.sin(proj), torch.cos(proj), Z]
        r = ((logre - self.cfg["logre_center"]) / self.cfg["logre_scale"])[:, None]
        out = self.net(torch.cat(feats + [r, lat], 1))
        return torch.cat([out[:, :1] + self.cfg["U_inf"], out[:, 1:]], 1)


def _g(f, X):
    return torch.autograd.grad(f, X, torch.ones_like(f), create_graph=True)[0]


def ns_residual(model, X, logre, lat, nu):
    """Unsteady 2D incompressible Navier-Stokes (x, y momentum) and continuity residuals."""
    X = X.requires_grad_(True)
    o = model(X, logre, lat)
    u, v = o[:, 0], o[:, 1]
    gu, gv, gp = _g(u, X), _g(v, X), _g(o[:, 2], X)
    lap = lambda gf: _g(gf[:, 0], X)[:, 0] + _g(gf[:, 1], X)[:, 1]  # noqa: E731
    ru = gu[:, 2] + u * gu[:, 0] + v * gu[:, 1] + gp[:, 0] - nu * lap(gu)
    rv = gv[:, 2] + u * gv[:, 0] + v * gv[:, 1] + gp[:, 1] - nu * lap(gv)
    return ru, rv, gu[:, 0] + gv[:, 1]


# ======================================================================================
# Training problem
# ======================================================================================


class Problem:
    """Pooled training points of several cases; every point carries its case index."""

    def __init__(self, cases, args, device, use_sensors=True, t_ic=None):
        self.cases, self.device, self.dt = cases, device, torch.get_default_dtype()
        T_ = lambda a: torch.as_tensor(np.asarray(a), dtype=self.dt, device=device)  # noqa: E731
        I_ = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=device)  # noqa: E731
        self.codes = T_(np.stack([c.code for c in cases]))
        self.logre = T_([math.log(c.Re) for c in cases])
        self.nu = T_([c.nu for c in cases])
        self.U = cases[0].U
        self.T0 = T_([float(c.times[c.ic_index(t_ic)]) for c in cases])
        self.T1 = T_([float(c.times[-1]) for c in cases])
        self.S_X = None
        if use_sensors:
            X, Y, C = [], [], []
            for i, c in enumerate(cases):
                keep = c.sensor_t >= float(self.T0[i]) - 1e-9
                tt = c.sensor_t[keep]
                X.append(np.c_[np.repeat(c.sensor_xy[None], len(tt), 0).reshape(-1, 2), np.repeat(tt, len(c.sensor_xy))])
                Y.append(np.stack([c.sensor[k][keep].reshape(-1) for k in FIELDS], 1))
                C.append(np.full(len(X[-1]), i))
            self.S_X, self.S_y, self.S_c = T_(np.concatenate(X)), T_(np.concatenate(Y)), I_(np.concatenate(C))
        X, Y, C = [], [], []
        for i, c in enumerate(cases):
            k = c.ic_index(t_ic)
            X.append(np.c_[c.xy, np.full(len(c.xy), c.times[k])])
            Y.append(np.stack([c.snap[f][k] for f in FIELDS], 1))
            C.append(np.full(len(c.xy), i))
        self.I_X, self.I_y, self.I_c = T_(np.concatenate(X)), T_(np.concatenate(Y)), I_(np.concatenate(C))
        self.C_X = T_(np.concatenate([c.colloc for c in cases]))
        self.C_d = np.concatenate([c.colloc_dist for c in cases])
        self.C_c = I_(np.concatenate([np.full(len(c.colloc), i) for i, c in enumerate(cases)]))
        self.W_X = T_(np.concatenate([c.surface for c in cases]))
        self.W_c = I_(np.concatenate([np.full(len(c.surface), i) for i, c in enumerate(cases)]))
        self.bounds = cases[0].bounds
        self.C_p = None

    def set_colloc_sampling(self, near_wall):
        if near_wall:
            a, dl = near_wall
            w = 1 + a * np.exp(-self.C_d / dl)
            self.C_p = torch.as_tensor(w / w.sum(), dtype=torch.float64)

    def times(self, cidx, gen):
        u = torch.rand(len(cidx), generator=gen, dtype=self.dt).to(self.device)
        return self.T0[cidx] + u * (self.T1[cidx] - self.T0[cidx])

    def pick(self, n_total, n, gen, p=None):
        if p is not None:
            return torch.multinomial(p, n, replacement=True, generator=gen).to(self.device)
        return torch.randint(0, n_total, (n,), generator=gen).to(self.device)

    def boundary_batch(self, n, gen):
        (x0, x1), (y0, y1) = self.bounds
        out = {}
        for name, (ax, val) in (("inlet", (0, x0)), ("outlet", (0, x1)), ("ylo", (1, y0)), ("yhi", (1, y1))):
            r = torch.rand(n, 2, generator=gen, dtype=self.dt).to(self.device)
            P = torch.stack([x0 + r[:, 0] * (x1 - x0), y0 + r[:, 1] * (y1 - y0)], 1)
            P[:, ax] = val
            c = torch.randint(0, len(self.cases), (n,), generator=gen).to(self.device)
            out[name] = (torch.cat([P, self.times(c, gen)[:, None]], 1), c)
        return out


def loss_terms(model, Pb, args, gen):
    lat_all = model.latent(Pb.codes)
    T = {}
    f = lambda X, c: model(X, Pb.logre[c], lat_all[c])  # noqa: E731
    if Pb.S_X is not None and args.w_data > 0:
        i = Pb.pick(len(Pb.S_X), args.batch_data, gen)
        o = f(Pb.S_X[i], Pb.S_c[i])
        T["data"] = ((o[:, :2] - Pb.S_y[i, :2]) ** 2).mean()
        if args.use_pressure:
            dp = o[:, 2] - Pb.S_y[i, 2]
            T["data"] = T["data"] + ((dp - dp.mean()) ** 2).mean()
    if args.w_ic > 0:
        i = Pb.pick(len(Pb.I_X), args.batch_ic, gen)
        T["ic"] = ((f(Pb.I_X[i], Pb.I_c[i])[:, :2] - Pb.I_y[i, :2]) ** 2).mean()
    i = Pb.pick(len(Pb.W_X), args.batch_bc, gen)
    c = Pb.W_c[i]
    bc = (f(torch.cat([Pb.W_X[i], Pb.times(c, gen)[:, None]], 1), c)[:, :2] ** 2).sum(1).mean()   # no-slip
    bb = Pb.boundary_batch(args.batch_bc // 4 + 1, gen)
    o = f(*bb["inlet"])
    bc = bc + ((o[:, 0] - Pb.U) ** 2 + o[:, 1] ** 2).mean()                                       # inflow
    bc = bc + (f(*bb["outlet"])[:, 2] ** 2).mean()                                                # p = 0
    bc = bc + (f(*bb["ylo"])[:, 1] ** 2).mean() + (f(*bb["yhi"])[:, 1] ** 2).mean()               # slip
    T["bc"] = bc
    i = Pb.pick(len(Pb.C_X), args.batch_pde, gen, Pb.C_p)
    c = Pb.C_c[i]
    tt = Pb.times(c, gen)
    ru, rv, rc = ns_residual(model, torch.cat([Pb.C_X[i], tt[:, None]], 1), Pb.logre[c], lat_all[c], Pb.nu[c])
    per = ru ** 2 + rv ** 2 + rc ** 2
    if args.causal_eps > 0:
        s = ((tt - Pb.T0[c]) / (Pb.T1[c] - Pb.T0[c])).clamp(0, 1 - 1e-9)
        b = (s * args.causal_bins).long()
        Lb = torch.zeros(args.causal_bins, dtype=per.dtype, device=per.device).index_add_(0, b, per)
        cnt = torch.zeros_like(Lb).index_add_(0, b, torch.ones_like(per))
        Lb = Lb / cnt.clamp(min=1)
        wts = torch.exp(-args.causal_eps * torch.cumsum(torch.cat([Lb.new_zeros(1), Lb[:-1]]), 0)).detach()
        T["pde"] = (wts * Lb).mean()
        T["_causal_min_w"] = wts.min().detach()
    else:
        T["pde"] = per.mean()
    return T


def grad_means(model, terms):
    params = [p for p in model.parameters() if p.requires_grad]
    out = {}
    for k, l in terms.items():
        if k.startswith("_") or not l.requires_grad:
            continue
        g = torch.autograd.grad(l, params, retain_graph=True, allow_unused=True)
        flat = torch.cat([x.abs().flatten() for x in g if x is not None])
        out[k] = (flat.max().item(), flat.mean().item())
    return out


def train(model, Pb, args, monitor=None, log_prefix=""):
    W = {"data": args.w_data, "ic": args.w_ic, "bc": args.w_bc, "pde": args.w_pde}
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, (args.lr_final / args.lr) ** (1 / max(args.iters, 1)))
    gen = torch.Generator().manual_seed(args.seed)
    hist, t0 = [], time.time()
    for it in range(1, args.iters + 1):
        terms = loss_terms(model, Pb, args, gen)
        log_now = it == 1 or it % args.log_every == 0 or it == args.iters
        adapt = args.adaptive and it % args.adapt_every == 0
        gm = grad_means(model, terms) if (log_now or adapt) else {}
        if adapt and "pde" in gm:
            for k in ("data", "ic", "bc"):
                if k in gm and gm[k][1] > 0:
                    W[k] = 0.9 * W[k] + 0.1 * gm["pde"][0] / gm[k][1]
        loss = sum(W[k] * v for k, v in terms.items() if not k.startswith("_"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            hist.append({"iter": it, "note": "non-finite loss - stopped"})
            break
        if log_now:
            row = {"iter": it, "time_s": round(time.time() - t0, 1), "loss": loss.item(),
                   **{f"L_{k}": float(v) for k, v in terms.items() if not k.startswith("_")},
                   **{f"w_{k}": W[k] for k in W}, **{f"gmean_{k}": g[1] for k, g in gm.items()},
                   "lr": sched.get_last_lr()[0]}
            if monitor:
                row.update(monitor(model))
            hist.append(row)
            print(log_prefix + "  ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                                         if k in ("iter", "loss") or k.startswith(("L_", "err"))), flush=True)
        if getattr(args, "checkpoint", None) and it % args.checkpoint_every == 0:
            save_model(model, args.checkpoint, extra={"iter": it})
    return hist, W


# ======================================================================================
# Prediction and failure maps
# ======================================================================================


@torch.no_grad()
def predict_points(model, case, X3, device, chunk=65536):
    dt = torch.get_default_dtype()
    lat = model.latent(torch.as_tensor(case.code[None], dtype=dt, device=device))
    out = []
    for s in range(0, len(X3), chunk):
        X = torch.as_tensor(X3[s:s + chunk], dtype=dt, device=device)
        out.append(model(X, torch.full((len(X),), math.log(case.Re), dtype=dt, device=device),
                         lat.expand(len(X), -1)).cpu().numpy())
    return np.concatenate(out)


def predict(model, case, device, times):
    X = np.c_[np.tile(case.xy, (len(times), 1)), np.repeat(times, len(case.xy))]
    o = predict_points(model, case, X, device).reshape(len(times), len(case.xy), 3)
    return {k: o[..., j] for j, k in enumerate(FIELDS)}


def regions(case):
    """Generic regions from the outline's bounding box and the distance to it."""
    x, y, d = case.xy[:, 0], case.xy[:, 1], case.dist
    lo, hi = case.body_lo, case.body_hi
    ymid, yh = 0.5 * (lo[1] + hi[1]), 0.5 * (hi[1] - lo[1]) + 0.5
    m = {"leading_edge": np.linalg.norm(case.xy - case.front, axis=1) < 0.15,      # stagnation region
         "near_body": d < 0.1,
         "wake": (x > hi[0]) & (x < hi[0] + 3.0) & (np.abs(y - ymid) < yh),
         "upstream": (x < lo[0] - 0.15) & (np.abs(y - ymid) < yh),                  # should stay ~free stream
         "far_field": d > 1.0}
    m["near_body"] &= ~m["leading_edge"]
    m["wake"] &= ~m["near_body"] & ~m["leading_edge"]
    m["upstream"] &= ~m["leading_edge"]
    m["far_field"] &= ~m["upstream"]
    m["rest"] = ~(m["leading_edge"] | m["near_body"] | m["wake"] | m["upstream"] | m["far_field"])
    return m


def failure_map(model, case, device, out_dir, fail_threshold=0.3, t_ic=None, plots=True):
    """PINN vs CFD for one case. Main metric: err = rms(U_pinn - U_cfd) / rms(U_cfd - U_inf) (a
    free-stream guess scores 1.0); regions use the whole-field denominator."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k0 = case.ic_index(t_ic)
    times = case.times[k0:]
    pred = predict(model, case, device, times)
    cfd = {k: case.snap[k][k0:] for k in FIELDS}
    E = np.stack([pred["u"] - cfd["u"], pred["v"] - cfd["v"]], -1)
    D = np.stack([cfd["u"] - case.U, cfd["v"]], -1)
    def err(st=slice(None), msk=slice(None)):
        return float(np.sqrt((E[st][:, msk] ** 2).sum(-1).mean()) / max(np.sqrt((D[st] ** 2).sum(-1).mean()), 1e-12))
    half = len(times) // 2
    early, late = slice(1, max(2, half)), slice(half, None)
    Up, Uc = np.hypot(pred["u"], pred["v"]), np.hypot(cfd["u"], cfd["v"])
    pp, pc = pred["p"] - pred["p"].mean(1, keepdims=True), cfd["p"] - cfd["p"].mean(1, keepdims=True)
    res = {"case": case.name, "Re": case.Re, "t_ic": float(times[0]), "t_end": float(times[-1]),
           "metric": "err = rms(U_pinn - U_cfd) / rms(U_cfd - U_inf)",
           "err": err(), "err_early": err(early), "err_late": err(late),
           "err_t": [err(slice(i, i + 1)) for i in range(len(times))], "times": times.tolist(),
           "rel_l2_Umag": rel(Up, Uc), "rel_l2_p": rel(pp, pc), "regions": {}}
    rows = []
    for r, msk in regions(case).items():
        if msk.sum() < 5:
            continue
        e_t = [err(slice(i, i + 1), msk) for i in range(len(times))]
        res["regions"][r] = {"n_points": int(msk.sum()), "err": err(msk=msk), "early": err(early, msk),
                             "late": err(late, msk), "per_time": e_t}
        rows += [{"case": case.name, "region": r, "t": float(t), "err": e} for t, e in zip(times, e_t)]
    keep = case.sensor_t >= times[0] - 1e-9
    ts = case.sensor_t[keep]
    S = case.sensor_xy
    o = predict_points(model, case, np.c_[np.tile(S, (len(ts), 1)), np.repeat(ts, len(S))], device).reshape(len(ts), len(S), 3)
    us = np.stack([case.sensor_clean["u"][keep], case.sensor_clean["v"][keep]], -1)
    den = max(np.sqrt(((us - [case.U, 0]) ** 2).sum(-1).mean()), 1e-12)
    res["sensor_err"] = [float(np.sqrt(((o[:, j, :2] - us[:, j]) ** 2).sum(-1).mean()) / den) for j in range(len(S))]
    res["failed_regions"] = [r for r, v in res["regions"].items() if v["err"] > fail_threshold]
    res["failed"] = res["err"] > fail_threshold
    (out_dir / "failure_map.json").write_text(json.dumps(res, indent=1))
    write_csv(out_dir / "region_time.csv", rows)
    np.savez_compressed(out_dir / "prediction.npz", times=times, **{k: pred[k].astype(np.float32) for k in FIELDS})
    if plots:
        plot_failure(case, times, Up, Uc, res, out_dir, ts, o, us)
    return res


def plot_failure(case, times, Up, Uc, res, out_dir, ts, o, us):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        from matplotlib.patches import Polygon
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(times, res["err_t"], "k-", lw=2, label="all")
    for r, v in res["regions"].items():
        ax.semilogy(times, v["per_time"], label=r)
    ax.set_xlabel("t")
    ax.set_ylabel("velocity error / disturbance")
    ax.set_title(f"{case.name}: where and when the PINN fails", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "error_vs_time.png", dpi=110)
    plt.close(fig)
    # fields at early / middle / final time: CFD, PINN, error
    sel = (case.xy[:, 0] > case.body_lo[0] - 1) & (case.xy[:, 0] < case.body_hi[0] + 3) & \
          (np.abs(case.xy[:, 1] - 0.5 * (case.body_lo[1] + case.body_hi[1])) < 1.2)
    tri = mtri.Triangulation(case.xy[sel, 0], case.xy[sel, 1])
    ctr = tri.triangles.reshape(-1, 3)
    cen = case.xy[sel][ctr].mean(1)
    tri.set_mask(inside_polygon(cen, case.P))
    ks = sorted({1 if len(times) > 1 else 0, len(times) // 2, len(times) - 1})
    vmax = float(np.percentile(Uc, 99.5))
    fig, axes = plt.subplots(3, len(ks), figsize=(4.4 * len(ks), 6.6), squeeze=False)
    for ci, k in enumerate(ks):
        for ri, (nm, val, cmap, vm) in enumerate((("CFD |U|", Uc[k, sel], "viridis", vmax),
                                                  ("PINN |U|", Up[k, sel], "viridis", vmax),
                                                  ("|error|", np.abs(Up[k, sel] - Uc[k, sel]), "magma", 0.3 * vmax))):
            ax = axes[ri, ci]
            ax.tricontourf(tri, val, np.linspace(0, vm, 31), cmap=cmap, extend="max")
            ax.add_patch(Polygon(case.P, closed=True, fc="white", ec="k", lw=0.5))
            if ri == 0:
                ax.plot(case.sensor_xy[:, 0], case.sensor_xy[:, 1], "w.", ms=3)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{nm}  t={times[k]:.2f}", fontsize=8)
    fig.suptitle(f"{case.name}: CFD vs PINN (error {res['err']:.1%} of the disturbance; white dots = sensors)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "fields.png", dpi=100)
    plt.close(fig)
    err = np.array(res["sensor_err"])
    pick = list(np.argsort(err)[-2:][::-1]) + list(np.argsort(err)[:2])
    fig, axes = plt.subplots(len(pick), 1, figsize=(7, 1.8 * len(pick)), sharex=True)
    for ax, j in zip(np.atleast_1d(axes), pick):
        for q, col in ((0, "tab:blue"), (1, "tab:orange")):
            ax.plot(ts, us[:, j, q], color=col, lw=1.5, label="uv"[q] + " CFD")
            ax.plot(ts, o[:, j, q], "--", color=col, lw=1)
        ax.set_title(f"sensor {j} at {np.round(case.sensor_xy[j], 2).tolist()}: error {err[j]:.1%}", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=2)
    np.atleast_1d(axes)[-1].set_xlabel("t   (solid CFD, dashed PINN)")
    fig.tight_layout()
    fig.savefig(out_dir / "sensors.png", dpi=100)
    plt.close(fig)


# ======================================================================================
# Runs
# ======================================================================================


def save_model(model, path, extra=None):
    torch.save({"state": model.state_dict(), "cfg": model.cfg, **(extra or {})}, path)


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = GeoPINN2D(ck["cfg"]).to(device)
    m.load_state_dict(ck["state"])
    return m


def model_cfg(cases, args):
    codes = np.stack([c.code for c in cases])
    b = cases[0].bounds
    lre = np.log([c.Re for c in cases])
    return {"coord_lo": [b[0, 0], b[1, 0], min(float(c.times[c.ic_index(args.t_ic)]) for c in cases)],
            "coord_hi": [b[0, 1], b[1, 1], max(float(c.times[-1]) for c in cases)],
            "code_mean": codes.mean(0).tolist(), "code_std": np.maximum(codes.std(0), 1e-3).tolist(),
            "logre_center": float(lre.mean()), "logre_scale": float(max(lre.std(), 0.5)), "U_inf": cases[0].U,
            "latent": args.latent, "width": args.width, "depth": args.depth, "fourier": args.fourier,
            "n_fourier": args.n_fourier, "seed": args.seed,
            "inputs": "x y t logRe + geometry code (signed-distance grid over the body bounding box)"}


def run_training(run_dir, names, args, device):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ds = dataset_dir(args)
    print(f"loading {len(names)} training cases ...", flush=True)
    cases = [Case2D(ds, n, args.n_sensors, args.noise) for n in names]
    torch.manual_seed(args.seed)
    model = GeoPINN2D(model_cfg(cases, args)).to(device)
    Pb = Problem(cases, args, device, use_sensors=True, t_ic=args.t_ic)
    if args.near_wall_alpha > 0:
        Pb.set_colloc_sampling((args.near_wall_alpha, args.near_wall_delta))
    rng = np.random.default_rng(0)
    mon = [(c, rng.choice(len(c.xy), min(3000, len(c.xy)), replace=False)) for c in cases[:3]]

    def monitor(m):
        e = []
        for c, idx in mon:
            k = len(c.times) - 1
            o = predict_points(m, c, np.c_[c.xy[idx], np.full(len(idx), c.times[k])], device)
            cu = np.c_[c.snap["u"][k, idx], c.snap["v"][k, idx]]
            e.append(np.linalg.norm(o[:, :2] - cu) / max(np.linalg.norm(cu - [c.U, 0]), 1e-12))
        return {"err_final": float(np.mean(e))}
    args.checkpoint = str(run_dir / "model.pt")
    t0 = time.time()
    hist, W = train(model, Pb, args, monitor)
    save_model(model, run_dir / "model.pt", extra={"iter": args.iters})
    write_csv(run_dir / "history.csv", hist)
    (run_dir / "run.json").write_text(json.dumps(
        {"train_cases": names, "n_sensors": args.n_sensors, "noise": args.noise, "train_time_s": round(time.time() - t0, 1),
         "final_weights": W, "args": {k: v for k, v in vars(args).items()
                                      if isinstance(v, (int, float, str, bool, list, type(None)))}}, indent=2))
    return model


def evaluate_cases(model, names, args, device, out_root, label):
    ds = dataset_dir(args)
    rows = []
    for n in names:
        c = Case2D(ds, n, args.n_sensors, 0.0)
        r = failure_map(model, c, device, Path(out_root) / n, args.fail_threshold, args.t_ic, not args.no_plots)
        row = {"case": n, "set": label, "Re": c.Re, "err": r["err"], "early": r["err_early"], "late": r["err_late"],
               "rel_l2_Umag": r["rel_l2_Umag"], "rel_l2_p": r["rel_l2_p"],
               "sensor_median": float(np.median(r["sensor_err"])), "failed": r["failed"],
               "failed_regions": ";".join(r["failed_regions"]),
               **{f"region_{k}": v["err"] for k, v in r["regions"].items()}}
        rows.append(row)
        print(f"  {n}: error {r['err']:.1%} of the disturbance (early {r['err_early']:.1%}, late {r['err_late']:.1%}; "
              f"|U| rel. L2 {r['rel_l2_Umag']:.2%})  failed regions: {row['failed_regions'] or 'none'}", flush=True)
    write_csv(Path(out_root) / "summary.csv", rows)
    return rows


# ======================================================================================
# Diagnosis -> mitigation
# ======================================================================================

THRESHOLDS = {"late_over_early": 1.5, "region_over_all": 1.5, "grad_ratio": 20.0, "late_improvement": 0.10}
INTERVENTIONS = {"causal": {"causal_eps": 1.0, "causal_bins": 16},
                 "near_wall": {"near_wall_alpha": 10.0, "near_wall_delta": 0.1},
                 "fourier": {"fourier": 1.0}, "adaptive": {"adaptive": True}, "bc_weight": {"w_bc": 10.0},
                 "longer": "iters x2"}
MODE_TO_FIX = {"late_time_failure": "causal", "leading_edge_failure": "near_wall", "near_body_failure": "near_wall",
               "wake_failure": "fourier", "upstream_failure": "fourier",   # body footprint smeared upstream: needs sharper x-localisation
               "gradient_imbalance": "adaptive", "undertrained": "longer"}


def diagnose(rows, hist, thr):
    med = lambda k: float(np.median([float(r[k]) for r in rows if r.get(k) not in (None, "")]))  # noqa: E731
    ev = {"modes": [], "evidence": {}}
    allerr = med("err")
    ev["evidence"]["median_err"] = allerr
    failing = allerr > thr
    ev["evidence"]["late_over_early"] = med("late") / max(med("early"), 1e-12)
    if failing and med("late") > thr and ev["evidence"]["late_over_early"] >= THRESHOLDS["late_over_early"]:
        ev["modes"].append("late_time_failure")
    for reg in ("leading_edge", "near_body", "wake", "upstream"):
        if any(f"region_{reg}" in r for r in rows):
            ratio = med(f"region_{reg}") / max(allerr, 1e-12)
            ev["evidence"][f"{reg}_over_all"] = ratio
            if med(f"region_{reg}") > thr and ratio >= THRESHOLDS["region_over_all"]:
                ev["modes"].append(f"{reg}_failure")
    h = [x for x in hist if x.get("L_pde") not in (None, "")]
    if h:
        g = [float(h[-1][f"gmean_{k}"]) for k in ("data", "ic", "bc", "pde") if h[-1].get(f"gmean_{k}") not in (None, "")]
        g = [v for v in g if v > 0]
        if len(g) >= 2:
            ev["evidence"]["grad_ratio"] = max(g) / min(g)
            if ev["evidence"]["grad_ratio"] > THRESHOLDS["grad_ratio"]:
                ev["modes"].append("gradient_imbalance")
        er = [(float(x["iter"]), float(x["err_final"])) for x in h if x.get("err_final") not in (None, "")]
        if len(er) >= 4:
            it, ee = np.array(er).T
            q = ee[np.argmin(np.abs(it - 0.75 * it.max()))]
            ev["evidence"]["late_improvement"] = float((q - ee[-1]) / max(q, 1e-12))
            if failing and ev["evidence"]["late_improvement"] > THRESHOLDS["late_improvement"]:
                ev["modes"].append("undertrained")
    if failing and not ev["modes"]:
        ev["modes"].append("undertrained")
    ev["interventions"] = list(dict.fromkeys(MODE_TO_FIX[m] for m in ev["modes"]))
    return ev


def apply_interventions(args, fixes):
    a = argparse.Namespace(**vars(args))
    ch = {}
    for f in fixes:
        ch.update({"iters": a.iters * 2} if f == "longer" else INTERVENTIONS[f])
    for k, v in ch.items():
        setattr(a, k, v)
    return a, ch


def physics_finetune(model, case, args, device, out_dir):
    """Fine-tune a copy on one unseen case with IC + BC + Navier-Stokes only (no sensors)."""
    m = copy.deepcopy(model)
    a = argparse.Namespace(**vars(args))
    a.iters, a.lr, a.lr_final, a.w_data, a.adaptive, a.checkpoint = args.ft_iters, args.ft_lr, args.ft_lr * 0.05, 0.0, False, None
    a.log_every = max(1, args.ft_iters // 4)
    Pb = Problem([case], a, device, use_sensors=False, t_ic=args.t_ic)
    if args.near_wall_alpha > 0:
        Pb.set_colloc_sampling((args.near_wall_alpha, args.near_wall_delta))
    hist, _ = train(m, Pb, a, log_prefix=f"    [{case.name}] ")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    write_csv(Path(out_dir) / "history.csv", hist)
    return m


# ======================================================================================
# CLI
# ======================================================================================


def add_model_args(p):
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results/combined2d")
    p.add_argument("--n-sensors", type=int, default=25, help="sensors used (nested, <= 25)")
    p.add_argument("--noise", type=float, default=0.0, help="0, 0.01 or 0.05")
    p.add_argument("--use-pressure", action="store_true")
    p.add_argument("--t-ic", type=float, default=None, help="initial time (default: first snapshot after t=0)")
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--fourier", type=float, default=0.0)
    p.add_argument("--n-fourier", type=int, default=64)
    p.add_argument("--iters", type=int, default=30000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-final", type=float, default=2e-5)
    for k, v in (("data", 2048), ("ic", 2048), ("bc", 1024), ("pde", 4096)):
        p.add_argument(f"--batch-{k}", type=int, default=v)
    for k in ("data", "ic", "bc", "pde"):
        p.add_argument(f"--w-{k}", type=float, default=1.0)
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--adapt-every", type=int, default=200)
    p.add_argument("--causal-eps", type=float, default=0.0)
    p.add_argument("--causal-bins", type=int, default=16)
    p.add_argument("--near-wall-alpha", type=float, default=0.0)
    p.add_argument("--near-wall-delta", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--checkpoint-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    add_run_args(p)


def add_run_args(p):
    p.add_argument("--fail-threshold", type=float, default=0.3,
                   help="a case / region fails above this fraction of the disturbance")
    p.add_argument("--device", default="auto")
    p.add_argument("--double", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    if not any(a.dest == "data_dir" for a in p._actions):
        p.add_argument("--data-dir", default="data")


def get_device(args):
    if args.double:
        torch.set_default_dtype(torch.float64)
    d = args.device
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {d}  dtype: {torch.get_default_dtype()}", flush=True)
    return d


def run_args(run_dir, cli):
    saved = json.loads((Path(run_dir) / "run.json").read_text())
    a = argparse.Namespace(**saved["args"])
    for k in ("data_dir", "device", "fail_threshold", "no_plots", "double"):
        setattr(a, k, getattr(cli, k))
    return a, saved


def report(run, thr):
    out = []

    def add(label, rows, key):
        v = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
        if v:
            out.append({"result": label, "n": len(v), "median_err": float(np.median(v)),
                        "fail_rate": float(np.mean([x > thr for x in v]))})
    mit = run.parent / f"{run.name}_mitigated"
    for label, d in (("baseline, training geometries", run), ("mitigated, same geometries", mit)):
        f = d / "eval_train" / "summary.csv"
        if f.exists():
            add(label, read_csv_rows(f), "err")
    for d in (run, mit):
        files = sorted((d / "unseen").glob("summary*.csv")) if (d / "unseen").exists() else []
        rows = [x for f in files for x in read_csv_rows(f)]
        add(f"unseen ({d.name}), zero-shot", rows, "zero_shot")
        add(f"unseen ({d.name}), physics-only", rows, "physics")
    write_csv(run / "study_report.csv", out)
    for o in out:
        print(f"  {o['result']:48s} n={o['n']:3d}   median error {o['median_err']:.1%} of disturbance   fail rate {o['fail_rate']:.0%}")
    if (run / "diagnosis.json").exists():
        d = json.loads((run / "diagnosis.json").read_text())
        print(f"  failure modes: {d['modes']} -> interventions applied: {d.get('applied')}")
    print(f"-> {run / 'study_report.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="1. reconstruct the training geometries")
    add_model_args(t)
    t.add_argument("--name")
    t.add_argument("--train-cases", nargs="*", help="default: the first --n-train finished cases")
    t.add_argument("--n-train", type=int, default=20)
    t.add_argument("--skip-eval", action="store_true")
    e = sub.add_parser("evaluate", help="2-3. failure maps for a trained run")
    e.add_argument("--run", required=True)
    e.add_argument("--cases", nargs="*")
    add_run_args(e)
    m = sub.add_parser("mitigate", help="4. diagnose, apply interventions, retrain the same cases")
    m.add_argument("--run", required=True)
    m.add_argument("--apply", nargs="+", choices=list(INTERVENTIONS), help="force these interventions")
    m.add_argument("--diagnose-only", action="store_true")
    add_run_args(m)
    u = sub.add_parser("unseen", help="5. unseen geometries from the initial condition only")
    u.add_argument("--run", required=True)
    u.add_argument("--mode", choices=["zero-shot", "physics", "both"], default="both")
    u.add_argument("--cases", nargs="*")
    u.add_argument("--max-cases", type=int)
    u.add_argument("--shard", help="K/N for Slurm arrays")
    u.add_argument("--ft-iters", type=int, default=3000)
    u.add_argument("--ft-lr", type=float, default=5e-4)
    add_run_args(u)
    r = sub.add_parser("report", help="summary of a study")
    r.add_argument("--run", required=True)
    r.add_argument("--fail-threshold", type=float, default=0.3)
    args = ap.parse_args()

    if args.cmd == "report":
        return report(Path(args.run), args.fail_threshold)
    device = get_device(args)

    if args.cmd == "train":
        if args.n_sensors > 25:
            raise SystemExit("--n-sensors must be 25 or fewer")
        ds = dataset_dir(args)
        names = args.train_cases or all_cases(ds)[:args.n_train]
        if not names:
            raise SystemExit(f"no finished cases in {ds} - run combined2d_data.py first")
        run_dir = Path(args.out) / (args.name or f"base_n{args.n_sensors}" + (f"_noise{args.noise:g}" if args.noise else ""))
        print(f"training on {len(names)} geometries -> {run_dir}")
        model = run_training(run_dir, names, args, device)
        if not args.skip_eval:
            print("\nevaluating the training geometries ...")
            evaluate_cases(model, names, args, device, run_dir / "eval_train", "train")
        return

    run = Path(args.run)
    a, saved = run_args(run, args)

    if args.cmd == "evaluate":
        evaluate_cases(load_model(run / "model.pt", device), args.cases or saved["train_cases"], a, device,
                       run / "eval_train", "train")
        return

    if args.cmd == "mitigate":
        if not (run / "eval_train" / "summary.csv").exists():
            evaluate_cases(load_model(run / "model.pt", device), saved["train_cases"], a, device, run / "eval_train", "train")
        rows = read_csv_rows(run / "eval_train" / "summary.csv")
        diag = diagnose(rows, read_csv_rows(run / "history.csv"), a.fail_threshold)
        fixes = args.apply or diag["interventions"]
        diag["applied"] = fixes
        (run / "diagnosis.json").write_text(json.dumps(diag, indent=2))
        print("diagnosis:", json.dumps(diag["evidence"]))
        print("failure modes:", diag["modes"] or "none", "-> interventions:", fixes or "none")
        if args.diagnose_only or not fixes:
            return
        ma, changes = apply_interventions(a, fixes)
        mit = run.parent / f"{run.name}_mitigated"
        print(f"\nretraining the same {len(saved['train_cases'])} geometries with {changes} -> {mit}")
        model = run_training(mit, saved["train_cases"], ma, device)
        after = evaluate_cases(model, saved["train_cases"], ma, device, mit / "eval_train", "train")
        before = {r["case"]: r for r in rows}
        comp = []
        for r in after:
            b = before.get(r["case"])
            if b:
                row = {"case": r["case"], "baseline": float(b["err"]), "mitigated": r["err"],
                       "improvement": (float(b["err"]) - r["err"]) / max(float(b["err"]), 1e-12),
                       "baseline_failed_regions": b["failed_regions"], "mitigated_failed_regions": r["failed_regions"]}
                for reg in ("leading_edge", "near_body", "wake", "upstream", "far_field", "rest"):
                    if f"region_{reg}" in r and b.get(f"region_{reg}") not in (None, ""):
                        row[f"{reg}_before"], row[f"{reg}_after"] = float(b[f"region_{reg}"]), r[f"region_{reg}"]
                comp.append(row)
        write_csv(mit / "comparison.csv", comp)
        (mit / "mitigation.json").write_text(json.dumps({"baseline": str(run), "diagnosis": diag, "changes": changes}, indent=2))
        print(f"\nmedian improvement over {len(comp)} geometries: {np.median([c['improvement'] for c in comp]):+.0%}"
              f" -> {mit / 'comparison.csv'}")
        return

    if args.cmd == "unseen":
        a.ft_iters, a.ft_lr = args.ft_iters, args.ft_lr
        model = load_model(run / "model.pt", device)
        ds = dataset_dir(a)
        names = args.cases or [n for n in all_cases(ds) if n not in set(saved["train_cases"])]
        names = shard_list(names[:args.max_cases] if args.max_cases else names, args.shard)
        tag = f".{args.shard.replace('/', 'of')}" if args.shard else ""
        print(f"{len(names)} unseen geometries, mode {args.mode}")
        rows = []
        for n in names:
            c = Case2D(ds, n, a.n_sensors, 0.0)
            row = {"case": n, "Re": c.Re}
            if args.mode in ("zero-shot", "both"):
                r = failure_map(model, c, device, run / "unseen" / "zero_shot" / n, a.fail_threshold, a.t_ic, not a.no_plots)
                row.update(zero_shot=r["err"], zero_shot_late=r["err_late"], zero_shot_Umag=r["rel_l2_Umag"],
                           zero_shot_failed_regions=";".join(r["failed_regions"]))
                print(f"  {n} zero-shot: error {r['err']:.1%}", flush=True)
            if args.mode in ("physics", "both"):
                d = run / "unseen" / "physics" / n
                t0 = time.time()
                r = failure_map(physics_finetune(model, c, a, device, d), c, device, d, a.fail_threshold, a.t_ic, not a.no_plots)
                row.update(physics=r["err"], physics_late=r["err_late"], physics_Umag=r["rel_l2_Umag"],
                           physics_failed_regions=";".join(r["failed_regions"]), physics_time_s=round(time.time() - t0, 1))
                print(f"  {n} physics-only: error {r['err']:.1%}", flush=True)
            rows.append(row)
        write_csv(run / "unseen" / f"summary{tag}.csv", rows)


if __name__ == "__main__":
    main()