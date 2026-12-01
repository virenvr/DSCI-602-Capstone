#!/usr/bin/env python3
"""Track C - Reynolds-number generalization.

Default: AIRFOILS ONLY - --n-airfoils (20) airfoils drawn at random (fixed --sample-seed) from the
100 in the geometry bank, each swept over Re:
    train 50 100 200 300 400  |  interp 150 350  |  extrap 600 1000      (20 x 9 = 180 cases)
The draw is deterministic, so every run (and pinn_trackc.py / mitigate_trackc.py) sees the same 20.

--all-families restores the original design: three representative geometries per family, each swept
over Re with splits:

    family   geometries                                     train                 interp     extrap
    cavity   plain unit cavity (Ghia), cav_000, cav_001     100 200 400 600 800 1000   300 700   1500 2000 (+3200 5000 plain)
    channel  chn_000, chn_001, chn_002                      25 50 75 100 150      60 125     200 300
    airfoil  NACA0012 @ 4 deg, NACA2412 @ 8 deg, afl_000    50 100 200 300 400    150 350    600 1000
    step     canonical BFS (expansion 2), first FFS, first rib  50 100 200 300 400  150 250  600 800

Re definitions: cavity U_lid*width/nu, channel and step U_mean*inlet height/nu, airfoil U_inf*chord/nu.
The plain-cavity cases at Re 100, 400, 1000, 3200, 5000 are flagged ghia=True. Mesh resolution and
iteration budget grow above the training range and under-relaxation is lowered; check `converged`
in manifest.json for the extrapolation cases (some of these flows approach unsteadiness).

Output - one self-contained dataset per family:
    data/trackC_reynolds/
        shapes_in_cavity/   fields/  sensors/  openfoam_cases/  manifest.json
        shapes_in_channel/  ...
        airfoils/           ...
        steps/              ...
        index.json          per-dataset case / converged counts and Re definitions
Run one dataset with --family, e.g. --family airfoils (or several: --family steps airfoils).

Examples
    python trackc_reynolds.py --jobs 36                          # 20 random airfoils x 9 Re
    python trackc_reynolds.py --n-airfoils 20 --list             # show the 20 and their cases
    python trackc_reynolds.py --all-families --jobs 36           # original 4-family design
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import CaseSpec, Geometry, cavity, common_parser, rescale_geometry  # noqa: E402
from geometry_bank import (FAMILY_RE_DEF, DENSITY, add_bank_args, airfoil_polygon,  # noqa: E402
                           bank_for, blocks_from_rects, by_family, naca_code, pick_inside_point,
                           run_by_family, validate)

TRACK = "trackC_reynolds"
SPLITS = {
    "cavity": {"train": [100, 200, 400, 600, 800, 1000], "interp_holdout": [300, 700],
               "extrap_holdout": [1500, 2000]},
    "channel": {"train": [25, 50, 75, 100, 150], "interp_holdout": [60, 125], "extrap_holdout": [200, 300]},
    "airfoil": {"train": [50, 100, 200, 300, 400], "interp_holdout": [150, 350], "extrap_holdout": [600, 1000]},
    "step": {"train": [50, 100, 200, 300, 400], "interp_holdout": [150, 250], "extrap_holdout": [600, 800]},
}
PLAIN_CAVITY_EXTRA = [3200, 5000]
GHIA = {100, 400, 1000, 3200, 5000}


def fixed_airfoil(name, m, p, t, aoa):
    body = {"shape": "naca4", "params": {"code": naca_code(m, p, t), "m": m, "p": p, "t": t, "aoa_deg": aoa,
                                         "leading_edge": [1.0, 1.0], "chord": 1.0},
            "polygon": airfoil_polygon(m, p, t, aoa, (1.0, 1.0)).round(10).tolist()}
    g = Geometry(name, "freestream", [0.0, 4.0], [0.0, 2.0], [], DENSITY["airfoil"], 1.0,
                 {"family": "airfoil", "subtype": naca_code(m, p, t), "aoa_deg": aoa}, [body])
    g.inside_point = pick_inside_point(g)
    return g


def canonical_bfs():
    xs, ys, rm = blocks_from_rects((0, 12.0), (0, 2.0), [(0, 1.5, 0, 1.0)])
    return Geometry("bfs_canonical", "channel", xs, ys, rm, DENSITY["step"], 1.0,
                    {"family": "step", "subtype": "bfs", "step_height": 1.0, "expansion_ratio": 2.0},
                    inlet="parabolic")


def representatives(bank):
    fam = by_family(bank)
    steps = fam["step"]
    first = lambda sub: next(g for g in steps if g.params["subtype"] == sub)  # noqa: E731
    plain = cavity("cavity_plain", density=DENSITY["cavity"])
    plain.params.update(family="cavity", subtype="plain")
    reps = {
        "cavity": [plain, *fam["cavity"][:2]],
        "channel": fam["channel"][:3],
        "airfoil": [fixed_airfoil("naca0012_a4", 0.0, 0.4, 0.12, 4.0),
                    fixed_airfoil("naca2412_a8", 0.02, 0.4, 0.12, 8.0), fam["airfoil"][0]],
        "step": [canonical_bfs(), first("ffs"), first("rib")],
    }
    for geos in reps.values():
        for g in geos:
            if probs := validate(g):
                raise SystemExit(f"representative geometry {g.name} invalid: {probs}")
    return reps


def numerics(family, split, re):
    """(mesh density factor, max iterations, U relaxation)."""
    if split != "extrap_holdout":
        return 1.0, 8000, 0.9
    if family == "cavity" and re > 2000:
        return 2.0, 30000, 0.6
    return 1.5, 15000, 0.7


def random_airfoils(bank, n, seed):
    """n airfoils drawn without replacement from the bank's airfoil family (deterministic)."""
    pool = by_family(bank)["airfoil"]
    if n > len(pool):
        raise SystemExit(f"--n-airfoils {n}: the bank has only {len(pool)} airfoils")
    pick = np.sort(np.random.default_rng(seed).choice(len(pool), n, replace=False))
    geos = [pool[i] for i in pick]
    for g in geos:
        if probs := validate(g):
            raise SystemExit(f"airfoil {g.name} invalid: {probs}")
    return {"airfoil": geos}


def build_cases(bank, args=None):
    cases = []
    if args is not None and not args.all_families:
        groups = random_airfoils(bank, args.n_airfoils, args.sample_seed)
    else:
        groups = representatives(bank)
    for family, geos in groups.items():
        for g in geos:
            splits = {k: list(v) for k, v in SPLITS[family].items()}
            if g.name == "cavity_plain":
                splits["extrap_holdout"] += PLAIN_CAVITY_EXTRA
            for split, res in splits.items():
                for re in res:
                    scale, max_iter, relax = numerics(family, split, re)
                    geo = g if scale == 1.0 else rescale_geometry(g, scale)
                    cases.append(CaseSpec(
                        f"{g.name}_Re{re:04d}", geo, re, max_iter=max_iter, relax_U=relax,
                        tags={"track": "C", "family": family, "geometry": g.name,
                              "subtype": g.params["subtype"], "split": split,
                              "ghia": g.name == "cavity_plain" and re in GHIA,
                              "Re_definition": FAMILY_RE_DEF[family]}))
    return cases


def main():
    p = common_parser(__doc__.splitlines()[0])
    add_bank_args(p)
    p.add_argument("--n-airfoils", type=int, default=20, help="random airfoils to sweep over Re")
    p.add_argument("--sample-seed", type=int, default=0, help="seed of the random airfoil draw")
    p.add_argument("--all-families", action="store_true",
                   help="original design: 3 representative geometries in each of the 4 families")
    args = p.parse_args()
    if not args.all_families:
        args.family = ["airfoils"]
    cases = build_cases(bank_for(args), args)
    if not args.all_families:
        names = sorted({c.tags["geometry"] for c in cases})
        print(f"Track C: {len(names)} random airfoils (seed {args.sample_seed}) x "
              f"{len(cases) // max(len(names), 1)} Re = {len(cases)} cases: {' '.join(names)}")
    run_by_family(TRACK, cases, args)


if __name__ == "__main__":
    main()