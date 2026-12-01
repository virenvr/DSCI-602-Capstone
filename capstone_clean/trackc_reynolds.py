"""Track C - Reynolds-number generalization over airfoils.

Each airfoil is swept over Re (U_inf * chord / nu) with splits:

    train 50 100 200 300 400  |  interp_holdout 150 350  |  extrap_holdout 600 1000      (9 cases each)

Airfoils (default: the three representatives, as in the existing dataset):
    naca0012_a4   NACA 0012 at 4 deg
    naca2412_a8   NACA 2412 at 8 deg
    afl_000       the first airfoil of the geometry bank
--n-random N adds N airfoils drawn at random (fixed --sample-seed) from the bank; --random-only uses only
those (e.g. --n-random 20 --random-only: 20 random airfoils x 9 Re = 180 cases).

Mesh resolution grows above the training range (1.5x) and under-relaxation is lowered; check
`converged` in manifest.json for the extrapolation cases (some of these flows approach unsteadiness).

Output - data/trackC_reynolds/airfoils/   fields/  sensors/  openfoam_cases/  manifest.json
(+ data/trackC_reynolds/index.json)

Examples
    python trackc_reynolds.py --list
    python trackc_reynolds.py --jobs 27                               # 3 airfoils x 9 Re
    python trackc_reynolds.py --n-random 20 --random-only --jobs 36   # 20 random bank airfoils x 9 Re
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import CaseSpec, Geometry, common_parser, rescale_geometry  # noqa: E402
from geometry_bank import (DENSITY, FAMILY_RE_DEF, add_bank_args, airfoil_polygon, bank_for,  # noqa: E402
                           by_family, naca_code, pick_inside_point, run_by_family, validate)

TRACK = "trackC_reynolds"
SPLITS = {"train": [50, 100, 200, 300, 400], "interp_holdout": [150, 350], "extrap_holdout": [600, 1000]}


def fixed_airfoil(name, m, p, t, aoa):
    body = {"shape": "naca4", "params": {"code": naca_code(m, p, t), "m": m, "p": p, "t": t, "aoa_deg": aoa,
                                         "leading_edge": [1.0, 1.0], "chord": 1.0},
            "polygon": airfoil_polygon(m, p, t, aoa, (1.0, 1.0)).round(10).tolist()}
    g = Geometry(name, "freestream", [0.0, 4.0], [0.0, 2.0], [], DENSITY["airfoil"], 1.0,
                 {"family": "airfoil", "subtype": naca_code(m, p, t), "aoa_deg": aoa}, [body])
    g.inside_point = pick_inside_point(g)
    return g


def representatives(bank):
    return [fixed_airfoil("naca0012_a4", 0.0, 0.4, 0.12, 4.0),
            fixed_airfoil("naca2412_a8", 0.02, 0.4, 0.12, 8.0), by_family(bank)["airfoil"][0]]


def random_airfoils(bank, n, seed):
    """n airfoils drawn without replacement from the bank (deterministic)."""
    pool = by_family(bank)["airfoil"]
    if n > len(pool):
        raise SystemExit(f"--n-random {n}: the bank has only {len(pool)} airfoils (raise --n-geometries)")
    return [pool[i] for i in np.sort(np.random.default_rng(seed).choice(len(pool), n, replace=False))]


def numerics(split):
    """(mesh density factor, max iterations, U relaxation)."""
    return (1.0, 8000, 0.9) if split != "extrap_holdout" else (1.5, 15000, 0.7)


def build_cases(geos):
    cases = []
    for g in geos:
        if probs := validate(g):
            raise SystemExit(f"airfoil {g.name} invalid: {probs}")
        for split, res in SPLITS.items():
            for re in res:
                scale, max_iter, relax = numerics(split)
                geo = g if scale == 1.0 else rescale_geometry(g, scale)
                cases.append(CaseSpec(
                    f"{g.name}_Re{re:04d}", geo, re, max_iter=max_iter, relax_U=relax,
                    tags={"track": "C", "family": "airfoil", "geometry": g.name, "subtype": g.params["subtype"],
                          "split": split, "Re_definition": FAMILY_RE_DEF["airfoil"]}))
    return cases


def main():
    p = common_parser(__doc__.splitlines()[0])
    add_bank_args(p)
    p.add_argument("--n-random", type=int, default=0, help="add this many random bank airfoils")
    p.add_argument("--random-only", action="store_true", help="only the random airfoils (no representatives)")
    p.add_argument("--sample-seed", type=int, default=0, help="seed of the random airfoil draw")
    args = p.parse_args()
    bank = bank_for(args)
    geos = [] if args.random_only else representatives(bank)
    if args.n_random:
        geos += [g for g in random_airfoils(bank, args.n_random, args.sample_seed) if g.name not in {x.name for x in geos}]
    cases = build_cases(geos)
    print(f"Track C: {len(geos)} airfoils x {len(cases) // max(len(geos), 1)} Re = {len(cases)} cases: "
          + " ".join(g.name for g in geos))
    run_by_family(TRACK, cases, args)


if __name__ == "__main__":
    main()
