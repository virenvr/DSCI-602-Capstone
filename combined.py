"""Track A-B-C-D - combined: nested sparse sensors x random geometry x Reynolds number.

Takes the first K geometries per family from the shared 400-geometry bank (K = 15 by default,
--geoms-per-family) and runs each over a per-family Re grid:

    family   train Re        interp   extrap      (Re definition)
    cavity   100 400 1000    700      2000        U_lid * width / nu
    channel  50 100 150      125      300         U_mean * height / nu
    airfoil  100 200 400     300      800         U_inf * chord / nu
    step     100 200 400     300      800         U_mean * inlet height / nu

Every case is tagged with family, subtype, geom_split (deterministic 80/20 train/test per
geometry) and re_split, and gets nested sensor sets (25 inside 50 inside ... 800, one fixed noise
draw per level), so failures can be attributed to sparsity, noise, geometry, Re or their interaction.

Output - one self-contained dataset per family:
    data/trackABCD_combined/
        shapes_in_cavity/   fields/  sensors/  openfoam_cases/  manifest.json
        shapes_in_channel/  ...
        airfoils/           ...
        steps/              ...
        index.json          per-dataset case / converged counts and Re definitions
Run one dataset with --family, e.g. --family airfoils (or several: --family steps airfoils).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import CaseSpec, common_parser, rescale_geometry  # noqa: E402
from geometry_bank import FAMILY_RE_DEF, add_bank_args, bank_for, by_family, run_by_family, split_label  # noqa: E402

TRACK = "trackABCD_combined"
RE_SPLITS = {
    "cavity": {"train": [100, 400, 1000], "interp_holdout": [700], "extrap_holdout": [2000]},
    "channel": {"train": [50, 100, 150], "interp_holdout": [125], "extrap_holdout": [300]},
    "airfoil": {"train": [100, 200, 400], "interp_holdout": [300], "extrap_holdout": [800]},
    "step": {"train": [100, 200, 400], "interp_holdout": [300], "extrap_holdout": [800]},
}


def build_cases(bank, per_family):
    cases = []
    for family, geos in by_family(bank).items():
        for g in geos[:per_family]:
            geom_split = split_label(g.name, (("train", 0.8), ("test", 0.2)))
            for re_split, res in RE_SPLITS[family].items():
                for re in res:
                    extrap = re_split == "extrap_holdout"
                    geo = rescale_geometry(g, 1.5) if extrap else g
                    cases.append(CaseSpec(
                        f"{g.name}_Re{re:04d}", geo, re,
                        max_iter=15000 if extrap else 8000, relax_U=0.7 if extrap else 0.9,
                        tags={"track": "ABCD", "family": family, "geometry": g.name,
                              "subtype": g.params["subtype"], "geom_split": geom_split,
                              "re_split": re_split, "Re_definition": FAMILY_RE_DEF[family]}))
    return cases


def main():
    p = common_parser(__doc__.splitlines()[0])
    add_bank_args(p)
    p.add_argument("--geoms-per-family", type=int, default=15, help="geometries taken from each family")
    args = p.parse_args()
    run_by_family(TRACK, build_cases(bank_for(args), args.geoms_per_family), args)


if __name__ == "__main__":
    main()