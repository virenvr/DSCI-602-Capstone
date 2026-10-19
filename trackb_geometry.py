"""Track B - geometry-dependent flows over 400 random geometries.

Uses the shared geometry bank (geometry_bank.py; built once into data/geometry_bank/ and
validated - every geometry passes, 0 invalid placements). Four families, 100 geometries each:
    cavity   lid-driven cavity (aspect ratio 0.75-1.5) with 1-3 shapes        Re = 400  (lid, width)
    channel  no-slip 6x1 channel, parabolic inlet, 1-3 shapes                 Re = 100  (mean U, height)
    airfoil  random NACA 4-digit at -4..12 deg, slip far-field                Re = 200  (chord)
    step     backward/forward-facing step, wall rib(s), open groove           Re = 200  (mean U, inlet height)
Shapes = circle, ellipse, square, rectangle, triangle at random size / aspect / rotation; curved and
rotated bodies are meshed body-fitted with snappyHexMesh, steps exactly with blockMesh.

Every geometry is tagged with its family, subtype and a deterministic train/val/test split
(80/10/10, from the geometry name). Each solved case also gets nested sensor sets.

Output - one self-contained dataset per family:
    data/trackB_geometry/
        shapes_in_cavity/   fields/  sensors/  openfoam_cases/  manifest.json
        shapes_in_channel/  ...
        airfoils/           ...
        steps/              ...
        index.json          per-dataset case / converged counts and Re definitions
    in each dataset:
        fields/<geometry>.npz   dense field: x, y, u, v, p, bnd_<patch>_x/y (incl. obstacle), meta
        sensors/<geometry>.npz  nested sensor sets; read with foam_common.load_sensor_set()
    and data/geometry_bank/: bank.json, validation_report.json, preview_<family>.png
Run one dataset with --family, e.g. --family airfoils (or several: --family steps airfoils).

Usage:
    python trackB_geometry.py --list
    python trackB_geometry.py --family airfoils                   # one dataset
    python trackB_geometry.py --only cav_00 --density-scale 0.5   # quick look at a few cases
    python trackB_geometry.py --jobs 32                           # everything
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import CaseSpec, common_parser  # noqa: E402
from geometry_bank import FAMILY_RE_DEF, add_bank_args, bank_for, run_by_family, split_label  # noqa: E402

TRACK = "trackB_geometry"
REF_RE = {"cavity": 400, "channel": 100, "airfoil": 200, "step": 200}


def build_cases(bank):
    cases = []
    for g in bank:
        fam = g.params["family"]
        cases.append(CaseSpec(g.name, g, REF_RE[fam], max_iter=8000,
                              tags={"track": "B", "family": fam, "subtype": g.params["subtype"],
                                    "split": split_label(g.name), "Re_definition": FAMILY_RE_DEF[fam]}))
    return cases


def main():
    p = common_parser(__doc__.splitlines()[0])
    add_bank_args(p)
    args = p.parse_args()
    run_by_family(TRACK, build_cases(bank_for(args)), args)


if __name__ == "__main__":
    main()