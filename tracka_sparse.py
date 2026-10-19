"""Track A - sparse-data flow reconstruction.

Dense ground truth: 2D lid-driven cavity at Re = 100, 400, 1000 (128 x 128 cells).
Each dense field is then subsampled into "sensor" sets over
    sensor count x noise level x placement strategy x seed
so reconstruction error / failure can be mapped against data sparsity, noise and placement.

Output (data/trackA_sparse/):
    fields/<case>.npz         dense cell-centre field: x, y, u, v, p, bnd_<patch>_x/y, meta (JSON)
    sparse/<case>/*.npz       sensor sets: idx (into the dense field), x, y, noisy u/v/p, clean u/v/p
    openfoam_cases/<case>/    full OpenFOAM case + logs
    manifest.json

Usage:
    python trackA_sparse_data.py                       # full run
    python trackA_sparse_data.py --density-scale 0.25  # quick smoke test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foam_common import CaseSpec, cavity, common_parser, run_track, write_sparse_sets  # noqa: E402

TRACK = "trackA_sparse"
RE_LIST = [100, 400, 1000]

N_SENSORS = [10, 25, 50, 100, 250, 500, 1000]
NOISE = [0.0, 0.01, 0.05, 0.10]           # fraction of each field's std
STRATEGIES = ["random", "rakes", "clustered"]
SEEDS = [0, 1, 2]


def build_cases():
    return [CaseSpec(name=f"cavity_Re{re:04d}", geometry=cavity("cavity_AR1", density=128),
                     Re=re, max_iter=8000, tags={"track": "A", "role": "sparse_ground_truth"})
            for re in RE_LIST]


def main():
    args = common_parser(__doc__.splitlines()[0]).parse_args()
    metas = run_track(TRACK, build_cases(), args)
    if metas:
        write_sparse_sets(Path(args.data_dir).resolve() / TRACK, metas,
                          N_SENSORS, NOISE, STRATEGIES, SEEDS)


if __name__ == "__main__":
    main()