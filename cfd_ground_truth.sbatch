#!/bin/bash -l
#SBATCH --job-name=cfd_gt
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --constraint=gg                  # CPU-only nodes (no GPU queue wait)
#SBATCH --array=0-3                      # 4 tasks x 25 airfoils = all 100
#SBATCH --cpus-per-task=36               # one airfoil per core (each 2D run is serial)
#SBATCH --mem=96g
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/cfd_gt_%A_%a.out
#
# Ground-truth CFD for the combined 2D airfoil study (combined2d_data.py), with all logs kept.
#
#   mkdir -p logs
#   sbatch cfd_ground_truth.sbatch                                         # all 100 airfoils
#   sbatch --array=0 --export=ALL,ONLY="afl_000 afl_001" cfd_ground_truth.sbatch   # quick check first
#   sbatch --export=ALL,ONLY="$(printf 'afl_%03d ' $(seq 0 19))" cfd_ground_truth.sbatch  # the 20 training airfoils
#
# Per airfoil: (1) shedding-threshold search (log-bisection of short transient runs) -> Re_c,
#              (2) 10 s transient run at 0.9 x Re_c from uniform flow, sensors at every time step.
# Re-submitting after a timeout continues: finished thresholds and cases are skipped.
#
# Settings (--export=ALL,NAME=value):
#   ONLY       restrict to these airfoils                        [all 100]
#   STEP       all | threshold | simulate                        [all]
#   DATA_ARGS  extra combined2d_data.py arguments, e.g. "--sensor-levels 10 25 --t-end 10"
#   CFD_ENV    conda env or venv with numpy/scipy/matplotlib     [cfd]
#   APPTAINER  apptainer binary [PATH, then spack];  FOAM_PREFIX  full OpenFOAM prefix (overrides)
#
# Logs
#   logs/cfd_gt_<job>_<task>.out                   this task: progress per airfoil, summary table
#   logs/cfd_gt_summary_task<task>.csv             per airfoil: status, Re_c, Re, cells, seconds, error
#   data/combined2d/airfoils/threshold/<case>.json        threshold search result (every run's amplitudes)
#   data/combined2d/airfoils/threshold/logs/<case>/Re*/   OpenFOAM logs of each search run (gzipped)
#   data/combined2d/airfoils/openfoam_cases/<case>/       dataset run: mesh, settings, log.*.gz
#   data/combined2d/airfoils/cases/<case>.json            metadata (or the error if it failed)
# Ground truth: data/combined2d/airfoils/fields/ and sensors/ (+ manifest.json)

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
TASK=${SLURM_ARRAY_TASK_ID:-0}
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
STEP=${STEP:-all}
echo "cfd ground truth: task $TASK of $N_TASKS on $(hostname), $(date)"

# ---- Python environment ----------------------------------------------------------------------
CFD_ENV=${CFD_ENV:-cfd}
if [ -f "$CFD_ENV/bin/activate" ]; then source "$CFD_ENV/bin/activate"
elif [ -f "$HOME/$CFD_ENV/bin/activate" ]; then source "$HOME/$CFD_ENV/bin/activate"
else
    CONDA=$(command -v conda || ls "$HOME"/miniconda3/bin/conda "$HOME"/anaconda3/bin/conda 2>/dev/null | head -1)
    [ -n "$CONDA" ] || { echo "ERROR: cannot activate '$CFD_ENV' (no venv folder, no conda)"; exit 1; }
    eval "$("$CONDA" shell.bash hook)"
    conda activate "$CFD_ENV"
fi
python -c "import numpy, scipy, matplotlib" || { echo "ERROR: $(command -v python) lacks numpy/scipy/matplotlib"; exit 1; }

# ---- OpenFOAM: native if blockMesh is on PATH, else the Apptainer image ------------------------
if [ -z "${FOAM_PREFIX+set}" ]; then
    if command -v blockMesh >/dev/null; then
        FOAM_PREFIX=""
    else
        A=${APPTAINER:-$(command -v apptainer 2>/dev/null || true)}
        if [ -z "$A" ] && command -v spack >/dev/null; then A="$(spack location -i apptainer 2>/dev/null)/bin/apptainer"; fi
        [ -x "$A" ] || { echo "ERROR: apptainer not found (PATH or spack) - set APPTAINER=/full/path/bin/apptainer"; exit 1; }
        [ -f "$HOME/openfoam.sif" ] || { echo "ERROR: $HOME/openfoam.sif not found"; exit 1; }
        FOAM_PREFIX="$A exec $HOME/openfoam.sif bash $HOME/foamexec.sh"
    fi
fi
export FOAM_PREFIX
echo "OpenFOAM via: ${FOAM_PREFIX:-native}"
$FOAM_PREFIX sh -c 'echo "  $WM_PROJECT $WM_PROJECT_VERSION"; command -v blockMesh' \
    || { echo "ERROR: OpenFOAM does not start through: $FOAM_PREFIX"; exit 1; }

# ---- run ---------------------------------------------------------------------------------------
SEL=(${ONLY:+--only $ONLY} --shard "$TASK/$N_TASKS")
CASES=$(python combined2d_data.py list "${SEL[@]}")
echo "airfoils in this task ($(echo $CASES | wc -w)): $CASES"
[ -n "$CASES" ] || { echo "nothing to do"; exit 0; }
export OMP_NUM_THREADS=1
python -u combined2d_data.py "$STEP" "${SEL[@]}" --jobs "${SLURM_CPUS_PER_TASK:-36}" --clean-cases ${DATA_ARGS:-}
python combined2d_data.py index > /dev/null

# ---- summary of this task's airfoils -----------------------------------------------------------
mkdir -p logs
python - "$TASK" $CASES <<'EOF'
import csv, json, sys
from pathlib import Path
task, names = sys.argv[1], sys.argv[2:]
root = Path("data/combined2d/airfoils")
rows = []
for n in names:
    c = root / "cases" / f"{n}.json"
    t = root / "threshold" / f"{n}.json"
    meta = json.loads(c.read_text()) if c.exists() else {}
    thr = json.loads(t.read_text()) if t.exists() else {}
    status = meta.get("status") or ("threshold only" if thr else "not run")
    rows.append({"case": n, "status": status, "Re_c": thr.get("Re_c"), "threshold": thr.get("status"),
                 "Re": meta.get("Re"), "n_cells": meta.get("n_cells"), "snapshots": meta.get("n_snapshots"),
                 "sensor_steps": meta.get("n_sensor_steps"), "threshold_s": thr.get("seconds"),
                 "dataset_s": meta.get("seconds_total"), "error": meta.get("error")})
out = Path(f"logs/cfd_gt_summary_task{task}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
fmt = lambda v, s="": "-" if v in (None, "") else (f"{v:{s}}" if s else str(v))
print(f"\n{'case':9s} {'status':15s} {'Re_c':>8s} {'Re':>8s} {'cells':>7s} {'thr min':>8s} {'run min':>8s}")
for r in rows:
    print(f"{r['case']:9s} {r['status']:15s} {fmt(r['Re_c'], '.0f'):>8s} {fmt(r['Re'], '.0f'):>8s} "
          f"{fmt(r['n_cells']):>7s} {fmt(r['threshold_s'] and r['threshold_s'] / 60, '.0f'):>8s} "
          f"{fmt(r['dataset_s'] and r['dataset_s'] / 60, '.0f'):>8s}" + (f"  {r['error']}" if r["error"] else ""))
ok = sum(r["status"] == "ok" for r in rows)
print(f"\n{ok} of {len(rows)} airfoils ok -> {out}")
EOF
echo "finished $(date)"
