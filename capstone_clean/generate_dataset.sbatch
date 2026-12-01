#!/bin/bash -l
#SBATCH --job-name=airfoil_cfd
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --constraint=gg                  # CPU-only nodes
#SBATCH --array=0-11                     # 12 tasks x ~34 airfoils = all 400 (one airfoil per core)
#SBATCH --cpus-per-task=36
#SBATCH --mem=96g
#SBATCH --time=12:00:00                 # ~1.5 core-hours per airfoil -> ~2 h per task; margin for slow nodes
#SBATCH --output=logs/airfoil_cfd_%A_%a.out
#
# CFD ground truth for the 400 airfoils (100 train afl_000-099, 300 test afl_100-399), with stratified
# random sensors (5, 10, 15, 20, 25 per airfoil). See generate_dataset.py for what each airfoil runs.
#
#   mkdir -p logs
#   sbatch --array=0 --export=ALL,ONLY="afl_000 afl_100" generate_dataset.sbatch   # check 2 airfoils first
#   sbatch generate_dataset.sbatch                                                  # all 400
#   python generate_dataset.py check                                                # afterwards
#
# Re-submitting after a timeout or failure continues: finished airfoils are skipped.
# Each array task takes every N-th airfoil (N = array size), so any array size works; keep
# airfoils per task <= cpus-per-task (400 / 12 = 34 <= 36).
#
# Settings (--export=ALL,NAME=value):
#   ONLY         only these airfoils, e.g. "afl_000 afl_100"
#   STEP         all | threshold | simulate                          [all]
#   EXTRA        more generate_dataset.py arguments, e.g. "--quick" or "--overwrite"
#   DATA_DIR     output folder                                       [data]
#   PY_ENV       venv folder or conda env with numpy/scipy/matplotlib [cfd]
#   FOAM_PREFIX  how to start OpenFOAM: "" = on PATH; default = Apptainer image $HOME/openfoam.sif
#   APPTAINER    apptainer binary [PATH, then spack]
#
# Output: $DATA_DIR/{fields,sensors,cases,threshold,openfoam}/, manifest.json, summary.csv
# Logs:   logs/airfoil_cfd_<job>_<task>.out (one line per airfoil), $DATA_DIR/openfoam/<afl>/log.*.gz,
#         $DATA_DIR/threshold/logs/<afl>/Re*.log.gz

set -eo pipefail
trap 'echo "ERROR: line $LINENO failed (exit $?): $BASH_COMMAND"' ERR   # never fail silently
cd "${SLURM_SUBMIT_DIR:-$PWD}"
TASK=${SLURM_ARRAY_TASK_ID:-0}
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
DATA_DIR=${DATA_DIR:-data}
echo "airfoil CFD: task $TASK of $N_TASKS on $(hostname), $(date)"

# ---- Python -------------------------------------------------------------------------------------
PY_ENV=${PY_ENV:-cfd}
if [ -f "$PY_ENV/bin/activate" ]; then source "$PY_ENV/bin/activate"
elif [ -f "$HOME/$PY_ENV/bin/activate" ]; then source "$HOME/$PY_ENV/bin/activate"
else
    CONDA=$(command -v conda || ls "$HOME"/miniconda3/bin/conda "$HOME"/anaconda3/bin/conda 2>/dev/null | head -1 || true)
    [ -n "$CONDA" ] || { echo "ERROR: cannot activate '$PY_ENV' (no venv folder, no conda)"; exit 1; }
    eval "$("$CONDA" shell.bash hook)"
    conda activate "$PY_ENV"
fi
python -c "import numpy, scipy, matplotlib" || { echo "ERROR: $(command -v python) lacks numpy/scipy/matplotlib"; exit 1; }

# ---- OpenFOAM: native if blockMesh is on PATH, else the Apptainer image ---------------------------
if [ -z "${FOAM_PREFIX+set}" ]; then
    if command -v blockMesh >/dev/null; then
        FOAM_PREFIX=""
    else
        A=${APPTAINER:-$(command -v apptainer 2>/dev/null || true)}
        if [ -z "$A" ] && command -v spack >/dev/null; then A="$(spack location -i apptainer 2>/dev/null || true)/bin/apptainer"; fi
        [ -x "$A" ] || { echo "ERROR: apptainer not found (PATH or spack: '$A') - set APPTAINER=/full/path/bin/apptainer"; exit 1; }
        [ -f "$HOME/openfoam.sif" ] || { echo "ERROR: $HOME/openfoam.sif not found"; exit 1; }
        FX=$PWD/foamexec.sh
        [ -f "$HOME/foamexec.sh" ] && FX=$HOME/foamexec.sh     # the one launch.sh used, if there is one
        FOAM_PREFIX="$A exec $HOME/openfoam.sif bash $FX"
    fi
fi
export FOAM_PREFIX
echo "OpenFOAM via: ${FOAM_PREFIX:-native}"
$FOAM_PREFIX sh -c 'echo "  $WM_PROJECT $WM_PROJECT_VERSION"; command -v blockMesh' \
    || { echo "ERROR: OpenFOAM does not start through: $FOAM_PREFIX"; exit 1; }

# ---- run: cases on node-local scratch, results to $DATA_DIR ----------------------------------------
WORK=${TMPDIR:-/tmp}/airfoil_cfd_${SLURM_JOB_ID:-$$}_$TASK
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
SEL=(--data-dir "$DATA_DIR" --shard "$TASK/$N_TASKS" ${ONLY:+--only $ONLY})
python generate_dataset.py list "${SEL[@]}" | tail -1
export OMP_NUM_THREADS=1
python -u generate_dataset.py "${STEP:-all}" "${SEL[@]}" --work-dir "$WORK" \
    --jobs "${SLURM_CPUS_PER_TASK:-36}" ${EXTRA:-}
python generate_dataset.py check "${SEL[@]}" || true
echo "finished $(date)"
