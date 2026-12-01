#!/bin/bash -l
#SBATCH --job-name=trackc_cfd
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --constraint=gg                  # CPU-only nodes
#SBATCH --cpus-per-task=36               # one case per core
#SBATCH --mem=96g
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/trackc_cfd_%A_%a.out
#
# Track C dataset in five chained steps (trackc_reynolds.py):
#   1. geometry   build the N_AIRFOILS airfoils once (afl_000 ...; data/geometry_bank/bank.json)
#   2. Reynolds   one job per Reynolds number (9 jobs), all airfoils at that Re, all at the same time:
#                   train 50 100 200 300 400 | interpolation 150 350 | extrapolation 600 1000
#                 Re 600 and 1000 are ~10x slower per case; HIGH_RE_SHARDS > 1 splits each into that many jobs.
#                 A case still not converged after CASE_TIME_LIMIT minutes is stopped: its fields are saved
#                 (flagged hit_time_limit) and it is set aside, so no job waits hours on a few slow cases.
#   3. collect    once every Re job has ended: lists the stopped cases (and any that failed or are
#                 missing) in data/trackC_reynolds/airfoils/retry_cases.txt
#   4. retry      reruns those cases from the start with no time limit (RETRY_TIME_LIMIT), RETRY_TASKS jobs
#   5. manifest   rebuilds data/trackC_reynolds/airfoils/manifest.json
#
#   mkdir -p logs
#   bash capstone_clean/trackc_dataset.sbatch --submit                    # all five steps, chained
#   N_AIRFOILS=3 bash capstone_clean/trackc_dataset.sbatch --submit       # quick check: 3 airfoils
#   bash capstone_clean/trackc_dataset.sbatch --tasks                     # which job runs what
#
# Submit from ~/DSCI-602-Capstone (data goes to its data/ folder). The Python scripts (trackc_reynolds.py,
# geometry_bank.py, foam_common.py) are taken from this script's folder if they are there (capstone_clean/),
# otherwise from the submit folder.
# Re-submitting continues: the bank is reused and finished cases are skipped.
#
# Settings (environment variables when submitting):
#   N_AIRFOILS      airfoils (the same 400 as capstone_clean)                   [400]
#   HIGH_RE_SHARDS  jobs for each of Re 600 and 1000 (1 = all 400 cases in one job) [1]
#   CASE_TIME_LIMIT  minutes before a case is stopped and set aside (0 = no limit) [60]
#   RETRY_TIME_LIMIT minutes per case in the retry (0 = none: up to the iteration cap) [0]
#   RETRY_TASKS      jobs sharing the retry list                                  [4]
#   EXTRA           more trackc_reynolds.py arguments, e.g. "--overwrite"
#   PY_ENV          venv folder or conda env with numpy/scipy/matplotlib          [cfd]
#   APPTAINER       apptainer binary (set it: the spack lookup is ambiguous on TIGRIS)
#   FOAM_PREFIX     how to start OpenFOAM (default: $APPTAINER exec ~/openfoam.sif bash ~/foamexec.sh)
# Logs: logs/trackc_geom_<job>.out, logs/trackc_cfd_<job>_<task>.out, logs/trackc_collect_<job>.out,
#       logs/trackc_retry_<job>_<task>.out, logs/trackc_manifest_<job>.out

N_AIRFOILS=${N_AIRFOILS:-400}
HIGH_RE_SHARDS=${HIGH_RE_SHARDS:-1}
CASE_TIME_LIMIT=${CASE_TIME_LIMIT:-60}
RETRY_TIME_LIMIT=${RETRY_TIME_LIMIT:-0}
RETRY_TASKS=${RETRY_TASKS:-4}
TRACK_DIR=data/trackC_reynolds/airfoils
RE_ALL=(50 100 150 200 300 350 400 600 1000)

task_table() {   # one line per array task: "<Re> <shard> <n_shards>"
    local re s n
    for re in "${RE_ALL[@]}"; do
        n=1; [ "$re" -ge 600 ] && n=$HIGH_RE_SHARDS
        for ((s = 0; s < n; s++)); do echo "$re $s $n"; done
    done
}
N_TASKS=$(task_table | wc -l)

if [ "${1:-}" = "--tasks" ]; then
    i=0; task_table | while read -r re s n; do
        echo "task $i: Re $re, airfoils k with k % $n == $s  ($(( (N_AIRFOILS - s + n - 1) / n )) cases)"; i=$((i + 1)); done
    exit 0
fi
if [ "${1:-}" = "--submit" ]; then
    mkdir -p logs
    SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)       # Slurm runs a copy of this file: remember where it is
    export SCRIPT_DIR N_AIRFOILS HIGH_RE_SHARDS CASE_TIME_LIMIT RETRY_TIME_LIMIT RETRY_TASKS
    SMALL=(--cpus-per-task=2 --mem=8g --time=1:00:00)
    G=$(sbatch --parsable --job-name=trackc_geom "${SMALL[@]}" \
              --output=logs/trackc_geom_%j.out --export=ALL,STAGE=geometry "$0") || exit 1
    C=$(sbatch --parsable --dependency=afterok:$G --array=0-$((N_TASKS - 1)) --export=ALL,STAGE=cases "$0") || exit 1
    L=$(sbatch --parsable --dependency=afterany:$C --job-name=trackc_collect "${SMALL[@]}" \
              --output=logs/trackc_collect_%j.out --export=ALL,STAGE=collect "$0") || exit 1
    R=$(sbatch --parsable --dependency=afterok:$L --array=0-$((RETRY_TASKS - 1)) --job-name=trackc_retry \
              --output=logs/trackc_retry_%A_%a.out --export=ALL,STAGE=retry "$0") || exit 1
    M=$(sbatch --parsable --dependency=afterany:$R --job-name=trackc_manifest --time=2:00:00 \
              --output=logs/trackc_manifest_%j.out --export=ALL,STAGE=manifest "$0") || exit 1
    echo "Track C, $N_AIRFOILS airfoils x 9 Re:"
    echo "  1. geometry  job $G"
    echo "  2. Reynolds  job $C  ($N_TASKS tasks: one per Re$( [ "$HIGH_RE_SHARDS" -gt 1 ] && echo ", Re 600 and 1000 split in $HIGH_RE_SHARDS"); a case is set aside after $CASE_TIME_LIMIT min)"
    echo "  3. collect   job $L  (lists the set-aside cases)"
    echo "  4. retry     job $R  ($RETRY_TASKS tasks, $( [ "$RETRY_TIME_LIMIT" = 0 ] && echo "no time limit" || echo "$RETRY_TIME_LIMIT min per case"))"
    echo "  5. manifest  job $M"
    echo "Watch: squeue -u \$USER"
    exit 0
fi

set -eo pipefail
trap 'echo "ERROR: line $LINENO failed (exit $?): $BASH_COMMAND"' ERR   # never fail silently
cd "${SLURM_SUBMIT_DIR:-$PWD}"
STAGE=${STAGE:-cases}
TASK=${SLURM_ARRAY_TASK_ID:-0}
echo "Track C $STAGE${SLURM_ARRAY_TASK_ID:+ task $TASK} on $(hostname), $(date)"
PYDIR=$PWD
[ -n "${SCRIPT_DIR:-}" ] && [ -f "$SCRIPT_DIR/trackc_reynolds.py" ] && PYDIR=$SCRIPT_DIR
for f in trackc_reynolds.py geometry_bank.py foam_common.py; do
    [ -f "$PYDIR/$f" ] || { echo "ERROR: $PYDIR/$f not found"; exit 1; }
done
echo "scripts from: $PYDIR    data in: $PWD/data"

# ---- Python -------------------------------------------------------------------------------------
PY_ENV=${PY_ENV:-${CFD_ENV:-cfd}}
if [ -f "$PY_ENV/bin/activate" ]; then source "$PY_ENV/bin/activate"
elif [ -f "$HOME/$PY_ENV/bin/activate" ]; then source "$HOME/$PY_ENV/bin/activate"
else
    CONDA=$(command -v conda || ls "$HOME"/miniconda3/bin/conda "$HOME"/anaconda3/bin/conda 2>/dev/null | head -1 || true)
    [ -n "$CONDA" ] || { echo "ERROR: cannot activate '$PY_ENV' (no venv folder, no conda)"; exit 1; }
    eval "$("$CONDA" shell.bash hook)"
    conda activate "$PY_ENV"
fi
python -c "import numpy, scipy, matplotlib" || { echo "ERROR: $(command -v python) lacks numpy/scipy/matplotlib"; exit 1; }

# ---- step 1: the airfoils -----------------------------------------------------------------------
if [ "$STAGE" = geometry ]; then
    python -u "$PYDIR/geometry_bank.py" --n "$N_AIRFOILS" --out data/geometry_bank
    echo "finished $(date)"
    exit 0
fi

# ---- step 3: collect the cases to rerun ------------------------------------------------------------
if [ "$STAGE" = collect ]; then
    python - "$TRACK_DIR" "$N_AIRFOILS" "${RE_ALL[@]}" <<'PYCODE'
import json, sys
from pathlib import Path
import numpy as np
track, n = Path(sys.argv[1]), int(sys.argv[2])
res = [int(r) for r in sys.argv[3:]]
stopped, missing, unconverged = [], [], 0
for k in range(n):
    for re in res:
        name = f"afl_{k:03d}_Re{re:04d}"
        f = track / "fields" / f"{name}.npz"
        if not f.exists():
            missing.append(name)               # failed, or its job ended before it ran
            continue
        meta = json.loads(np.load(f)["meta"].item())
        if meta.get("hit_time_limit"):
            stopped.append(name)
        elif not meta.get("converged"):
            unconverged += 1                    # ran to the iteration cap: a rerun would end the same way
retry = sorted(stopped + missing)
(track / "retry_cases.txt").write_text("".join(f"{c}\n" for c in retry))
print(f"{n * len(res)} cases: {len(stopped)} stopped at the time limit, {len(missing)} failed or missing, "
      f"{unconverged} ran to the iteration cap without converging (not rerun)")
print(f"{len(retry)} cases to rerun -> {track / 'retry_cases.txt'}")
PYCODE
    echo "finished $(date)"
    exit 0
fi

# ---- OpenFOAM: native if blockMesh is on PATH, else the Apptainer image ---------------------------
if [ -z "${FOAM_PREFIX+set}" ]; then
    if command -v blockMesh >/dev/null; then
        FOAM_PREFIX=""
    else
        A=${APPTAINER:-$(command -v apptainer 2>/dev/null || true)}
        if [ -z "$A" ] && command -v spack >/dev/null; then A="$(spack location -i apptainer 2>/dev/null || true)/bin/apptainer"; fi
        [ -x "$A" ] || { echo "ERROR: apptainer not found ('$A') - export APPTAINER=/full/path/bin/apptainer before submitting"; exit 1; }
        [ -f "$HOME/openfoam.sif" ] || { echo "ERROR: $HOME/openfoam.sif not found"; exit 1; }
        FX=""
        for f in "$HOME/foamexec.sh" "$PWD/foamexec.sh" "$PWD/capstone_clean/foamexec.sh"; do
            [ -f "$f" ] && { FX=$f; break; }
        done
        [ -n "$FX" ] || { echo "ERROR: foamexec.sh not found"; exit 1; }
        FOAM_PREFIX="$A exec $HOME/openfoam.sif bash $FX"
    fi
fi
export FOAM_PREFIX OMP_NUM_THREADS=1
echo "OpenFOAM via: ${FOAM_PREFIX:-native}"
$FOAM_PREFIX sh -c 'echo "  $WM_PROJECT $WM_PROJECT_VERSION"; command -v blockMesh' \
    || { echo "ERROR: OpenFOAM does not start through: $FOAM_PREFIX (squashfuse on PATH?)"; exit 1; }
ARGS=(--n-geometries "$N_AIRFOILS" --n-random "$N_AIRFOILS" --random-only --foam-prefix "$FOAM_PREFIX"
      --clean-cases --jobs "${SLURM_CPUS_PER_TASK:-36}")

# ---- step 4: rerun the collected cases from the start ----------------------------------------------
if [ "$STAGE" = retry ]; then
    LIST=$TRACK_DIR/retry_cases.txt
    [ -f "$LIST" ] || { echo "ERROR: $LIST not found (the collect job did not run)"; exit 1; }
    mapfile -t ALLR < "$LIST"
    N_RT=${SLURM_ARRAY_TASK_COUNT:-1}
    MINE=()
    for ((k = TASK; k < ${#ALLR[@]}; k += N_RT)); do MINE+=("${ALLR[$k]}"); done
    echo "retry: ${#ALLR[@]} cases in all, ${#MINE[@]} in this job, time limit $RETRY_TIME_LIMIT min (0 = none)"
    [ ${#MINE[@]} -gt 0 ] || { echo "nothing to rerun"; exit 0; }
    python -u "$PYDIR/trackc_reynolds.py" "${ARGS[@]}" --only "${MINE[@]}" --overwrite \
        --case-time-limit "$RETRY_TIME_LIMIT" ${EXTRA:-}
    echo "finished $(date)"
    exit 0
fi

# ---- step 5: manifest -----------------------------------------------------------------------------
if [ "$STAGE" = manifest ]; then            # every case done: this pass skips them all and rewrites the manifest
    python -u "$PYDIR/trackc_reynolds.py" "${ARGS[@]}" ${EXTRA:-} | tail -3
    echo "finished $(date)"
    exit 0
fi

# ---- step 2: one Reynolds number (or a share of it) -------------------------------------------------
read -r RE SHARD NSH <<< "$(task_table | sed -n "$((TASK + 1))p")"
[ -n "$RE" ] || { echo "ERROR: no task $TASK (there are $N_TASKS)"; exit 1; }
CASES=()
for ((k = SHARD; k < N_AIRFOILS; k += NSH)); do CASES+=("$(printf 'afl_%03d_Re%04d' "$k" "$RE")"); done
echo "Re $RE (share $((SHARD + 1)) of $NSH): ${#CASES[@]} cases"
python -u "$PYDIR/trackc_reynolds.py" "${ARGS[@]}" --only "${CASES[@]}" --case-time-limit "$CASE_TIME_LIMIT" ${EXTRA:-}
echo "finished $(date)"
