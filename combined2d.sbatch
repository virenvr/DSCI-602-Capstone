#!/bin/bash -l
#SBATCH --job-name=c2d
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --output=logs/c2d_%x_%A_%a.out
#
# Every stage of the combined study; run_combined.sh chains them with the right resources.
#   STAGE=data     shedding threshold + 10 s transient run for this task's airfoils
#   STAGE=train    PINN on 20 airfoils, failure maps, diagnosis + mitigation on the same 20
#   STAGE=unseen   the other 80 from the initial condition: zero-shot + physics-only
#   STAGE=report   study summary

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
STAGE=${STAGE:?set STAGE}
N_TASKS=${N_TASKS:-1}
TASK=${SLURM_ARRAY_TASK_ID:-0}
APPTAINER=${APPTAINER:-/usr/bin/apptainer}
export FOAM_PREFIX=${FOAM_PREFIX:-"$APPTAINER exec $HOME/openfoam.sif bash $HOME/foamexec.sh"}
activate() {
    if [ -f "$1/bin/activate" ]; then source "$1/bin/activate"
    elif [ -f "$HOME/$1/bin/activate" ]; then source "$HOME/$1/bin/activate"
    else eval "$(conda shell.bash hook)" && conda activate "$1"; fi
}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
RUN=results/combined2d/${RUN_NAME:-base_n25}
echo "stage $STAGE  task $TASK/$N_TASKS  on $(hostname)  $(date)"

case $STAGE in
data)
    activate "${CFD_ENV:-cfd}"
    # 2D runs are serial: one airfoil per core
    python -u combined2d_data.py all --shard "$TASK/$N_TASKS" --jobs "${SLURM_CPUS_PER_TASK:-36}" --clean-cases ${DATA_ARGS:-}
    python -u combined2d_data.py index
    ;;
train)
    activate "${PINN_ENV:-pinns}"
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
    python -u pinn_combined2d.py train --n-sensors "${N_SENSORS:-25}" --name "${RUN_NAME:-base_n25}" ${PINN_ARGS:-}
    python -u pinn_combined2d.py mitigate --run "$RUN"
    ;;
unseen)
    activate "${PINN_ENV:-pinns}"
    [ -f "${RUN}_mitigated/model.pt" ] && RUN=${RUN}_mitigated
    python -u pinn_combined2d.py unseen --run "$RUN" --mode both --shard "$TASK/$N_TASKS" ${UNSEEN_ARGS:-}
    ;;
report)
    activate "${PINN_ENV:-pinns}"
    python -u pinn_combined2d.py report --run "$RUN"
    ;;
*)  echo "unknown STAGE=$STAGE"; exit 1 ;;
esac
echo "finished $(date)"