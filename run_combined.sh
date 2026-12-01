#!/bin/bash
# Combined study (A-B-C-D), end to end on TIGRIS - one command submits everything:
#
#   CFD data (shedding threshold per airfoil + 10 s transient run, 100 airfoils)
#     -> train on 20 airfoils + failure maps + diagnosis + mitigation (retrain the same 20)
#     -> 80 unseen airfoils from the initial condition (zero-shot + physics-only fine-tune)
#     -> report
#
#   mkdir -p logs
#   bash run_combined.sh                    # everything, PINNs on CPU nodes
#   bash run_combined.sh --from train       # CFD already done: start at the PINN
#   bash run_combined.sh --from unseen      # model already trained
#   bash run_combined.sh --gpu              # PINN stages on a GH200 instead of CPU nodes
#
# Needs next to it: combined2d_data.py geom2d.py pinn_combined2d.py combined2d.sbatch
# foam_common.py geometry_bank.py. Every stage skips finished work, so re-running this after a
# timeout continues where it stopped.
# Settings: N_SENSORS (25), ITERS (30000), FT_ITERS (3000), e.g.  ITERS=20000 bash run_combined.sh
set -e
FROM=data
GPU=0
while [ $# -gt 0 ]; do
    case $1 in
        --from) FROM=$2; shift 2 ;;
        --gpu) GPU=1; shift ;;
        *) echo "unknown option $1 (use --from data|train|unseen|report, --gpu)"; exit 1 ;;
    esac
done
case $FROM in data|train|unseen|report) ;; *) echo "--from must be data, train, unseen or report"; exit 1 ;; esac
cd "$(dirname "$0")"
mkdir -p logs
[ -f combined2d.sbatch ] || { echo "missing combined2d.sbatch"; exit 1; }

ACCT="--account=navier-stokes --partition=tigris"
CPU="--constraint=gg"                                   # CPU-only nodes: no GPU queue
if [ $GPU = 1 ]; then PINN="--gres=gpu:gh200:1 --cpus-per-task=8 --mem=64g"
else PINN="$CPU --cpus-per-task=36 --mem=64g"; fi
N_SENSORS=${N_SENSORS:-25}
ITERS=${ITERS:-30000}
FT_ITERS=${FT_ITERS:-3000}

# sub <name> <stage> <dependency or ""> <resources> [array tasks] [extra exports]
sub() {
    local name=$1 stage=$2 dep=$3 res=$4 n=${5:-1} extra=$6
    local arr=""
    [ "$n" -gt 1 ] && arr="--array=0-$((n - 1))"
    sbatch --parsable $ACCT $res $arr ${dep:+--dependency=$dep} --job-name="$name" \
           --output="logs/${name}_%A_%a.out" \
           --export="ALL,STAGE=$stage,N_TASKS=$n,N_SENSORS=$N_SENSORS${extra:+,$extra}" combined2d.sbatch
}
order="data train unseen report"
pos() { echo $order | tr ' ' '\n' | grep -n "^$1$" | cut -d: -f1; }
want() { [ "$(pos $1)" -ge "$(pos $FROM)" ]; }

dep=""
if want data; then
    J=$(sub comb_data data "" "$CPU --cpus-per-task=36 --mem=96g --time=1-00:00:00" 4)
    echo "CFD data          job $J (4 tasks x 25 airfoils)"; dep="afterany:$J"
fi
if want train; then
    J=$(sub comb_train train "$dep" "$PINN --time=1-00:00:00" 1 "PINN_ARGS=--iters $ITERS")
    echo "train + mitigate  job $J"; dep="afterok:$J"
fi
if want unseen; then
    J=$(sub comb_unseen unseen "$dep" "$PINN --time=12:00:00" 8 "UNSEEN_ARGS=--ft-iters $FT_ITERS")
    echo "80 unseen         job $J (8 tasks x 10 airfoils)"; dep="afterany:$J"
fi
J=$(sub comb_report report "$dep" "--cpus-per-task=2 --mem=8g --time=0:30:00")
echo "report            job $J"
echo
echo "watch:   squeue -u \$USER        logs: logs/comb_*"
echo "results: results/combined2d/base_n${N_SENSORS}/   (+ _mitigated, unseen/, study_report.csv)"