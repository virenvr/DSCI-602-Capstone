#!/bin/bash -l
#SBATCH --job-name=retry_conv
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --constraint=gg
#SBATCH --array=0-14
#SBATCH --cpus-per-task=15
#SBATCH --mem=48g
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/vr8762/DSCI-602-Capstone/logs/retry_conv_%A_%a.out
#
# Re-run every Track C case that did NOT converge, 15 parallel jobs x 15 cases,
# raising the SIMPLE iteration limit each round until the case converges or the rounds run out.
#   mkdir -p /home/vr8762/DSCI-602-Capstone/logs && sbatch retry_unconverged.sh
set -eo pipefail
ROOT=/home/vr8762/DSCI-602-Capstone
cd "$ROOT"
DATA_DIR=${DATA_DIR:-$ROOT/data}
SCRIPT=${SCRIPT:-$ROOT/trackc_reynolds.py}
TRACK_DIR=${TRACK_DIR:-$DATA_DIR/trackC_reynolds}
LIST=${LIST:-$ROOT/unconverged_trackc.txt}
SCALES=${SCALES:-"3 10 30"}
N=${SLURM_ARRAY_TASK_COUNT:-15}
K=${SLURM_ARRAY_TASK_ID:-0}
APPTAINER=${APPTAINER:-/.autofs/tools/spack/opt/spack/linux-rhel9-neoverse_v2/gcc-12.3.1/apptainer-1.1.9-zoqmhina4wcy2ylggnaqdvjm7thuh45c/bin/apptainer}
FOAM_PREFIX=${FOAM_PREFIX:-"$APPTAINER exec $HOME/openfoam.sif bash $HOME/foamexec.sh"}
eval "$(conda shell.bash hook)" && conda activate "${CFD_ENV:-cfd}"
[ -x "$APPTAINER" ] || { echo "Apptainer not found at $APPTAINER"; exit 1; }
[ -f "$SCRIPT" ] || { echo "dataset script not found: $SCRIPT"; exit 1; }
[ -f "$LIST" ] || { echo "no case list at $LIST"; exit 1; }

MINE=$(awk -v k="$K" -v n="$N" 'NF && (NR-1) % n == k' "$LIST" | tr '\n' ' ')
echo "task $K/$N on $(hostname): $(echo $MINE | wc -w) cases: $MINE"
[ -z "$MINE" ] && { echo "nothing to do"; exit 0; }

still_bad() {
python - "$TRACK_DIR" "$@" <<'EOF'
import json, sys
from pathlib import Path
root, want = Path(sys.argv[1]), set(sys.argv[2:])
done = set()
for m in root.rglob("manifest.json"):
    for c in json.loads(m.read_text()).get("cases", []):
        if c["case"] in want and c.get("converged"):
            done.add(c["case"])
print(" ".join(sorted(want - done)))
EOF
}

for s in $SCALES; do
    MINE=$(still_bad $MINE)
    [ -z "$MINE" ] && break
    echo "=== round: iterations x$s for $(echo $MINE | wc -w) cases  $(date)"
    python -u "$SCRIPT" --only $MINE --overwrite --iter-scale "$s" --jobs "$SLURM_CPUS_PER_TASK" \
           --data-dir "$DATA_DIR" --foam-prefix "$FOAM_PREFIX" ${EXTRA:-} || true
done
MINE=$(still_bad $MINE)
echo "still not converged after the last round: ${MINE:-none}"
echo "finished $(date)"
