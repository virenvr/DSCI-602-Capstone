#!/bin/bash -l
#SBATCH --job-name=retry_conv
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --constraint=gg
#SBATCH --array=0-14
#SBATCH --cpus-per-task=15
#SBATCH --mem=48g
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/retry_conv_%A_%a.out
#
# Re-run every case that did NOT converge, split over 15 parallel jobs (15 cases each for 225),
# raising the SIMPLE iteration limit each round until the case converges or the rounds run out.
#
#   export SCRIPT=trackc_reynolds.py TRACK_DIR=data/trackC_reynolds
#   bash retry_unconverged.sbatch list          # 1. freeze the list of unconverged cases
#   sbatch retry_unconverged.sbatch             # 2. 15 parallel jobs share that list
#
# SCRIPT     the dataset script that made the cases (trackb_geometry.py, trackc_reynolds.py, ...)
# TRACK_DIR  its output folder; every manifest.json under it is read
# SCALES     iteration multipliers, one round each (default "3 10 30": 3x, then 10x, then 30x)
# EXTRA      any other options the script needs, e.g. "--family airfoils"
# LIST       the frozen case list (default retry_cases.txt), written by step 1
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
LIST=${LIST:-retry_cases.txt}
: "${SCRIPT:?set SCRIPT, e.g. SCRIPT=trackc_reynolds.py}"
: "${TRACK_DIR:?set TRACK_DIR, e.g. TRACK_DIR=data/trackC_reynolds}"
SCALES=${SCALES:-"3 10 30"}
N=${SLURM_ARRAY_TASK_COUNT:-15}
K=${SLURM_ARRAY_TASK_ID:-0}
FOAM_PREFIX=${FOAM_PREFIX:-"/usr/bin/apptainer exec $HOME/openfoam.sif bash $HOME/foamexec.sh"}
eval "$(conda shell.bash hook)" && conda activate "${CFD_ENV:-cfd}"

if [ "$1" = list ]; then          # step 1: every unconverged case, one per line, frozen in $LIST
python - "$TRACK_DIR" > "$LIST" <<'EOF'
import json, sys
from pathlib import Path
bad = set()
for m in Path(sys.argv[1]).rglob("manifest.json"):
    for c in json.loads(m.read_text()).get("cases", []):
        if c.get("status") != "failed" and not c.get("converged"):
            bad.add(c["case"])
print("\n".join(sorted(bad)))
EOF
    echo "$(grep -c . "$LIST") unconverged cases -> $LIST"
    exit 0
fi
[ -f "$LIST" ] || { echo "no $LIST - run: bash retry_unconverged.sbatch list"; exit 1; }

# this task's share of the frozen list: every N-th case, starting at K
MINE=$(awk -v k="$K" -v n="$N" 'NF && (NR-1) % n == k' "$LIST" | tr '\n' ' ')
echo "task $K/$N on $(hostname): $(echo $MINE | wc -w) cases: $MINE"
[ -z "$MINE" ] && { echo "nothing to do"; exit 0; }

# keep only the cases of a list that are still not converged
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
           --foam-prefix "$FOAM_PREFIX" ${EXTRA:-} || true
done
MINE=$(still_bad $MINE)
echo "still not converged after the last round: ${MINE:-none}"
echo "finished $(date)"