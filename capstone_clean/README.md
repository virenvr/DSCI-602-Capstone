# Capstone (clean implementation) — dataset generation

PINN flow-reconstruction failure-mode study, 2D airfoils. This folder starts the clean implementation
with the dataset: CFD ground truth for **400 airfoils** with **5–25 sensors per airfoil, placed at
random but stratified** over the flow field.

| file | what it does |
|---|---|
| `config.py` | every fixed number of the study (seeds, counts, domain, mesh, Re rule, times, sensors, noise) |
| `airfoils.py` | the 400 random NACA 4-digit airfoils (100 train `afl_000–099`, 300 test `afl_100–399`) + 2D geometry helpers |
| `sensors.py` | stratified random sensor layouts (5, 10, 15, 20, 25), noise, `load_sensors()` |
| `openfoam.py` | writes, meshes and runs the 2D OpenFOAM case; streams every time step and deletes it |
| `generate_dataset.py` | the driver: threshold search → dataset run → index / check |
| `generate_dataset.sbatch` | TIGRIS Slurm array: all 400 airfoils, 12 tasks × 36 cores |
| `foamexec.sh` | loads OpenFOAM's environment (used inside the Apptainer image) |

## The dataset

**Airfoils.** NACA 4-digit: camber 0 (30 %) or 1–6 %, camber position 0.25–0.55, thickness 9–18 %,
angle of attack −4° to 12°, chord 1, leading edge at the origin. Each airfoil has its own seeded random
stream, so the list is reproducible and `afl_000–099` are the same sections as the earlier geometry bank.

**Flow.** Domain 9 × 5 chords (x −2.5…6.5, y −2.5…2.5); one-cell-thick 2D mesh, 64 cells per chord
around the airfoil and 2.5 chords of wake, graded to 8 at the outer boundary. Inlet U = (1, 0), outlet
p = 0, slip sides, no-slip airfoil. Each airfoil's vortex-shedding onset Re_c is found by log-bisection
(Re 40–10000, 7 runs of t = 40); the dataset run uses Re = 0.9 Re_c, impulsive start, t = 0…10.

**Sensors.** For n = 5, 10, 15, 20, 25 the fluid domain is split into n equal-area regions (centroidal
Voronoi) and one sensor is drawn at random in each, so the whole field is covered but positions are
random. Each airfoil and each n get their own draw (seeded by name). Sensors are recorded at every
solver time step (~1000–2000 steps), clean and with 1 % and 5 % Gaussian noise.

```
python sensors.py --airfoils afl_000 afl_250       # preview the layouts (no CFD)
```

**Output** (`data/`): `fields/<afl>.npz` (101 snapshots on 20 000 cells + collocation, outline, boundary
points), `sensors/<afl>.npz`, `cases/<afl>.json`, `threshold/<afl>.json`, OpenFOAM logs, `manifest.json`,
`summary.csv`. Reading sensors:

```python
from sensors import load_sensors
s = load_sensors("data/sensors/afl_000.npz", n=15, noise=0.01)
s["positions"], s["times"], s["u"], s["v"], s["p"], s["u_clean"]
```

## Running

Python 3.9+ with `numpy scipy matplotlib`; OpenFOAM (ESI v1912+ or Foundation 8+) on PATH or through
`--foam-prefix`.

```
python generate_dataset.py list                                    # 400 airfoils, roles
python generate_dataset.py all --only afl_000 afl_100 --quick      # pipeline test (a minute)

# TIGRIS
mkdir -p logs
sbatch --array=0 --export=ALL,ONLY="afl_000 afl_100" generate_dataset.sbatch   # 2 airfoils first
sbatch generate_dataset.sbatch                                                  # all 400
python generate_dataset.py check                                                # 400/400 complete?
```

Re-submitting continues where it stopped (finished airfoils are skipped; `--overwrite` redoes them).
Cost per airfoil is dominated by the threshold search (7 runs of t = 40), roughly 1.5 core-hours (the mesh is built once and reused by all 7 runs), so
the 400 airfoils take about 1.5–2 h per array task with 36 airfoils running at once.
