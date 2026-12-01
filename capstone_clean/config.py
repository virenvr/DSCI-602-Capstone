"""
config.py - every fixed choice of the study in one place.

Units: chord = 1, free-stream speed U_inf = 1, so Re = 1 / nu and one time unit = one chord passage.
"""

# ---- airfoils -------------------------------------------------------------------------------------
SEED = 20261019          # master seed: the same seed always gives the same 400 airfoils
N_TRAIN = 100            # afl_000 ... afl_099  -> PINN training set
N_TEST = 300             # afl_100 ... afl_399  -> unseen test set
N_AIRFOILS = N_TRAIN + N_TEST
OUTLINE_POINTS = 100     # points per surface (upper / lower) of the NACA outline

# random NACA 4-digit section: max camber m, its position p, thickness t, angle of attack (nose up)
P_SYMMETRIC = 0.3        # probability of a symmetric section (m = 0)
CAMBER = (0.01, 0.06)
CAMBER_POS = (0.25, 0.55)
THICKNESS = (0.09, 0.18)
AOA_DEG = (-4.0, 12.0)

# ---- flow domain and mesh -------------------------------------------------------------------------
DOMAIN = ((-2.5, 6.5), (-2.5, 2.5))     # x and y extent in chords, leading edge at the origin
DZ = 0.05                               # thickness of the one-cell 2D slab (front/back faces "empty")
MESH_FINE = 64.0                        # cells per chord around the airfoil and near wake
MESH_FAR = 8.0                          # cells per chord at the outer boundary

# ---- Reynolds number: just below the vortex-shedding onset of each airfoil -------------------------
RE_MIN, RE_MAX = 40.0, 10000.0          # bracket of the log-bisection for the onset Re_c
BISECT_ITERS = 6
T_SEARCH = 40.0                         # length of each search run
SEARCH_FINE, SEARCH_FAR = 48.0, 8.0     # (coarser) search mesh
SHED_AMP = 5e-3                         # "sheds": v one chord behind the TE oscillates by at least this
SHED_RATIO = 0.9                        #          and is not decaying (last quarter >= 0.9 x third quarter)
RE_FRACTION = 0.9                       # dataset Re = 0.9 x Re_c

# ---- dataset run ----------------------------------------------------------------------------------
T_END = 10.0                            # impulsive start from uniform flow, run to t = 10
SNAP_DT = 0.1                           # field snapshots every 0.1 (101 snapshots incl. t = 0)
MAX_CO = 0.9
EVAL_POINTS = 20000                     # cells kept in the field snapshots (weighted to body and wake)
COLLOC_POINTS = 40000                   # extra cell centres for PDE collocation
SURFACE_POINTS = 2000                   # points on the airfoil outline

# ---- sensors --------------------------------------------------------------------------------------
SENSOR_LEVELS = (5, 10, 15, 20, 25)     # sensor counts: 5 to 25 in steps of 5
SENSOR_MARGIN = 0.05                    # minimum distance of a sensor from the airfoil surface
SENSOR_SPREAD = 0.6                     # draw inside the inner 60 % of each region (no two sensors touch)
NOISE_LEVELS = (0.0, 0.01, 0.05)        # Gaussian noise, sigma = level x std of the field over the domain

# ---- quick mode (pipeline test only: tiny meshes, short runs) --------------------------------------
QUICK = dict(search_fine=8.0, search_far=4.0, t_search=4.0, bisect_iters=1,
             fine=10.0, far=4.0, t_end=1.0, snap_dt=0.25,
             eval_points=2000, colloc_points=3000, surface_points=400)
