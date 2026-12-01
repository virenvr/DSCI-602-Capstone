"""
foam_common.py - shared OpenFOAM machinery for the PINN failure-mode datasets.

Every track script builds a list of CaseSpec objects and hands them to run_track(), which
  1. writes a complete 2D, steady, laminar, incompressible OpenFOAM case per spec,
  2. meshes it:
       - blockMesh multi-block grid (solid blocks removed for steps / ribs / grooves), and
       - if the geometry has curved or rotated bodies (shapes, airfoils): snappyHexMesh on top of
         a one-cell-thick background mesh, giving body-fitted 2D cells,
  3. solves to steady state with simpleFoam (OpenFOAM.com / Foundation <= 10) or
     `foamRun -solver incompressibleFluid` (Foundation >= 11) - detected automatically,
  4. exports cell-centre fields + boundary face centres to NumPy .npz (centroids are computed
     straight from constant/polyMesh, so no postProcess / function objects are needed),
  5. writes/merges a manifest.json for the track.

Sensor data:
  write_sparse_sets()     independent random sets per (n, noise)          - used by Track A
  write_nested_sensors()  nested sets (25 inside 50 inside ...), one fixed noise draw per level
                          per case, read back with load_sensor_set()      - Tracks B, C, ABCD

Python side needs only numpy. OpenFOAM must be on PATH (source its bashrc / `module load`),
or reachable through --foam-prefix (e.g. "apptainer exec openfoam.sif").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from itertools import islice
from pathlib import Path

import numpy as np

DZ = 0.05  # thickness of the one-cell 2D mesh

# ======================================================================================
# Geometry
# ======================================================================================


@dataclass
class Geometry:
    """2D domain = rectangular grid of blocks (some solid) + optional free bodies.

    xs, ys       block edges; the domain is split into (len(xs)-1) x (len(ys)-1) blocks
    removed      [(i, j), ...] blocks that are solid (steps, ribs, groove walls) - meshed exactly
    kind         "cavity":     top boundary is a moving lid, all other boundaries no-slip
                 "channel":    inlet x-min, outlet x-max, all other boundaries no-slip
                 "freestream": inlet x-min, outlet x-max, top/bottom slip ("sides")
    density      cells per unit length (same in x and y)
    L_ref        reference length in Re = U_ref * L_ref / nu
    bodies       [{"shape": str, "params": {...}, "polygon": [[x, y], ...]}, ...] solid bodies
                 inside the domain, meshed with snappyHexMesh (patch "obstacle")
    inside_point a fluid point [x, y] at a background cell centre (snappy locationInMesh)
    inlet        "uniform" or "parabolic" (mean velocity = U_ref over the inlet height)
    """
    name: str
    kind: str
    xs: list
    ys: list
    removed: list = field(default_factory=list)
    density: float = 128.0
    L_ref: float = 1.0
    params: dict = field(default_factory=dict)
    bodies: list = field(default_factory=list)
    inside_point: list | None = None
    inlet: str = "uniform"


def cavity(name="cavity", width=1.0, height=1.0, density=128.0, obstacle=None):
    """Lid-driven cavity, lid on top. obstacle=(cx, cy, size) adds a square solid block."""
    params = {"width": width, "height": height, "aspect_ratio": height / width}
    if obstacle is None:
        return Geometry(name, "cavity", [0.0, width], [0.0, height], [], density, width, params)
    cx, cy, s = obstacle
    xs = [0.0, cx - s / 2, cx + s / 2, width]
    ys = [0.0, cy - s / 2, cy + s / 2, height]
    if not (0 < xs[1] < xs[2] < width and 0 < ys[1] < ys[2] < height):
        raise ValueError(f"obstacle {obstacle} does not fit inside the cavity")
    params.update(obstacle_center=[cx, cy], obstacle_size=s)
    return Geometry(name, "cavity", xs, ys, [(1, 1)], density, width, params)


def background_cells(geo: Geometry):
    """(ncx per x-segment, ncy per y-segment) of the blockMesh grid."""
    ncx = [max(1, round((geo.xs[i + 1] - geo.xs[i]) * geo.density)) for i in range(len(geo.xs) - 1)]
    ncy = [max(1, round((geo.ys[j + 1] - geo.ys[j]) * geo.density)) for j in range(len(geo.ys) - 1)]
    return ncx, ncy


# ======================================================================================
# blockMeshDict / STL / snappyHexMeshDict generation
# ======================================================================================

# Local hex corners: 0..3 at z=0 counter-clockwise from (i, j), 4..7 the same at z=DZ.
_FACE_LOCAL = {"xmin": (0, 4, 7, 3), "xmax": (1, 2, 6, 5), "ymin": (0, 1, 5, 4), "ymax": (3, 7, 6, 2)}
_NEIGHBOUR = {"xmin": (-1, 0), "xmax": (1, 0), "ymin": (0, -1), "ymax": (0, 1)}
_PATCH_TYPE = {"lid": "wall", "inlet": "patch", "outlet": "patch", "walls": "wall", "sides": "patch",
               "obstacle": "wall", "frontAndBack": "empty"}
_PATCH_ORDER = ["lid", "inlet", "outlet", "walls", "sides", "obstacle", "frontAndBack"]


def _classify(geo, direction, inside, ni, nj):
    nx, ny = len(geo.xs) - 1, len(geo.ys) - 1
    if inside:  # neighbour block exists but is solid
        interior = 0 < ni < nx - 1 and 0 < nj < ny - 1
        return "obstacle" if interior else "walls"
    if geo.kind == "cavity":
        return "lid" if direction == "ymax" else "walls"
    side = "sides" if geo.kind == "freestream" else "walls"
    return {"xmin": "inlet", "xmax": "outlet"}.get(direction, side)


def block_mesh_dict(geo: Geometry, dz=DZ):
    nx, ny = len(geo.xs) - 1, len(geo.ys) - 1
    solid = {tuple(b) for b in geo.removed}
    blocks = [(i, j) for j in range(ny) for i in range(nx) if (i, j) not in solid]

    def corners(i, j):
        return [(i, j, 0), (i + 1, j, 0), (i + 1, j + 1, 0), (i, j + 1, 0),
                (i, j, 1), (i + 1, j, 1), (i + 1, j + 1, 1), (i, j + 1, 1)]

    used = sorted({c for b in blocks for c in corners(*b)}, key=lambda c: (c[2], c[1], c[0]))
    vid = {c: n for n, c in enumerate(used)}
    ncx, ncy = background_cells(geo)

    patches: dict[str, list] = {}
    hexes = []
    for i, j in blocks:
        v = [vid[c] for c in corners(i, j)]
        hexes.append(f"    hex ({' '.join(map(str, v))}) ({ncx[i]} {ncy[j]} 1) simpleGrading (1 1 1)")
        for d, local in _FACE_LOCAL.items():
            ni, nj = i + _NEIGHBOUR[d][0], j + _NEIGHBOUR[d][1]
            inside = 0 <= ni < nx and 0 <= nj < ny
            if inside and (ni, nj) not in solid:
                continue  # internal face between two fluid blocks
            patches.setdefault(_classify(geo, d, inside, ni, nj), []).append([v[k] for k in local])
        patches.setdefault("frontAndBack", []).extend([[v[0], v[3], v[2], v[1]], [v[4], v[5], v[6], v[7]]])

    verts = "\n".join(f"    ({geo.xs[i]:.10g} {geo.ys[j]:.10g} {k * dz:.10g})" for i, j, k in used)
    bnd = []
    names = [p for p in _PATCH_ORDER if p in patches]
    for name in names:
        faces = "\n".join(f"            ({' '.join(map(str, f))})" for f in patches[name])
        bnd.append(f"    {name}\n    {{\n        type {_PATCH_TYPE[name]};\n"
                   f"        faces\n        (\n{faces}\n        );\n    }}")
    body = (f"convertToMeters 1;\n\nvertices\n(\n{verts}\n);\n\nblocks\n(\n" + "\n".join(hexes) +
            "\n);\n\nedges\n(\n);\n\nboundary\n(\n" + "\n".join(bnd) + "\n);\n\nmergePatchPairs\n(\n);\n")
    n_cells = sum(ncx[i] * ncy[j] for i, j in blocks)
    return foam_file("dictionary", "blockMeshDict", body), names, n_cells


def bodies_stl(bodies, z0=-0.5, z1=0.55):
    """ASCII STL: each body polygon extruded through the slab (open prism - no caps needed)."""
    out = ["solid obstacle"]
    for b in bodies:
        P = np.asarray(b["polygon"], float)
        for k in range(len(P)):
            (ax, ay), (bx, by) = P[k], P[(k + 1) % len(P)]
            q = [(ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)]
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                out.append("  facet normal 0 0 0\n    outer loop")
                out += [f"      vertex {x:.10g} {y:.10g} {z:.10g}" for x, y, z in tri]
                out.append("    endloop\n  endfacet")
    out.append("endsolid obstacle")
    return "\n".join(out) + "\n"


def snappy_dict(geo: Geometry, dz=DZ):
    """snappyHexMesh without refinement, so the mesh stays one cell thick (exactly 2D).
    Snap controls are kept lean: heavier settings cost minutes per airfoil for no visible gain."""
    x, y = geo.inside_point
    return foam_file("dictionary", "snappyHexMeshDict", f"""
castellatedMesh true;
snap            true;
addLayers       false;

geometry
{{
    obstacle {{ type triSurfaceMesh; file "obstacle.stl"; }}
}}

castellatedMeshControls
{{
    maxLocalCells 20000000;
    maxGlobalCells 40000000;
    minRefinementCells 0;
    maxLoadUnbalance 0.1;
    nCellsBetweenLevels 1;
    features ();
    refinementSurfaces {{ obstacle {{ level (0 0); patchInfo {{ type wall; }} }} }}
    resolveFeatureAngle 30;
    refinementRegions {{}}
    locationInMesh ({x:.10g} {y:.10g} {dz / 2:.10g});
    insidePoint    ({x:.10g} {y:.10g} {dz / 2:.10g});
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 30;
    nRelaxIter 5;
    nFeatureSnapIter 5;
    implicitFeatureSnap true;
    explicitFeatureSnap false;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes true; layers {{}} expansionRatio 1.0; finalLayerThickness 0.3; minThickness 0.1;
    nGrow 0; featureAngle 60; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3;
    nSmoothThickness 10; maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3;
    minMedianAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 50;
}}

meshQualityControls
{{
    maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80;
    minVol 1e-30; minTetQuality -1e30; minArea -1; minTwist -1; minDeterminant 0.001;
    minFaceWeight 0.02; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
    relaxed {{ maxNonOrtho 75; }}
}}

mergeTolerance 1e-6;
""")


# ======================================================================================
# Case definition and file writers
# ======================================================================================


@dataclass
class CaseSpec:
    name: str
    geometry: Geometry
    Re: float
    U_ref: float = 1.0
    lid_profile: str = "uniform"     # "uniform" (Ghia benchmark) or "regularized" 16x^2(1-x)^2
    max_iter: int = 6000
    relax_U: float = 0.9
    relax_p: float = 1.0
    tol_p: float = 1e-6
    tol_U: float = 1e-7
    tags: dict = field(default_factory=dict)

    @property
    def nu(self):
        return self.U_ref * self.geometry.L_ref / self.Re


def foam_file(cls, obj, body):
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {cls};\n    object      {obj};\n}}\n\n{body.strip()}\n")


def _vector_list(values):
    lst = "\n".join(f"({u:.10g} 0 0)" for u in values)
    return f"nonuniform List<vector> {len(values)}\n(\n{lst}\n)"


def _u_file(spec: CaseSpec, patches, profiles=None):
    """profiles: {patch: x-velocity per face} for nonuniform lid / inlet profiles."""
    U, profiles = spec.U_ref, profiles or {}
    entries = []
    for name in patches:
        if name in profiles:
            bc = f"type fixedValue;\n        value {_vector_list(profiles[name])};"
        elif name in ("lid", "inlet"):
            bc = f"type fixedValue;\n        value uniform ({U:g} 0 0);"
        elif name == "outlet":
            bc = "type inletOutlet;\n        inletValue uniform (0 0 0);\n        value uniform (0 0 0);"
        elif name == "sides":
            bc = "type slip;"
        elif name == "frontAndBack":
            bc = "type empty;"
        else:
            bc = "type noSlip;"
        entries.append(f"    {name}\n    {{\n        {bc}\n    }}")
    body = ("dimensions [0 1 -1 0 0 0 0];\n\ninternalField uniform (0 0 0);\n\nboundaryField\n{\n"
            + "\n".join(entries) + "\n}")
    return foam_file("volVectorField", "U", body)


def _p_file(patches):
    entries = []
    for name in patches:
        bc = {"outlet": "type fixedValue;\n        value uniform 0;",
              "frontAndBack": "type empty;"}.get(name, "type zeroGradient;")
        entries.append(f"    {name}\n    {{\n        {bc}\n    }}")
    body = ("dimensions [0 2 -2 0 0 0 0];\n\ninternalField uniform 0;\n\nboundaryField\n{\n"
            + "\n".join(entries) + "\n}")
    return foam_file("volScalarField", "p", body)


def expected_patches(geo: Geometry):
    names = block_mesh_dict(geo)[1]
    if geo.bodies and "obstacle" not in names:
        names = names[:-1] + ["obstacle", names[-1]]
    return names


def write_case(spec: CaseSpec, case_dir: Path):
    """Write a complete OpenFOAM case. Returns (expected patch names, background cell count)."""
    case_dir = Path(case_dir)
    geo = spec.geometry
    for sub in ("0", "constant", "system"):
        (case_dir / sub).mkdir(parents=True, exist_ok=True)
    bmd, _, n_cells = block_mesh_dict(geo)
    patches = expected_patches(geo)
    nu = f"{spec.nu:.10g}"
    n_orth = 1 if geo.bodies else 0  # snapped cells are mildly non-orthogonal
    files = {
        "system/blockMeshDict": bmd,
        "system/controlDict": foam_file("dictionary", "controlDict", f"""
application     simpleFoam;
solver          incompressibleFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {spec.max_iter};
deltaT          1;
writeControl    timeStep;
writeInterval   {spec.max_iter};
purgeWrite      0;
writeFormat     ascii;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable true;
"""),
        "system/fvSchemes": foam_file("dictionary", "fvSchemes", """
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default         Gauss linear;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
"""),
        # SIMPLE is read by simpleFoam, PIMPLE by Foundation's incompressibleFluid; both are harmless.
        "system/fvSolution": foam_file("dictionary", "fvSolution", f"""
solvers
{{
    p
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-08;
        relTol          0.05;
    }}
    U
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-09;
        relTol          0.1;
    }}
}}

SIMPLE
{{
    nNonOrthogonalCorrectors {n_orth};
    consistent      yes;
    pRefCell        0;
    pRefValue       0;
    residualControl {{ p {spec.tol_p:g}; U {spec.tol_U:g}; }}
}}

PIMPLE
{{
    nNonOrthogonalCorrectors {n_orth};
    consistent      yes;
    pRefCell        0;
    pRefValue       0;
    residualControl {{ p {spec.tol_p:g}; U {spec.tol_U:g}; }}
}}

relaxationFactors
{{
    fields    {{ p {spec.relax_p:g}; }}
    equations {{ U {spec.relax_U:g}; ".*" {spec.relax_U:g}; }}
}}
"""),
        # OpenFOAM.com / Foundation <= 9 read these two ...
        "constant/transportProperties": foam_file("dictionary", "transportProperties",
                                                  f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu};"),
        "constant/turbulenceProperties": foam_file("dictionary", "turbulenceProperties",
                                                   "simulationType laminar;"),
        # ... Foundation >= 10 reads these two.
        "constant/physicalProperties": foam_file("dictionary", "physicalProperties",
                                                 f"viscosityModel constant;\nnu [0 2 -1 0 0 0 0] {nu};"),
        "constant/momentumTransport": foam_file("dictionary", "momentumTransport",
                                                "simulationType laminar;"),
        "0/U": _u_file(spec, patches),
        "0/p": _p_file(patches),
    }
    if geo.bodies:
        (case_dir / "constant" / "triSurface").mkdir(exist_ok=True)
        files["constant/triSurface/obstacle.stl"] = bodies_stl(geo.bodies)
        files["system/snappyHexMeshDict"] = snappy_dict(geo)
    for rel, text in files.items():
        (case_dir / rel).write_text(text)
    (case_dir / "case_spec.json").write_text(json.dumps(_spec_dict(spec), indent=2))
    return patches, n_cells


def _spec_dict(spec: CaseSpec):
    d = asdict(spec)
    d["nu"] = spec.nu
    return d


# ======================================================================================
# Running OpenFOAM
# ======================================================================================


class Foam:
    """Finds the right OpenFOAM executables (through an optional command prefix)."""

    def __init__(self, prefix: str = ""):
        self.prefix = shlex.split(prefix)
        if self._has("foamRun"):
            self.solver = ["foamRun", "-solver", "incompressibleFluid"]
        elif self._has("simpleFoam"):
            self.solver = ["simpleFoam"]
        else:
            raise SystemExit("OpenFOAM not found: source its etc/bashrc (or `module load openfoam`), "
                             "or pass --foam-prefix, e.g. --foam-prefix 'apptainer exec openfoam.sif'")
        out = subprocess.run(self.prefix + ["sh", "-c", 'echo "$WM_PROJECT $WM_PROJECT_VERSION"'],
                             capture_output=True, text=True)
        self.version = out.stdout.strip() or "unknown"

    def _has(self, exe):
        return subprocess.run(self.prefix + ["sh", "-c", f"command -v {exe}"],
                              capture_output=True).returncode == 0

    def run(self, cmd, cwd, tag, check=True):
        log = Path(cwd) / f"log.{tag}"
        with open(log, "w") as fh:
            r = subprocess.run(self.prefix + cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
        text = log.read_text(errors="replace")
        if check and (r.returncode != 0 or "FOAM FATAL" in text):
            raise RuntimeError(f"`{' '.join(cmd)}` failed (see {log})")
        return text

    def run_limited(self, cmd, cwd, tag, limit_s):
        """Run the solver for at most limit_s seconds. At the limit, controlDict is switched to
        'stopAt writeNow' (the solver reads it every iteration: runTimeModifiable true), so the solver
        writes its current fields and stops cleanly; if it has not stopped 5 minutes later it is killed.
        Returns (log text, True if the time limit was hit)."""
        log = Path(cwd) / f"log.{tag}"
        hit = False
        with open(log, "w") as fh:
            proc = subprocess.Popen(self.prefix + cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
            try:
                proc.wait(timeout=limit_s)
            except subprocess.TimeoutExpired:
                hit = True
                cd = Path(cwd) / "system" / "controlDict"
                cd.write_text(re.sub(r"stopAt\s+\w+;", "stopAt          writeNow;", cd.read_text()))
                try:
                    proc.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        text = log.read_text(errors="replace")
        if not hit and (proc.returncode != 0 or "FOAM FATAL" in text):
            raise RuntimeError(f"`{' '.join(cmd)}` failed (see {log})")
        return text, hit


def parse_check_mesh(text):
    ok = "Mesh OK" in text
    failed = re.search(r"Failed (\d+) mesh checks", text)
    nonorth = re.search(r"non-orthogonality Max:\s*([0-9.eE+-]+)", text)
    skew = re.search(r"Max skewness = ([0-9.eE+-]+)", text)
    return {"mesh_ok": ok, "failed_checks": int(failed.group(1)) if failed else 0,
            "max_non_orthogonality": float(nonorth.group(1)) if nonorth else None,
            "max_skewness": float(skew.group(1)) if skew else None}


# ======================================================================================
# Reading OpenFOAM ASCII fields and meshes
# ======================================================================================

_ENTRY_RE = r"{key}\s+(?:(uniform)\s+([^;]+);|nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\()"


def parse_entry(text, key="internalField"):
    """Return the value of `key` (internalField / value) as a float, 1D or (N, 3) array."""
    m = re.search(_ENTRY_RE.format(key=re.escape(key)), text)
    if not m:
        raise KeyError(f"{key} not found (is writeFormat ascii?)")
    if m.group(1):
        val = m.group(2).strip()
        return np.array(val.strip("()").split(), float) if val.startswith("(") else float(val)
    kind, n, pos = m.group(3), int(m.group(4)), m.end()
    if kind == "scalar":
        arr = np.array(text[pos:text.index(")", pos)].split(), float)
    else:
        vecs = [v.group(1) for v in islice(re.finditer(r"\(([^()]*)\)", text[pos:]), n)]
        arr = np.array(" ".join(vecs).split(), float).reshape(-1, 3)
    if len(arr) != n:
        raise ValueError(f"expected {n} entries for {key}, parsed {len(arr)}")
    return arr


def parse_boundary_values(text):
    """{patch: value array} for every boundary patch that stores a nonuniform value list."""
    body = text[text.index("boundaryField"):]
    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", body):
        name, inner = m.groups()
        if re.search(r"\bvalue\s+nonuniform", inner):
            out[name] = parse_entry(inner, "value")
    return out


def _foam_body(text):
    """Text after the FoamFile header, plus the header's class name."""
    cls = re.search(r"class\s+(\w+);", text)
    return text[text.index("}") + 1:], (cls.group(1) if cls else "")


def _label_list(body, start=0):
    m = re.compile(r"(\d+)\s*\(").search(body, start)
    n, pos = int(m.group(1)), m.end()
    end = body.index(")", pos)
    arr = np.array(body[pos:end].split(), dtype=np.int64)
    assert len(arr) == n, "label list length mismatch"
    return arr, end + 1


def read_poly_mesh(case_dir: Path):
    """Read constant/polyMesh of a one-cell-thick 2D mesh.

    Returns (centres (nCells, 2), patches {name: {"type", "nFaces", "centres" (nFaces, 2) or None}}).
    Cell centres are the area centroids of each cell's front (z = 0) face, which is exact for
    the prismatic cells of a 2D mesh (rectangles from blockMesh, polygons after snapping).
    Boundary face centres are midpoints of the face's edge in the xy-plane.
    """
    pm = Path(case_dir) / "constant" / "polyMesh"
    body, _ = _foam_body((pm / "points").read_text())
    m = re.search(r"(\d+)\s*\(", body)
    npts = int(m.group(1))
    vecs = [v.group(1) for v in islice(re.finditer(r"\(([^()]*)\)", body[m.end():]), npts)]
    points = np.array(" ".join(vecs).split(), float).reshape(npts, 3)

    body, cls = _foam_body((pm / "faces").read_text())
    if cls == "faceCompactList":          # newer OpenFOAM.com ascii format: offsets + flat indices
        offsets, nxt = _label_list(body)
        flat, _ = _label_list(body, nxt)
        faces = [flat[offsets[k]:offsets[k + 1]] for k in range(len(offsets) - 1)]
    else:                                 # classic faceList: 4(a b c d)
        m = re.search(r"(\d+)\s*\(", body)
        nf = int(m.group(1))
        faces = [np.array(f.group(1).split(), dtype=np.int64)
                 for f in islice(re.finditer(r"\d+\s*\(([^()]*)\)", body[m.end():]), nf)]
    owner, _ = _label_list(_foam_body((pm / "owner").read_text())[0])
    neigh, _ = _label_list(_foam_body((pm / "neighbour").read_text())[0])
    n_cells = int(max(owner.max(), neigh.max() if len(neigh) else 0)) + 1

    z = points[:, 2]
    zlo, zhi = z.min(), z.max()
    tol = 1e-6 * max(1.0, zhi - zlo)
    if not np.all((np.abs(z - zlo) < tol) | (np.abs(z - zhi) < tol)):
        raise RuntimeError("mesh is not one cell thick (points off the two z-planes)")
    front = np.abs(z - zlo) < tol

    body, _ = _foam_body((pm / "boundary").read_text())
    patches = {}
    centres = np.full((n_cells, 2), np.nan)
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", body):
        name, inner = m.groups()
        ptype = re.search(r"\btype\s+(\w+);", inner).group(1)
        nfa = int(re.search(r"nFaces\s+(\d+);", inner).group(1))
        start = int(re.search(r"startFace\s+(\d+);", inner).group(1))
        info = {"type": ptype, "nFaces": nfa, "centres": None}
        if ptype == "empty":
            for f in range(start, start + nfa):
                v = faces[f]
                if not front[v].all():
                    continue
                x, y = points[v, 0], points[v, 1]
                xn, yn = np.roll(x, -1), np.roll(y, -1)
                cr = x * yn - xn * y
                a = cr.sum() / 2
                centres[owner[f]] = ((x + xn) * cr).sum() / (6 * a), ((y + yn) * cr).sum() / (6 * a)
        else:
            fc = np.empty((nfa, 2))
            for k, f in enumerate(range(start, start + nfa)):
                p = points[faces[f]][front[faces[f]], :2]
                if len(p) > 2:  # pick the two end points of the (straight) edge
                    d = ((p[:, None] - p[None]) ** 2).sum(-1)
                    a, b = np.unravel_index(d.argmax(), d.shape)
                    p = p[[a, b]]
                fc[k] = p.mean(0)
            info["centres"] = fc
        patches[name] = info
    if np.isnan(centres).any():
        raise RuntimeError("could not find a front face for every cell")
    return centres, patches


def latest_time(case_dir: Path):
    times = []
    for d in Path(case_dir).iterdir():
        if d.is_dir():
            try:
                times.append((float(d.name), d.name))
            except ValueError:
                pass
    return max(times)[1]


def parse_solver_log(text):
    conv = re.search(r"converged in (\d+)", text)
    res = {}
    for f in ("Ux", "Uy", "p"):
        hits = re.findall(rf"Solving for {f}, Initial residual = ([0-9.eE+-]+)", text)
        if hits:
            res[f] = float(hits[-1])
    iters = len(re.findall(r"^Time = ", text, re.M))
    return {"converged": bool(conv), "iterations": int(conv.group(1)) if conv else iters,
            "final_initial_residuals": res}


def _parabolic(y, U_mean):
    """Poiseuille profile over the span of the inlet face centres (extended by half a cell)."""
    ys = np.sort(y)
    half = 0.5 * (np.diff(ys).mean() if len(ys) > 1 else 0.0)
    y0, y1 = ys[0] - half, ys[-1] + half
    s = (y - y0) / (y1 - y0)
    return 6.0 * U_mean * s * (1 - s)


# ======================================================================================
# One case end-to-end
# ======================================================================================


def simulate_case(spec: CaseSpec, track_dir: Path, foam: Foam, overwrite=False, clean=False, time_limit_min=0):
    case_dir = track_dir / "openfoam_cases" / spec.name
    npz_path = track_dir / "fields" / f"{spec.name}.npz"
    if npz_path.exists() and not overwrite:
        meta = json.loads(np.load(npz_path)["meta"].item())
        meta["status"] = "ok (cached)"
        return meta

    t0 = time.time()
    geo = spec.geometry
    if case_dir.exists():
        shutil.rmtree(case_dir)
    write_case(spec, case_dir)
    foam.run(["blockMesh"], case_dir, "blockMesh")
    if geo.bodies:
        foam.run(["snappyHexMesh", "-overwrite"], case_dir, "snappyHexMesh")
    quality = parse_check_mesh(foam.run(["checkMesh"], case_dir, "checkMesh", check=False))

    C, mesh_patches = read_poly_mesh(case_dir)
    names = list(mesh_patches)
    profiles = {}
    if "lid" in mesh_patches and spec.lid_profile == "regularized":
        # u = 16 s^2 (1-s)^2 along the lid (removes the corner singularity)
        x0, x1 = geo.xs[0], geo.xs[-1]
        s = (mesh_patches["lid"]["centres"][:, 0] - x0) / (x1 - x0)
        profiles["lid"] = spec.U_ref * 16 * s**2 * (1 - s) ** 2
    if "inlet" in mesh_patches and geo.inlet == "parabolic":
        profiles["inlet"] = _parabolic(mesh_patches["inlet"]["centres"][:, 1], spec.U_ref)
    (case_dir / "0" / "U").write_text(_u_file(spec, names, profiles))
    (case_dir / "0" / "p").write_text(_p_file(names))

    if time_limit_min and time_limit_min > 0:
        text, hit_limit = foam.run_limited(foam.solver, case_dir, "solver", time_limit_min * 60)
    else:
        text, hit_limit = foam.run(foam.solver, case_dir, "solver"), False
    log_meta = parse_solver_log(text)
    if hit_limit:                               # stopped at the time limit: kept, flagged for a later rerun
        log_meta["converged"] = False

    tname = latest_time(case_dir)
    if float(tname) == 0:
        raise RuntimeError("solver wrote no time directory")
    tdir = case_dir / tname
    U = parse_entry((tdir / "U").read_text())
    p = parse_entry((tdir / "p").read_text())
    if len(U) != len(C) or len(p) != len(C):
        raise RuntimeError(f"field size mismatch: {len(C)} cells, U {len(U)}, p {len(p)}")
    arrays = {"x": C[:, 0], "y": C[:, 1], "u": U[:, 0], "v": U[:, 1], "p": p}
    for name, info in mesh_patches.items():
        if info["centres"] is not None and info["nFaces"]:
            arrays[f"bnd_{name}_x"], arrays[f"bnd_{name}_y"] = info["centres"][:, 0], info["centres"][:, 1]
    for name, prof in profiles.items():
        arrays[f"bnd_{name}_u"] = prof

    meta = {
        "case": spec.name, "status": "ok", "tags": spec.tags, "Re": spec.Re, "nu": spec.nu,
        "U_ref": spec.U_ref, "L_ref": geo.L_ref, "lid_profile": spec.lid_profile,
        "inlet_profile": geo.inlet, "geometry": asdict(geo),
        "patches": {k: v["type"] for k, v in mesh_patches.items()}, "n_cells": int(len(C)),
        "mesh_quality": quality, "time_dir": tname, **log_meta,
        "openfoam": foam.version, "solver": " ".join(foam.solver),
        "wall_time_s": round(time.time() - t0, 1),
        "hit_time_limit": bool(hit_limit), "time_limit_min": time_limit_min or None,
        "fields_file": str(npz_path.relative_to(track_dir)),
        "notes": "steady, laminar, incompressible, kinematic p (p/rho); cavity p is referenced to cell 0",
    }
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays, meta=json.dumps(meta))
    if clean:
        shutil.rmtree(case_dir)
    return meta


def _worker(spec, track_dir, foam, overwrite, clean, time_limit_min=0):
    try:
        return simulate_case(spec, track_dir, foam, overwrite, clean, time_limit_min)
    except Exception as e:  # keep the sweep going; failures are recorded in the manifest
        return {"case": spec.name, "status": "failed", "error": str(e), "tags": spec.tags, "Re": spec.Re}


# ======================================================================================
# Sensor sets
# ======================================================================================

STRATEGY_ID = {"random": 0, "rakes": 1, "clustered": 2}


def _nearest(x, y, px, py, chunk=32):
    out = np.empty(len(px), dtype=np.int64)
    for s in range(0, len(px), chunk):
        d2 = (x[None, :] - px[s:s + chunk, None]) ** 2 + (y[None, :] - py[s:s + chunk, None]) ** 2
        out[s:s + chunk] = np.argmin(d2, axis=1)
    return out


def sample_indices(x, y, n, strategy, rng):
    """Indices of n cells. random: uniform; rakes: PIV-like vertical lines;
    clustered: confined to a random window covering 25% of the bounding box (limited access)."""
    N = len(x)
    n_req, n = n, min(n, N)
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    if strategy == "random":
        return rng.choice(N, n, replace=False)
    if strategy == "clustered":
        w, h = 0.5 * (xmax - xmin), 0.5 * (ymax - ymin)
        x0, y0 = rng.uniform(xmin, xmax - w), rng.uniform(ymin, ymax - h)
        pool = np.flatnonzero((x >= x0) & (x <= x0 + w) & (y >= y0) & (y <= y0 + h))
        return rng.choice(pool, min(n, len(pool)), replace=False)
    if strategy == "rakes":
        k = max(1, int(round(np.sqrt(n_req) / 2)))
        spacing = (xmax - xmin) / k
        xr = xmin + (np.arange(k) + 0.5) * spacing + rng.uniform(-0.25, 0.25) * spacing
        per = int(np.ceil(n_req / k))
        yr = np.linspace(ymin, ymax, per + 2)[1:-1]
        px, py = np.repeat(xr, per), np.tile(yr, k)
        idx = list(dict.fromkeys(_nearest(x, y, px, py).tolist()))  # unique, order kept
        return np.array(idx[:n])
    raise ValueError(f"unknown strategy {strategy}")


def write_sparse_sets(track_dir: Path, metas, n_list, noise_list, strategies, seeds):
    """Independent sets: sparse/<case>/<strategy>_nXXXX_noiseY_seedZ.npz (Track A).
    Sensor locations depend on (strategy, n, seed) only, so noise levels are a clean ablation.
    Noise is Gaussian with sigma = level * std(field over the whole domain), per variable."""
    track_dir = Path(track_dir)
    total = 0
    for meta in metas:
        d = np.load(track_dir / meta["fields_file"])
        x, y = d["x"], d["y"]
        clean = {k: d[k] for k in ("u", "v", "p")}
        std = {k: float(v.std()) for k, v in clean.items()}
        out = track_dir / "sparse" / meta["case"]
        out.mkdir(parents=True, exist_ok=True)
        for strategy in strategies:
            for n in n_list:
                for seed in seeds:
                    idx = sample_indices(x, y, n, strategy, np.random.default_rng([seed, n, STRATEGY_ID[strategy]]))
                    for noise in noise_list:
                        rng = np.random.default_rng([seed, n, STRATEGY_ID[strategy], int(round(noise * 1e4)), 7])
                        noisy = {k: clean[k][idx] + rng.normal(0, noise * std[k], len(idx)) for k in clean}
                        info = {"case": meta["case"], "strategy": strategy, "n_requested": n,
                                "n_actual": int(len(idx)), "noise_level": noise,
                                "noise_sigma": {k: noise * s for k, s in std.items()},
                                "seed": seed, "fields_file": meta["fields_file"]}
                        np.savez_compressed(
                            out / f"{strategy}_n{n:04d}_noise{noise:.2f}_seed{seed}.npz",
                            idx=idx, x=x[idx], y=y[idx],
                            u=noisy["u"], v=noisy["v"], p=noisy["p"],
                            u_clean=clean["u"][idx], v_clean=clean["v"][idx], p_clean=clean["p"][idx],
                            meta=json.dumps(info))
                        total += 1
    print(f"wrote {total} sparse sets under {track_dir / 'sparse'}")


# ---- nested sets ---------------------------------------------------------------------

NESTED_N = (25, 50, 100, 200, 400, 800)
NESTED_NOISE = (0.0, 0.01, 0.05, 0.10)
NESTED_STRATEGIES = ("random", "rakes", "clustered")
NESTED_SEEDS = (0, 1, 2)


def _case_seed(name):
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)


def sensor_order(x, y, n_max, strategy, rng):
    """An ordering of up to n_max cell indices; the first n entries form the n-sensor set, so
    every smaller set is contained in every larger one."""
    N = len(x)
    n_max = min(n_max, N)
    if strategy == "random":
        return rng.permutation(N)[:n_max]
    if strategy == "clustered":  # window of 50% x 50% of the bounding box, holding >= n_max cells
        xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
        w, h = 0.5 * (xmax - xmin), 0.5 * (ymax - ymin)
        best = np.array([], dtype=np.int64)
        for _ in range(50):
            x0, y0 = rng.uniform(xmin, xmax - w), rng.uniform(ymin, ymax - h)
            pool = np.flatnonzero((x >= x0) & (x <= x0 + w) & (y >= y0) & (y <= y0 + h))
            if len(pool) > len(best):
                best = pool
            if len(best) >= n_max:
                break
        return rng.permutation(best)[:n_max]
    if strategy == "rakes":  # rake points for the largest set, revealed in random order
        m = 2 * n_max   # add rakes until enough distinct cells (each rake crosses ~ny cells)
        idx = sample_indices(x, y, m, "rakes", rng)
        while len(idx) < n_max and m < 64 * n_max:
            m *= 2
            idx = sample_indices(x, y, m, "rakes", rng)
        return rng.permutation(idx)[:n_max]
    raise ValueError(f"unknown strategy {strategy}")


def write_nested_sensors(track_dir: Path, metas, n_levels=NESTED_N, noise_levels=NESTED_NOISE,
                         strategies=NESTED_STRATEGIES, seeds=NESTED_SEEDS):
    """One file per case: sensors/<case>.npz, read with load_sensor_set().

    Nesting:  for each (strategy, seed) a single ordering of n_max = max(n_levels) cells is stored;
              the n-sensor set is its first n entries, so 25 is inside 50 is inside 100 ...
    Noise:    for each noise level ONE Gaussian draw over the whole field is made per case
              (sigma = level * std of that variable over the domain). A cell therefore carries
              the same noisy value in every set, strategy and seed at that level - only the
              noise level changes the perturbation, never the set size.
    """
    track_dir = Path(track_dir)
    n_max = max(n_levels)
    out = track_dir / "sensors"
    out.mkdir(parents=True, exist_ok=True)
    for meta in metas:
        d = np.load(track_dir / meta["fields_file"])
        x, y = d["x"], d["y"]
        clean = {k: d[k] for k in ("u", "v", "p")}
        std = {k: float(v.std()) for k, v in clean.items()}
        base = _case_seed(meta["case"])
        orders = {f"{s}_s{seed}": sensor_order(x, y, n_max, s, np.random.default_rng([base, STRATEGY_ID[s], seed]))
                  for s in strategies for seed in seeds}
        union = np.unique(np.concatenate(list(orders.values())))
        arrays = {"union_idx": union, "x": x[union], "y": y[union],
                  "n_levels": np.array(n_levels), "noise_levels": np.array(noise_levels)}
        for key, o in orders.items():
            arrays[f"order_{key}"] = np.searchsorted(union, o)  # positions inside union arrays
        for k in clean:
            arrays[f"{k}_clean"] = clean[k][union]
        for lvl_i, lvl in enumerate(noise_levels):
            rng = np.random.default_rng([base, 1000 + lvl_i])
            for k in ("u", "v", "p"):
                eps = rng.standard_normal(len(x))  # one draw over the whole field
                arrays[f"{k}_noise{lvl:.2f}"] = clean[k][union] + lvl * std[k] * eps[union]
        info = {"case": meta["case"], "fields_file": meta["fields_file"], "n_levels": list(n_levels),
                "noise_levels": list(noise_levels), "strategies": list(strategies), "seeds": list(seeds),
                "n_available": {key: int(len(o)) for key, o in orders.items()},
                "noise_sigma": {f"{lvl:.2f}": {k: lvl * s for k, s in std.items()} for lvl in noise_levels}}
        np.savez_compressed(out / f"{meta['case']}.npz", **arrays, meta=json.dumps(info))
    print(f"wrote nested sensor files for {len(metas)} cases under {out}")


def load_sensor_set(path, n, strategy="random", seed=0, noise=0.0):
    """The n-sensor set (any n up to the stored maximum) from a write_nested_sensors() file.
    Returns dict with idx (into the dense field), x, y, noisy u/v/p and clean u_clean/v_clean/p_clean."""
    d = np.load(path)
    order = d[f"order_{strategy}_s{seed}"]
    if n > len(order):
        raise ValueError(f"only {len(order)} sensors stored for {strategy}/seed {seed}")
    pos = order[:n]
    key = f"_noise{noise:.2f}"
    if f"u{key}" not in d.files:
        raise KeyError(f"noise level {noise} not stored; available: {d['noise_levels'].tolist()}")
    out = {"idx": d["union_idx"][pos], "x": d["x"][pos], "y": d["y"][pos]}
    for k in ("u", "v", "p"):
        out[k] = d[f"{k}{key}"][pos]
        out[f"{k}_clean"] = d[f"{k}_clean"][pos]
    return out


# ======================================================================================
# CLI + track driver
# ======================================================================================


def common_parser(description):
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-dir", default="data", help="root output folder")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="cases run in parallel (each case is serial)")
    p.add_argument("--density-scale", type=float, default=1.0,
                   help="multiply mesh resolution, e.g. 0.5 for a quick smoke test")
    p.add_argument("--iter-scale", type=float, default=1.0, help="multiply max SIMPLE iterations")
    p.add_argument("--case-time-limit", type=float, default=0, metavar="MIN",
                   help="stop a case's solver after this many minutes (fields kept, flagged hit_time_limit; "
                        "0 = no limit)")
    p.add_argument("--lid", choices=["uniform", "regularized"], default="uniform",
                   help="lid velocity for cavity cases (regularized = 16x^2(1-x)^2)")
    p.add_argument("--foam-prefix", default="",
                   help='prefix for OpenFOAM commands, e.g. "apptainer exec openfoam.sif"')
    p.add_argument("--only", nargs="*", help="run only cases whose name contains any of these")
    p.add_argument("--list", action="store_true", help="list the cases and exit")
    p.add_argument("--dry-run", action="store_true", help="write case folders but do not run OpenFOAM")
    p.add_argument("--overwrite", action="store_true", help="re-run cases that already have a fields file")
    p.add_argument("--clean-cases", action="store_true", help="delete OpenFOAM case folders after export")
    return p


def rescale_geometry(geo: Geometry, s: float):
    """Scale mesh density; keep the snappy inside point on a background cell centre."""
    g = replace(geo, density=geo.density * s)
    if g.inside_point is not None:
        ncx, ncy = background_cells(g)
        dx = (g.xs[-1] - g.xs[0]) / sum(ncx)
        dy = (g.ys[-1] - g.ys[0]) / sum(ncy)
        x, y = g.inside_point
        g.inside_point = [g.xs[0] + (np.floor((x - g.xs[0]) / dx) + 0.5) * dx,
                          g.ys[0] + (np.floor((y - g.ys[0]) / dy) + 0.5) * dy]
    return g


def _prepare(specs, args):
    out = []
    for s in specs:
        if args.lid == "regularized" and s.geometry.kind == "cavity":
            s = replace(s, name=s.name + "_reglid", lid_profile="regularized")
        geo = s.geometry if args.density_scale == 1.0 else rescale_geometry(s.geometry, args.density_scale)
        s = replace(s, geometry=geo, max_iter=max(50, int(s.max_iter * args.iter_scale)))
        if not args.only or any(o in s.name for o in args.only):
            out.append(s)
    return out


def run_track(track_name, specs, args):
    """Run every case of a track. Returns the metas of successful cases."""
    track_dir = Path(args.data_dir).resolve() / track_name
    specs = _prepare(specs, args)
    if args.list:
        for s in specs:
            print(f"{s.name:28s} Re={s.Re:<7g} cells~{block_mesh_dict(s.geometry)[2]:<7d} {s.tags}")
        print(f"{len(specs)} cases")
        return []
    (track_dir / "fields").mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for s in specs:
            write_case(s, track_dir / "openfoam_cases" / s.name)
        print(f"[dry-run] wrote {len(specs)} cases to {track_dir / 'openfoam_cases'}")
        return []

    foam = Foam(args.foam_prefix)
    print(f"{track_name}: {len(specs)} cases | {foam.version} | solver: {' '.join(foam.solver)} | "
          f"{args.jobs} in parallel")
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(_worker, s, track_dir, foam, args.overwrite, args.clean_cases,
                           getattr(args, "case_time_limit", 0)) for s in specs]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            if r["status"] == "failed":
                info = r["error"]
            else:
                info = (f"{'converged' if r['converged'] else 'NOT converged'} after {r['iterations']} it, "
                        f"{r['n_cells']} cells, {r['wall_time_s']} s"
                        + (" - STOPPED AT TIME LIMIT (rerun later)" if r.get("hit_time_limit") else ""))
            print(f"[{k}/{len(specs)}] {r['case']}: {r['status']} - {info}", flush=True)

    manifest_path = track_dir / "manifest.json"
    old = json.loads(manifest_path.read_text())["cases"] if manifest_path.exists() else []
    merged = {c["case"]: c for c in old}
    merged.update({r["case"]: r for r in results})
    manifest_path.write_text(json.dumps(
        {"track": track_name, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "openfoam": foam.version,
         "cases": sorted(merged.values(), key=lambda c: c["case"])}, indent=2))

    bad = [r for r in results if r["status"] == "failed"]
    unconv = [r["case"] for r in results if r["status"] != "failed" and not r["converged"]]
    print(f"done: {len(results) - len(bad)} ok, {len(bad)} failed -> {track_dir}")
    if unconv:
        print(f"warning: hit max_iter without meeting residual targets: {', '.join(unconv)}")
    return [r for r in results if r["status"] != "failed"]