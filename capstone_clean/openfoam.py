"""
openfoam.py - the 2D OpenFOAM case around one airfoil: write, mesh, run, read.

Mesh   blockMesh rectangle DOMAIN, graded from MESH_FINE cells per chord around the airfoil and near wake
       to MESH_FAR at the outer boundary, one cell (DZ) thick; snappyHexMesh at refinement level 0 cuts
       the airfoil out (an STL prism through the slab), so the mesh stays exactly one cell thick.
Patches inlet (x = x0): U = (1, 0)       outlet (x = x1): p = 0, inletOutlet U
        sides (y = y0, y1): slip           obstacle: no-slip              frontAndBack: empty
Solver pimpleFoam (or foamRun -solver incompressibleFluid on newer Foundation builds), laminar,
       backward Euler in time, linearUpwind convection, adjustable time step (Courant <= MAX_CO).

Recording: every solver time step is written and consumed while the solver runs (run_streaming): a
callback receives (t, U, p) of each step and the time folder is deleted straight away, so a run never
holds more than a few time folders on disk. (No function objects are used: the 'probes' function object
fails on the TIGRIS and v1912 builds with a "sha1" stream error, so sensors are sampled from the cells.)
"""
from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import time
from itertools import islice
from pathlib import Path

import numpy as np

import config as C


def foam_file(cls, obj, body):
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {cls};\n    object      {obj};\n}}\n\n{body.strip()}\n")


# ======================================================================================
# Running OpenFOAM
# ======================================================================================


class Foam:
    """Finds the OpenFOAM executables, optionally through a command prefix (e.g. a container:
    'apptainer exec openfoam.sif', or a wrapper script that sources OpenFOAM's etc/bashrc)."""

    def __init__(self, prefix=""):
        self.prefix = shlex.split(prefix or "")
        if self.has("pimpleFoam"):
            self.solver = ["pimpleFoam"]
        elif self.has("foamRun"):
            self.solver = ["foamRun", "-solver", "incompressibleFluid"]
        else:
            raise SystemExit("OpenFOAM not found: source its etc/bashrc (or `module load openfoam`), or pass "
                             "--foam-prefix, e.g. --foam-prefix 'apptainer exec openfoam.sif'")
        out = subprocess.run(self.prefix + ["sh", "-c", 'echo "$WM_PROJECT $WM_PROJECT_VERSION"'],
                             capture_output=True, text=True)
        self.version = out.stdout.strip() or "unknown"

    def has(self, exe):
        return subprocess.run(self.prefix + ["sh", "-c", f"command -v {exe}"], capture_output=True).returncode == 0

    def run(self, cmd, cwd, tag):
        log = Path(cwd) / f"log.{tag}"
        with open(log, "w") as fh:
            r = subprocess.run(self.prefix + cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode != 0 or "FOAM FATAL" in log.read_text(errors="replace"):
            raise RuntimeError(f"`{' '.join(cmd)}` failed (see {log})")

    def popen(self, cmd, cwd, tag):
        fh = open(Path(cwd) / f"log.{tag}", "w")
        return subprocess.Popen(self.prefix + cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT), fh


# ======================================================================================
# Case files
# ======================================================================================


def graded_axis(a0, a1, c0, c1, fine, coarse):
    """Cells and blockMesh multi-grading for one axis: spacing 1/fine inside the core [c0, c1], growing
    geometrically to 1/coarse at both domain ends. Returns (n_cells, grading string)."""
    hf, hc = 1.0 / fine, 1.0 / coarse
    secs = []
    for L, side in ((c0 - a0, "in"), (c1 - c0, "core"), (a1 - c1, "out")):
        if L <= 1e-9:
            continue
        if side == "core":
            secs.append((L, max(1, round(L / hf)), 1.0))
        else:
            n = max(1, round(L / (0.5 * (hf + hc))))
            secs.append((L, n, hf / hc if side == "in" else hc / hf))
    n = sum(s[1] for s in secs)
    return n, "(" + " ".join(f"({L / (a1 - a0):.6g} {k / n:.6g} {r:.6g})" for L, k, r in secs) + ")"


def block_mesh_dict(P, fine, far):
    """Background rectangle: fine around the airfoil (0.5 chord ahead, 0.6 above/below) and 2.5 chords of
    wake, graded to `far` at the outer boundary."""
    (x0, x1), (y0, y1) = C.DOMAIN
    nx, gx = graded_axis(x0, x1, P[:, 0].min() - 0.5, min(x1 - 0.5, P[:, 0].max() + 2.5), fine, far)
    ny, gy = graded_axis(y0, y1, P[:, 1].min() - 0.6, P[:, 1].max() + 0.6, fine, far)
    dz = C.DZ
    v = [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0), (x0, y0, dz), (x1, y0, dz), (x1, y1, dz), (x0, y1, dz)]

    def patch(name, typ, faces):
        return f"    {name} {{ type {typ}; faces (" + " ".join("(" + " ".join(map(str, f)) + ")" for f in faces) + "); }"
    return foam_file("dictionary", "blockMeshDict",
                     "convertToMeters 1;\nvertices\n(\n" + "\n".join(f"    ({a:.10g} {b:.10g} {c:.10g})" for a, b, c in v)
                     + f"\n);\nblocks\n(\n    hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading ({gx} {gy} 1)\n);\n"
                     "edges ();\nboundary\n(\n"
                     + "\n".join([patch("inlet", "patch", [(0, 4, 7, 3)]), patch("outlet", "patch", [(1, 2, 6, 5)]),
                                  patch("sides", "patch", [(0, 1, 5, 4), (3, 7, 6, 2)]),
                                  patch("frontAndBack", "empty", [(0, 3, 2, 1), (4, 5, 6, 7)])])
                     + "\n);\nmergePatchPairs ();\n")


def airfoil_stl(P, z0=-0.5, z1=0.55):
    """ASCII STL of the outline extruded through the slab (an open prism; snappy needs no caps)."""
    out = ["solid obstacle"]
    for k in range(len(P)):
        (ax, ay), (bx, by) = P[k], P[(k + 1) % len(P)]
        q = [(ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)]
        for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            out.append("  facet normal 0 0 0\n    outer loop")
            out += [f"      vertex {x:.10g} {y:.10g} {z:.10g}" for x, y, z in tri]
            out.append("    endloop\n  endfacet")
    out.append("endsolid obstacle")
    return "\n".join(out) + "\n"


def snappy_dict():
    """snappyHexMesh with no refinement (level 0), so the mesh stays one cell thick."""
    (x0, _), (y0, _) = C.DOMAIN
    x, y, z = x0 + 0.3137, y0 + 0.2913, C.DZ / 2          # a point in the fluid, off any cell face
    return foam_file("dictionary", "snappyHexMeshDict", f"""
castellatedMesh true;
snap            true;
addLayers       false;
geometry {{ obstacle {{ type triSurfaceMesh; file "obstacle.stl"; }} }}
castellatedMeshControls
{{
    maxLocalCells 20000000; maxGlobalCells 40000000; minRefinementCells 0; maxLoadUnbalance 0.1;
    nCellsBetweenLevels 1; features ();
    refinementSurfaces {{ obstacle {{ level (0 0); patchInfo {{ type wall; }} }} }}
    resolveFeatureAngle 30; refinementRegions {{}}
    locationInMesh ({x:.10g} {y:.10g} {z:.10g});
    insidePoint    ({x:.10g} {y:.10g} {z:.10g});
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3; tolerance 2.0; nSolveIter 30; nRelaxIter 5; nFeatureSnapIter 5;
    implicitFeatureSnap true; explicitFeatureSnap false; multiRegionFeatureSnap false;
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


def control_dict(t_end, max_dt, max_co=C.MAX_CO):
    """Write every time step (consumed by run_streaming), ascii, no function objects."""
    return foam_file("dictionary", "controlDict", f"""
application     pimpleFoam;
solver          incompressibleFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {t_end:g};
deltaT          0.001;
adjustTimeStep  yes;
maxCo           {max_co:g};
maxDeltaT       {max_dt:g};
writeControl    timeStep;
writeInterval   1;
purgeWrite      0;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;
""")


BC_U = {"inlet": "type fixedValue; value uniform (1 0 0);",
        "outlet": "type inletOutlet; inletValue uniform (0 0 0); value uniform (1 0 0);",
        "sides": "type slip;", "frontAndBack": "type empty;", "obstacle": "type noSlip;"}
BC_P = {"outlet": "type fixedValue; value uniform 0;", "frontAndBack": "type empty;"}


def case_files(P, nu, t_end, max_dt, fine, far):
    u = "\n".join(f"    {n} {{ {v} }}" for n, v in BC_U.items())
    p = "\n".join(f"    {n} {{ {BC_P.get(n, 'type zeroGradient;')} }}" for n in BC_U)
    nu_txt = f"nu [0 2 -1 0 0 0 0] {nu:.10g};"
    return {
        "system/blockMeshDict": block_mesh_dict(P, fine, far),
        "system/snappyHexMeshDict": snappy_dict(),
        "system/controlDict": control_dict(t_end, max_dt),
        "system/fvSchemes": foam_file("dictionary", "fvSchemes", """
ddtSchemes      { default backward; }
gradSchemes     { default Gauss linear; }
divSchemes      { default none; div(phi,U) Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
"""),
        "system/fvSolution": foam_file("dictionary", "fvSolution", """
solvers
{
    p      { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.01; }
    pFinal { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }
"""),
        # both naming conventions, so any OpenFOAM line reads its own (ESI / older Foundation | Foundation 10+)
        "constant/transportProperties": foam_file("dictionary", "transportProperties", f"transportModel Newtonian;\n{nu_txt}"),
        "constant/physicalProperties": foam_file("dictionary", "physicalProperties", f"viscosityModel constant;\n{nu_txt}"),
        "constant/turbulenceProperties": foam_file("dictionary", "turbulenceProperties", "simulationType laminar;"),
        "constant/momentumTransport": foam_file("dictionary", "momentumTransport", "simulationType laminar;"),
        "constant/triSurface/obstacle.stl": airfoil_stl(P),
        "0/U": foam_file("volVectorField", "U", "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (1 0 0);\n"
                                                f"boundaryField\n{{\n{u}\n}}"),
        "0/p": foam_file("volScalarField", "p", "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\n"
                                                f"boundaryField\n{{\n{p}\n}}"),
    }


def set_viscosity(d, nu):
    """Change the viscosity of an existing case (the mesh does not depend on Re, so one mesh serves
    every run of the threshold search)."""
    nu_txt = f"nu [0 2 -1 0 0 0 0] {nu:.10g};"
    (Path(d) / "constant/transportProperties").write_text(
        foam_file("dictionary", "transportProperties", f"transportModel Newtonian;\n{nu_txt}"))
    (Path(d) / "constant/physicalProperties").write_text(
        foam_file("dictionary", "physicalProperties", f"viscosityModel constant;\n{nu_txt}"))


def build_case(d, P, nu, t_end, max_dt, fine, far, foam):
    """Write and mesh the case around outline P in folder d (replaced if it exists).
    Returns (cell centres (N, 2), patches {name: {"type", "nFaces", "centres"}})."""
    d = Path(d)
    if d.exists():
        shutil.rmtree(d)
    for rel, txt in case_files(P, nu, t_end, max_dt, fine, far).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(txt)
    foam.run(["blockMesh"], d, "blockMesh")
    foam.run(["snappyHexMesh", "-overwrite"], d, "snappyHexMesh")
    cc, patches = read_mesh(d)
    if not patches.get("obstacle", {}).get("nFaces"):
        raise RuntimeError("snappyHexMesh did not cut the airfoil out of the mesh")
    return cc, patches


# ======================================================================================
# Running with streamed output
# ======================================================================================


def time_dirs(d):
    out = []
    for p in Path(d).iterdir():
        if p.is_dir() and re.fullmatch(r"[0-9.eE+-]+", p.name):
            out.append((float(p.name), p))
    return sorted(out)


def run_streaming(foam, d, n_cells, on_step, poll=0.5):
    """Run the solver in case folder d. Each written time step t > 0 is read as (U (N, 2), p (N,)),
    passed to on_step(t, U, p) and deleted. Returns the number of steps."""
    proc, fh = foam.popen(foam.solver, d, "solver")
    n = 0

    def consume(final):
        nonlocal n
        steps = [(t, p) for t, p in time_dirs(d) if t > 0]
        if not final:
            steps = steps[:-1]                 # the newest folder may still be being written
        for t, p in steps:
            U = np.broadcast_to(read_vector(p / "U")[:, :2], (n_cells, 2))
            on_step(t, U, np.broadcast_to(read_scalar(p / "p"), (n_cells,)))
            shutil.rmtree(p)
            n += 1
    try:
        while proc.poll() is None:
            consume(False)
            time.sleep(poll)
    finally:
        if proc.poll() is None:
            proc.kill()
        fh.close()
    log = (Path(d) / "log.solver").read_text(errors="replace")
    if proc.returncode != 0 or "FOAM FATAL" in log:
        raise RuntimeError(f"solver failed (see {Path(d) / 'log.solver'})")
    consume(True)
    return n


# ======================================================================================
# Reading ASCII fields and the mesh
# ======================================================================================


def _internal(text, ncomp):
    m = re.search(r"internalField\s+(uniform\s+([^;]+);|nonuniform\s+List<\w+>\s*(\d+)\s*\()", text)
    if not m:
        raise ValueError("internalField not found (writeFormat must be ascii)")
    if m.group(2) is not None:                       # uniform value
        return np.array(m.group(2).strip("() ").split(), float), True
    n, start = int(m.group(3)), m.end()
    end = text.index("\n)", start)
    block = text[start:end]
    if ncomp > 1:
        block = block.replace("(", " ").replace(")", " ")
    arr = np.array(block.split(), float)
    if len(arr) != n * ncomp:
        raise ValueError(f"expected {n} x {ncomp} values, read {len(arr)}")
    return arr.reshape(n, ncomp) if ncomp > 1 else arr, False


def read_vector(path):
    a, uni = _internal(Path(path).read_text(), 3)
    return a[None, :] if uni else a        # uniform: (1, 3), broadcasts over the cells


def read_scalar(path):
    a, uni = _internal(Path(path).read_text(), 1)
    return a[:1] if uni else a


def _foam_body(text):
    cls = re.search(r"class\s+(\w+);", text)
    return text[text.index("}") + 1:], (cls.group(1) if cls else "")


def _label_list(body, start=0):
    m = re.compile(r"(\d+)\s*\(").search(body, start)
    n, pos = int(m.group(1)), m.end()
    end = body.index(")", pos)
    arr = np.array(body[pos:end].split(), dtype=np.int64)
    assert len(arr) == n, "label list length mismatch"
    return arr, end + 1


def read_mesh(case_dir):
    """constant/polyMesh of a one-cell-thick mesh -> (cell centres (N, 2), patches).

    Cell centres are the area centroids of each cell's front face (exact for the prismatic cells of a 2D
    mesh); boundary face centres are the midpoints of each face's edge in the xy-plane."""
    pm = Path(case_dir) / "constant" / "polyMesh"
    body, _ = _foam_body((pm / "points").read_text())
    m = re.search(r"(\d+)\s*\(", body)
    npts = int(m.group(1))
    vecs = [v.group(1) for v in islice(re.finditer(r"\(([^()]*)\)", body[m.end():]), npts)]
    points = np.array(" ".join(vecs).split(), float).reshape(npts, 3)
    body, cls = _foam_body((pm / "faces").read_text())
    if cls == "faceCompactList":
        offsets, nxt = _label_list(body)
        flat, _ = _label_list(body, nxt)
        faces = [flat[offsets[k]:offsets[k + 1]] for k in range(len(offsets) - 1)]
    else:
        m = re.search(r"(\d+)\s*\(", body)
        faces = [np.array(f.group(1).split(), dtype=np.int64)
                 for f in islice(re.finditer(r"\d+\s*\(([^()]*)\)", body[m.end():]), int(m.group(1)))]
    owner, _ = _label_list(_foam_body((pm / "owner").read_text())[0])
    neigh, _ = _label_list(_foam_body((pm / "neighbour").read_text())[0])
    n_cells = int(max(owner.max(), neigh.max() if len(neigh) else 0)) + 1
    z = points[:, 2]
    tol = 1e-6 * max(1.0, z.max() - z.min())
    if not np.all((np.abs(z - z.min()) < tol) | (np.abs(z - z.max()) < tol)):
        raise RuntimeError("mesh is not one cell thick")
    front = np.abs(z - z.min()) < tol
    body, _ = _foam_body((pm / "boundary").read_text())
    patches, centres = {}, np.full((n_cells, 2), np.nan)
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
                if len(p) > 2:
                    dd = ((p[:, None] - p[None]) ** 2).sum(-1)
                    a, b = np.unravel_index(dd.argmax(), dd.shape)
                    p = p[[a, b]]
                fc[k] = p.mean(0)
            info["centres"] = fc
        patches[name] = info
    if np.isnan(centres).any():
        raise RuntimeError("could not find a front face for every cell")
    return centres, patches


def gzip_logs(d):
    import gzip
    for f in Path(d).glob("log.*"):
        if f.suffix != ".gz":
            with open(f, "rb") as src, gzip.open(f"{f}.gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
            f.unlink()
