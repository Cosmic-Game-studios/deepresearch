"""Measure five original door rigs through a real GLB round trip in Blender 4.3.2.

Run only as a fresh background process. Output is a new CSV. Temporary GLBs
live in a fresh directory unless --keep is specified after the CSV path.
"""
import csv
import math
from pathlib import Path
import sys
import tempfile
import bpy
from mathutils import Vector

ANGLES = (0, 30, 60, 90)
WIDTHS = (0.75, 0.90, 1.20)
FRAMES = [((0, 0, 0), 0), ((2.1, -0.8, 0.13), 37)]
RIGS = ("center", "fixed_45cm", "frozen", "edge_origin", "parent_pivot")
TOLERANCE_MM = 1.0


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.frame_start, s.frame_end = 0, len(ANGLES) - 1
    s.render.fps = 24


def empty(name, parent=None):
    item = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(item)
    item.parent = parent
    return item


def make_rig(rig, w, offset, yaw):
    root = empty("Frame")
    root.location = offset
    root.rotation_euler.z = math.radians(yaw)
    bpy.ops.mesh.primitive_cube_add(size=1)
    leaf = bpy.context.object
    leaf.name = "Leaf"
    leaf.parent = root
    # The leaf spans x=[0,w], y=[-0.02,0.02] and z=[0,2.1] at rest.
    shift = {"center": w / 2, "fixed_45cm": w / 2 - 0.45, "parent_pivot": w / 2}.get(rig, 0)
    for vertex in leaf.data.vertices:
        x, y, z = vertex.co
        vertex.co = ((x + 0.5) * w - shift, y * 0.04, (z + 0.5) * 2.1)
    leaf.location.x = shift
    pivot = leaf
    if rig == "parent_pivot":
        pivot = empty("Pivot", root)
        leaf.parent = pivot
    for frame, angle in enumerate(ANGLES):
        pivot.rotation_euler.z = math.radians(angle if rig != "frozen" else 0)
        pivot.keyframe_insert(data_path="rotation_euler", frame=frame)


def reference(w, offset, yaw, angle):
    # Independent analytic oracle. No access to the rig's hierarchy or pivot.
    radians = math.radians(yaw + angle)
    c, s = math.cos(radians), math.sin(radians)
    x0, y0, z0 = offset
    return [Vector((x0 + c*x - s*y, y0 + s*x + c*y, z0 + z))
            for x in (0, w) for y in (-0.02, 0.02) for z in (0, 2.1)]


def score(w, offset, yaw, frame, angle):
    bpy.context.scene.frame_set(frame)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if len(meshes) != 1:
        raise ValueError("This fixture expects one box mesh")
    mesh = meshes[0].evaluated_get(bpy.context.evaluated_depsgraph_get())
    pts = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    target = reference(w, offset, yaw, angle)
    # Symmetric point-set distance. Reordering or splitting vertices is fine.
    def directed(a, b):
        return max(min((u - v).length for v in b) for u in a)
    delta = 1000 * max(directed(pts, target), directed(target, pts))
    # Diagnostic only. Our five boxes preserve the local -X side in Blender.
    xmin = min(v.co.x for v in mesh.data.vertices)
    side = {tuple(mesh.matrix_world @ v.co) for v in mesh.data.vertices
            if abs(v.co.x - xmin) < 1e-5}
    midpoint = sum((Vector(v) for v in side), Vector((0, 0, 0))) / len(side)
    drift = 1000 * (midpoint - Vector(offset) - Vector((0, 0, 1.05))).length
    return delta, drift


def run(folder):
    rows = []
    for rig in RIGS:
        for w in WIDTHS:
            for offset, yaw in FRAMES:
                reset()
                make_rig(rig, w, offset, yaw)
                path = folder / f"{rig}_{round(100*w)}cm_{yaw}deg.glb"
                result = bpy.ops.export_scene.gltf(
                    filepath=str(path), export_format="GLB", export_animations=True,
                    export_frame_range=True, export_force_sampling=True)
                if result != {"FINISHED"}:
                    raise RuntimeError("Export failed")
                reset()
                if bpy.ops.import_scene.gltf(filepath=str(path)) != {"FINISHED"}:
                    raise RuntimeError("Import failed")
                for f, angle in enumerate(ANGLES):
                    err, drift = score(w, offset, yaw, f, angle)
                    if not (math.isfinite(err) and math.isfinite(drift)):
                        raise ValueError("Non-finite measurement")
                    rows.append((rig, round(w * 100), yaw, angle, f"{err:.5f}",
                                 f"{drift:.5f}", int(err <= TOLERANCE_MM)))
    return rows


if __name__ == "__main__":
    if not bpy.app.background or bpy.data.filepath or "--" not in sys.argv:
        raise SystemExit("Use a fresh Blender background process. See the lab README.")
    args = sys.argv[sys.argv.index("--") + 1:]
    out = Path(args[0]).resolve()
    if out.exists():
        raise FileExistsError(out)
    if args[1:] == ["--keep"]:
        dest = out.with_suffix(".assets")
        dest.mkdir()
        results = run(dest)
    elif len(args) == 1:
        with tempfile.TemporaryDirectory() as d:
            results = run(Path(d))
    else:
        raise ValueError("Expected output.csv [--keep]")
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["rig", "width_cm", "parent_deg", "angle_deg",
                         "corner_error_mm", "hinge_drift_mm", "pass"])
        writer.writerows(results)
    print(bpy.app.version_string, len(results), "poses")
    for rig in RIGS:
        subset = [r for r in results if r[0] == rig]
        print(rig, sum(r[-1] for r in subset), "of", len(subset))
