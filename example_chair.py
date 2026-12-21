"""Example build script: a simple wooden chair.

Run by the harness in an empty scene. The script builds one watertight mesh
with six closed parts: a seat, four thin legs and a backrest. The legs stand
on the ground plane (z = 0) and touch the underside of the seat; the backrest
stands on the seat. The model is grounded, upright and connected, with no
overlapping parts.
"""

import bmesh
import bpy

# Empty scene (also makes this script runnable on its own in Blender).
bpy.ops.wm.read_factory_settings(use_empty=True)

bm = bmesh.new()


def add_box(center_x, center_y, center_z, size_x, size_y, size_z):
    """Add one closed box to the shared bmesh."""
    result = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(size_x, size_y, size_z), verts=result["verts"])
    bmesh.ops.translate(bm, vec=(center_x, center_y, center_z), verts=result["verts"])


# --- Seat: 0.5 x 0.5 x 0.06 m, from z = 0.44 to z = 0.50 ---
add_box(0.0, 0.0, 0.47, 0.5, 0.5, 0.06)

# --- Four legs: 0.05 x 0.05 m, from z = 0 up to the underside of the seat ---
for x, y in ((0.21, 0.21), (0.21, -0.21), (-0.21, 0.21), (-0.21, -0.21)):
    add_box(x, y, 0.22, 0.05, 0.05, 0.44)

# --- Backrest: 0.5 x 0.05 x 0.5 m, standing on the seat (z = 0.50 to 1.00) ---
add_box(0.0, -0.225, 0.75, 0.5, 0.05, 0.5)

bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

mesh = bpy.data.meshes.new("Chair")
bm.to_mesh(mesh)
bm.free()
chair = bpy.data.objects.new("Chair", mesh)
bpy.context.collection.objects.link(chair)

material = bpy.data.materials.new("Wood")
material.use_nodes = True
principled = material.node_tree.nodes.get("Principled BSDF")
if principled is not None:
    principled.inputs["Base Color"].default_value = (0.42, 0.26, 0.13, 1.0)
    principled.inputs["Roughness"].default_value = 0.7
chair.data.materials.append(material)
