"""Example build script: a simple wooden table.

Run by the harness in an empty scene. The script builds one watertight mesh
with five closed parts: a thin tabletop on top of four legs. The legs stand on
the ground plane (z = 0) and touch the underside of the tabletop (leg z max =
tabletop z min), so the model is grounded, upright and connected, with no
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


# --- Tabletop: thin plate, 1.0 x 1.0 m, from z = 0.72 to z = 0.78 ---
add_box(0.0, 0.0, 0.75, 1.0, 1.0, 0.06)

# --- Four legs: 0.08 x 0.08 m, from z = 0 up to the underside (z = 0.72) ---
for x, y in ((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42), (-0.42, -0.42)):
    add_box(x, y, 0.36, 0.08, 0.08, 0.72)

bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

mesh = bpy.data.meshes.new("Table")
bm.to_mesh(mesh)
bm.free()
table = bpy.data.objects.new("Table", mesh)
bpy.context.collection.objects.link(table)

material = bpy.data.materials.new("Wood")
material.use_nodes = True
principled = material.node_tree.nodes.get("Principled BSDF")
if principled is not None:
    principled.inputs["Base Color"].default_value = (0.45, 0.28, 0.14, 1.0)
    principled.inputs["Roughness"].default_value = 0.7
table.data.materials.append(material)
