"""Example build script: a simple wooden bookshelf.

Run by the harness in an empty scene. The script builds one watertight mesh
with seven closed parts: a bottom plate, two side walls, a back wall and three
shelves. The bottom plate stands on the ground plane (z = 0); the side walls,
back wall and shelves touch each other without overlapping. The model is
grounded, upright and connected.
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


# --- Bottom plate: 0.80 x 0.30 x 0.04 m, from z = 0 to z = 0.04 ---
add_box(0.0, 0.0, 0.02, 0.80, 0.30, 0.04)

# --- Two side walls: 0.04 m thick, from z = 0.04 up to z = 1.20 ---
add_box(-0.38, 0.0, 0.62, 0.04, 0.30, 1.16)
add_box(0.38, 0.0, 0.62, 0.04, 0.30, 1.16)

# --- Back wall: 0.72 x 0.03 m, between the side walls, z = 0.04 to z = 1.20 ---
add_box(0.0, 0.135, 0.62, 0.72, 0.03, 1.16)

# --- Three shelves: 0.72 x 0.27 x 0.03 m, touching sides and back wall ---
add_box(0.0, -0.015, 0.365, 0.72, 0.27, 0.03)
add_box(0.0, -0.015, 0.715, 0.72, 0.27, 0.03)
add_box(0.0, -0.015, 1.115, 0.72, 0.27, 0.03)

bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

mesh = bpy.data.meshes.new("Bookshelf")
bm.to_mesh(mesh)
bm.free()
bookshelf = bpy.data.objects.new("Bookshelf", mesh)
bpy.context.collection.objects.link(bookshelf)

material = bpy.data.materials.new("Wood")
material.use_nodes = True
principled = material.node_tree.nodes.get("Principled BSDF")
if principled is not None:
    principled.inputs["Base Color"].default_value = (0.36, 0.22, 0.12, 1.0)
    principled.inputs["Roughness"].default_value = 0.75
bookshelf.data.materials.append(material)
