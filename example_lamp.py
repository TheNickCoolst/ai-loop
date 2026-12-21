"""Example build script: a simple table lamp.

Run by the harness in an empty scene. The script builds one watertight mesh
with three closed parts: a base, a slim stem and a shade. The base stands on
the ground plane (z = 0), the stem stands on the base and the shade stands on
the stem. The model is grounded, upright and connected, with no overlapping
parts.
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


# --- Base: 0.30 x 0.30 x 0.04 m, from z = 0 to z = 0.04 ---
add_box(0.0, 0.0, 0.02, 0.30, 0.30, 0.04)

# --- Stem: 0.05 x 0.05 m, from z = 0.04 up to the shade (z = 0.60) ---
add_box(0.0, 0.0, 0.32, 0.05, 0.05, 0.56)

# --- Shade: 0.36 x 0.36 x 0.24 m, standing on the stem (z = 0.60 to 0.84) ---
add_box(0.0, 0.0, 0.72, 0.36, 0.36, 0.24)

bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

mesh = bpy.data.meshes.new("Lamp")
bm.to_mesh(mesh)
bm.free()
lamp = bpy.data.objects.new("Lamp", mesh)
bpy.context.collection.objects.link(lamp)

material = bpy.data.materials.new("Fabric")
material.use_nodes = True
principled = material.node_tree.nodes.get("Principled BSDF")
if principled is not None:
    principled.inputs["Base Color"].default_value = (0.85, 0.75, 0.55, 1.0)
    principled.inputs["Roughness"].default_value = 0.8
lamp.data.materials.append(material)
