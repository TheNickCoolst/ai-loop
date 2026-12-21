"""Example build script: a ceramic mug.

Run by the harness in an empty scene. The script builds one watertight cup
body (bmesh) and a handle (torus), joins them and adds a material.
"""

import math

import bmesh
import bpy

# Empty scene (also makes this script runnable on its own in Blender).
bpy.ops.wm.read_factory_settings(use_empty=True)

# --- Cup body: closed, watertight mesh built with bmesh ---------------
bm = bmesh.new()
bmesh.ops.create_cone(
    bm, cap_ends=True, cap_tris=False, segments=48, radius1=0.45, radius2=0.45, depth=1.0
)
bmesh.ops.translate(bm, verts=bm.verts, vec=(0.0, 0.0, 0.5))

# Inset the top face to make a rim, then push the inner face down.
top = max((f for f in bm.faces if f.normal.z > 0.9), key=lambda f: f.calc_center_median().z)
bmesh.ops.inset_region(bm, faces=[top], thickness=0.06, depth=0.0, use_even_offset=True)
result = bmesh.ops.extrude_discrete_faces(bm, faces=[top])
inner = result["faces"][0]
bmesh.ops.translate(bm, verts=inner.verts, vec=(0.0, 0.0, -0.88))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

mesh = bpy.data.meshes.new("MugBody")
bm.to_mesh(mesh)
bm.free()
cup = bpy.data.objects.new("MugBody", mesh)
bpy.context.collection.objects.link(cup)

# --- Handle: torus standing in the XZ plane, touching the outer wall ---
# The cup wall ends at x = 0.45. The torus reaches x = location_x - (major + minor),
# so it touches the wall at x = 0.45 and does not overlap the cup.
bpy.ops.mesh.primitive_torus_add(
    major_radius=0.26,
    minor_radius=0.055,
    major_segments=40,
    minor_segments=12,
    location=(0.765, 0.0, 0.52),
    rotation=(math.radians(90.0), 0.0, 0.0),
)
handle = bpy.context.active_object
handle.name = "MugHandle"

# --- Join to one object, smooth shade, add material -------------------
bpy.ops.object.select_all(action="DESELECT")
cup.select_set(True)
handle.select_set(True)
bpy.context.view_layer.objects.active = cup
bpy.ops.object.join()
for poly in cup.data.polygons:
    poly.use_smooth = True

material = bpy.data.materials.new("Ceramic")
material.use_nodes = True
bsdf = material.node_tree.nodes.get("Principled BSDF")
if bsdf is not None:
    bsdf.inputs["Base Color"].default_value = (0.75, 0.28, 0.12, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.25
cup.data.materials.append(material)
