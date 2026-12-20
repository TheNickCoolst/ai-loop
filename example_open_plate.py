"""Example with a flaw: an open tube (no caps), so the mesh is not watertight.

Use it to try the repair loop. The rules fixer adds a Solidify modifier.
"""

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

# Open cylinder: end_fill_type='NOTHING' leaves both ends open.
bpy.ops.mesh.primitive_cylinder_add(
    vertices=32, radius=0.4, depth=0.9, end_fill_type="NOTHING", location=(0.0, 0.0, 0.45)
)
tube = bpy.context.active_object
tube.name = "Vase"
for poly in tube.data.polygons:
    poly.use_smooth = True
