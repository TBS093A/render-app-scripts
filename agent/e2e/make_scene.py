"""Builds a tiny animated test scene. Run inside the Blender image:

    blender -b --factory-startup --python make_scene.py -- /work/out/scene.blend

Default cube, camera and light; the cube rotates over frames 1-4; 64x64 Cycles at 4 samples, so a frame
renders in about a second on a CPU.
"""

import sys

import bpy

output = sys.argv[sys.argv.index("--") + 1]

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 4
scene.render.resolution_x = 64
scene.render.resolution_y = 64
scene.render.resolution_percentage = 100
scene.frame_start = 1
scene.frame_end = 4

cube = bpy.data.objects["Cube"]
for frame, angle in ((1, 0.0), (4, 1.2)):
    cube.rotation_euler = (0.0, 0.0, angle)
    cube.keyframe_insert(data_path="rotation_euler", frame=frame)

bpy.ops.wm.save_as_mainfile(filepath=output)
print(f"saved {output}")
