import bpy, os, math
from mathutils import Vector, Euler
S='/private/tmp/claude-501/-Users-hencohen-Projects/b08f4cba-d056-4c3c-9f08-c9cedcf52f2a/scratchpad'
TAG=os.environ.get('TAG','pose')
sc=bpy.context.scene
keep=dict(engine=sc.render.engine, cam=sc.camera, x=sc.render.resolution_x, y=sc.render.resolution_y, fp=sc.render.filepath, pct=sc.render.resolution_percentage)
hidden=[]
show={'bones','bones_estimated','discs'}
for c in sc.collection.children_recursive:
    if c.name not in show and not c.hide_render:
        c.hide_render=True; hidden.append(c)
sc.render.engine='BLENDER_WORKBENCH'; sc.render.resolution_x=700; sc.render.resolution_y=1100; sc.render.resolution_percentage=100
cam_data=bpy.data.cameras.new('tmpcam'); cam_data.type='ORTHO'; cam_data.ortho_scale=1.1
cam=bpy.data.objects.new('tmpcam',cam_data); sc.collection.objects.link(cam); sc.camera=cam
center=Vector((0.01,0.2,0.05))
views={'front':((0,-2,0),(math.radians(90),0,0)),'side':((2,0,0),(math.radians(90),0,math.radians(90))),'back':((0,2,0),(math.radians(90),0,math.radians(180)))}
for name,(off,rot) in views.items():
    cam.location=center+Vector(off); cam.rotation_euler=Euler(rot)
    sc.render.filepath=f'{S}/{TAG}_{name}.png'; bpy.ops.render.render(write_still=True)
cam_data.ortho_scale=0.7; sc.render.resolution_y=700
cam.location=center+Vector((0,0,2)); cam.rotation_euler=Euler((0,0,0))
sc.render.filepath=f'{S}/{TAG}_top.png'; bpy.ops.render.render(write_still=True)
bpy.data.objects.remove(cam); bpy.data.cameras.remove(cam_data)
for c in hidden: c.hide_render=False
sc.render.engine=keep['engine']; sc.camera=keep['cam']; sc.render.resolution_x=keep['x']; sc.render.resolution_y=keep['y']; sc.render.filepath=keep['fp']; sc.render.resolution_percentage=keep['pct']
print('DONE')
