import sys, json, numpy as np, trimesh
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S=sys.argv[1]
exec(open(f'{S}/atlas_lib.py').read())
V={**dict(np.load(f'{S}/spine_verts.npz')), **dict(np.load(f'{S}/leg_verts.npz'))}
cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center'); cs=load_addon_module('chain_solver')
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
bodies=[cs.Body(n,arr['body_position'][i],arr['body_quaternion'][i]) for i,n in enumerate(meta['bodies'])]
cons=[cs.DistanceConstraint(bodies[int(arr['c_a'][i])],arr['c_local_a'][i],bodies[int(arr['c_b'][i])],arr['c_local_b'][i],float(arr['c_rest'][i]),compliance=float(arr['c_compliance'][i])) for i in range(len(arr['c_a']))]
B={b.name:b for b in bodies}
def pivot(upper,lower): return rc.free_rotation_center(cons,B[upper],B[lower])
FOOT=[k for k in idx if (k.endswith('.l') or k.endswith('.r')) and any(t in k for t in ('foot','Talus','Calcaneus','Navicular','Cuboid','uneiform','etatarsal'))]
def atlas_part(name,side):
    s='.l' if side=='left' else '.r'
    if name=='foot': return np.vstack([atlas(k) for k in FOOT if k.endswith(s)])
    return atlas({'hip':'Hip bone','femur':'Femur','tibia':'Tibia'}[name]+s)
# pelvis: rotation of the CT pelvis onto the atlas pelvis
ct_pelvis=np.vstack([sub(V['sacrum']),sub(V['hip_left']),sub(V['hip_right'])])
at_pelvis=np.vstack([sub(atlas('Sacrum'),8000),sub(atlas('Hip bone.l'),8000),sub(atlas('Hip bone.r'),8000)])
Rp,tp,rms,_=icp(ct_pelvis,at_pelvis)
Rfull=Rp.copy(); np.save(f'{S}/pelvis_R.npy',Rfull)
q=Ro.from_matrix(Rp).as_quat(); tw=np.array([q[0],0,0,q[3]]); tw/=np.linalg.norm(tw)
if len(sys.argv)>2 and sys.argv[2]=='standing':
    Rp=Ro.from_quat(tw).as_matrix()   # standing: the atlas's forward/back pelvic tilt only, scan keeps its sideways tilt
else:
    Rp=(Ro.from_quat(q)*Ro.from_quat(tw).inv()).as_matrix()  # neutral: sideways + turn, scan keeps its sagittal tilt
c=ct_pelvis.mean(0); P=np.eye(4); P[:3,:3]=Rp; P[:3,3]=c-Rp@c
print('pelvis (sideways+turn only)', np.round(np.degrees(euler(Rp)),1)); print('pelvis ICP rms %.1f mm, rotation %.1f deg'%(rms,angle(Rp)), 'euler xyz', np.round(np.degrees(euler(Rp)),1))
rot={'pelvis':Rfull}
T={}  # targets in the scan frame BEFORE the pelvis rotation (applied to everything afterwards)
for side in ('left','right'):
    for part in ('femur','tibia','foot'):
        R,t,rms,_=(icp_long if part=='femur' else icp)(V[f'{part}_{side}'],atlas_part(part,side)); rot[f'{part}_{side}']=R
        print(f'{part}_{side} ICP rms {rms:.1f} mm rot {angle(R):.1f}')
    chain=[('pelvis',f'hip_{side}',None),('pelvis',f'femur_{side}',f'hip_{side}'),(f'femur_{side}',f'tibia_{side}',f'femur_{side}'),(f'tibia_{side}',f'foot_{side}',f'tibia_{side}')]
    Tprev=np.eye(4)
    for lower,upper,body_below in chain[1:]:
        dR=rot[lower].T@rot[upper]
        cpt=pivot(upper,body_below)
        Rt=np.eye(4); Rt[:3,:3]=dR; Rt[:3,3]=cpt-dR@cpt
        Tprev=Tprev@Rt; T[upper]=Tprev.copy()
        print(f'   {upper}: relative change {angle(dR):.1f} deg  euler {np.round(np.degrees(euler(dR)),1)}  pivot->centroid moves {np.linalg.norm(Tprev[:3,:3]@V[upper].mean(0)+Tprev[:3,3]-V[upper].mean(0))*1000:.0f} mm')
sp=dict(np.load(f'{S}/atlas_targets_'+(sys.argv[2] if len(sys.argv)>2 else 'coronal')+'.npz'))
T.update(sp)
np.savez(f'{S}/body_targets_'+(sys.argv[2] if len(sys.argv)>2 else 'coronal')+'.npz', P=P, **T)
