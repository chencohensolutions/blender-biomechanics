import sys, json, numpy as np, trimesh
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S,TG,OUT=sys.argv[1:4]; FRAC=float(sys.argv[4]) if len(sys.argv)>4 else 1.0
exec(open(f'{S}/atlas_lib.py').read())
cs=load_addon_module('chain_solver'); cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center')
G=dict(np.load(TG))
V=dict(np.load(f'{S}/spine_verts.npz')); RV=dict(np.load(f'{S}/rib_verts.npz')); SV=np.load(f'{S}/sternum_verts.npz')['sternum']
ORD=['First','Second','Third','Fourth','Fifth','Sixth','Seventh','Eighth','Ninth','Tenth','Eleventh','Twelfth']
ct_sp=np.vstack([sub(V[f'T{i}'],800) for i in range(1,13)]); at_sp=np.vstack([sub(atlas(f'Vertebra T{i}'),800) for i in range(1,13)])
ct_cg=np.vstack([sub(RV[f'rib_{s}_{i}'],600) for s in ('left','right') for i in range(1,13)]+[sub(SV,800)])
at_cg=np.vstack([sub(atlas(f'{ORD[i-1]} rib.{s}'),600) for s in ('l','r') for i in range(1,13)]+[sub(atlas([k for k in idx if k.startswith('Sternum') or k=='Body of sternum' or k=='Manubrium of sternum'][0]),800)])
Rs,_,es,_=icp(ct_sp,at_sp); Rc,_,ec,_=icp(ct_cg,at_cg)
dR=Rs.T@Rc
e=Ro.from_matrix(dR).as_euler('xyz',degrees=True)
print(f'spine fit {es:.1f} mm, cage fit {ec:.1f} mm; cage vs spine relative to atlas: tilt front/back {e[0]:+.1f}, side {e[1]:+.1f}, turn {e[2]:+.1f} deg')
q=Ro.from_matrix(dR).as_quat(); tw=np.array([q[0],0,0,q[3]]); tw/=np.linalg.norm(tw)
Rx=Ro.from_rotvec(Ro.from_matrix(dR).as_rotvec()*FRAC).as_matrix(); ang=np.linalg.norm(Ro.from_matrix(Rx).as_rotvec())
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
bodies=[cs.Body(n,arr['body_position'][i],arr['body_quaternion'][i]) for i,n in enumerate(meta['bodies'])]
cons=[cs.DistanceConstraint(bodies[int(arr['c_a'][i])],arr['c_local_a'][i],bodies[int(arr['c_b'][i])],arr['c_local_b'][i],float(arr['c_rest'][i]),compliance=float(arr['c_compliance'][i])) for i in range(len(arr['c_a']))]
B={b.name:b for b in bodies}
heads=np.mean([rc.free_rotation_center(cons,B[f'rib_{s}_{i}'],B[f'vertebrae_T{i}']) for s in ('left','right') for i in range(1,13)],axis=0)
for i in range(1,13):
    W=G[f'vertebrae_T{i}']                         # each rib turns with its own vertebra's frame about its own head
    for s in ('left','right'):
        n=f'rib_{s}_{i}'
        if n not in G: continue
        p=rc.free_rotation_center(cons,B[n],B[f'vertebrae_T{i}'])
        M=np.eye(4); M[:3,:3]=Rx; M[:3,3]=p-Rx@p
        G[n]=W@M@np.linalg.inv(W)@G[n]
G.pop('sternum',None)
print(f'cage lowered {np.degrees(ang):+.1f} deg about the rib-spine joints')
np.savez(OUT,**G)
