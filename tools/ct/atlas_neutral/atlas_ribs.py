import sys, json, numpy as np, trimesh
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S,TG,PO,OUT=sys.argv[1:5]
exec(open(f'{S}/atlas_lib.py').read())
cs=load_addon_module('chain_solver'); cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center')
G=dict(np.load(TG)); z=np.load(PO); names=list(z['names'])
def D(k):
    j=names.index(k); a,b=z['start'][j],z['end'][j]
    R0=cs.quat_to_matrix(a[3:]); R1=cs.quat_to_matrix(b[3:]); X=np.eye(4); X[:3,:3]=R1@R0.T; X[:3,3]=b[:3]-X[:3,:3]@a[:3]; return X
V=dict(np.load(f'{S}/spine_verts.npz')); RV=dict(np.load(f'{S}/rib_verts.npz'))
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
bodies=[cs.Body(n,arr['body_position'][i],arr['body_quaternion'][i]) for i,n in enumerate(meta['bodies'])]
cons=[cs.DistanceConstraint(bodies[int(arr['c_a'][i])],arr['c_local_a'][i],bodies[int(arr['c_b'][i])],arr['c_local_b'][i],float(arr['c_rest'][i]),compliance=float(arr['c_compliance'][i])) for i in range(len(arr['c_a']))]
B={b.name:b for b in bodies}
ORD=['First','Second','Third','Fourth','Fifth','Sixth','Seventh','Eighth','Ninth','Tenth','Eleventh','Twelfth']
G.pop('sternum',None)   # the sternum follows the ribs
mis_before=[]; mis_fit=[]
for i in range(1,13):
    Rv,_,ev,_=icp(V[f'T{i}'],atlas(f'Vertebra T{i}'))
    for side,s in (('left','.l'),('right','.r')):
        n=f'rib_{side}_{i}'
        if n not in RV or n not in G: continue
        Rr,_,er,_=icp_long(RV[n],atlas(f'{ORD[i-1]} rib{s}')) if i>2 else icp(RV[n],atlas(f'{ORD[i-1]} rib{s}'))
        dR=Rv.T@Rr                                     # atlas rib orientation relative to its vertebra, in scan terms
        cur=D(f'vertebrae_T{i}')[:3,:3].T@D(n)[:3,:3]  # how the current pose already turned the rib relative to T_i
        mis_before.append(np.degrees(np.linalg.norm(Ro.from_matrix(cur.T@dR).as_rotvec()))); mis_fit.append(er)
        p=rc.free_rotation_center(cons,B[n],B[f'vertebrae_T{i}'])
        M=np.eye(4); M[:3,:3]=dR; M[:3,3]=p-dR@p
        G[n]=G[f'vertebrae_T{i}']@M
        print(f'{n:14s} atlas fit {er:4.1f} mm, differs from atlas by {mis_before[-1]:4.1f} deg')
print('mean difference from atlas before: %.1f deg'%np.mean(mis_before))
np.savez(OUT,**G)
