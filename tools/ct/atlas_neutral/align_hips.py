import sys, json, numpy as np, trimesh
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S=sys.argv[1]; SRC=sys.argv[2]; POSES=sys.argv[3]; OUT=sys.argv[4]
exec(open(f'{S}/atlas_lib.py').read())
cs=load_addon_module('chain_solver'); rc=load_addon_module('rotation_center'); cp=load_addon_module('chain_package')
G=dict(np.load(SRC)); P=G['P']; Pinv=np.linalg.inv(P)
poses=np.load(POSES); names=list(poses['names'])
V=dict(np.load(f'{S}/leg_verts.npz'))
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
bodies=[cs.Body(n,arr['body_position'][i],arr['body_quaternion'][i]) for i,n in enumerate(meta['bodies'])]
cons=[cs.DistanceConstraint(bodies[int(arr['c_a'][i])],arr['c_local_a'][i],bodies[int(arr['c_b'][i])],arr['c_local_b'][i],float(arr['c_rest'][i]),compliance=float(arr['c_compliance'][i])) for i in range(len(arr['c_a']))]
B={b.name:b for b in bodies}
def D(name):
    j=names.index(name); a,b=poses['start'][j],poses['end'][j]
    R0=cs.quat_to_matrix(a[3:]); R1=cs.quat_to_matrix(b[3:]); M=np.eye(4); M[:3,:3]=R1@R0.T; M[:3,3]=b[:3]-M[:3,:3]@a[:3]; return M
def tf(M,v): return v@M[:3,:3].T+M[:3,3]
mid=np.mean([tf(D('vertebrae_'+l),np.array([B['vertebrae_'+l].position]))[0,0] for l in ['L3','L5','T8']])
mirror=np.diag([-1.,1,1,1]); mirror[0,3]=2*mid
def rot_about(R,p): M=np.eye(4); M[:3,:3]=R; M[:3,3]=p-R@p; return M
def fit(src,dst,p,iters=50):
    src=sub(src,4000); dst=sub(dst,8000); tree=cKDTree(dst); R=np.eye(3)
    for _ in range(iters):
        q=(src-p)@R.T+p; d,j=tree.query(q); k=d<=np.quantile(d,0.9)
        A=src[k]-p; Bq=dst[j[k]]-p; H=A.T@Bq; U,_,Vt=np.linalg.svd(H); Dg=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))]); R=Vt.T@Dg@U.T
    return R, np.sqrt((tree.query((src-p)@R.T+p)[0]**2).mean())*1000
lv,rv=tf(D('hip_left'),V['hip_left']),tf(D('hip_right'),V['hip_right'])
pL=tf(D('hip_left'),np.array([rc.free_rotation_center(cons,B['hip_left'],B['sacrum'])]))[0]
pR=tf(D('hip_right'),np.array([rc.free_rotation_center(cons,B['hip_right'],B['sacrum'])]))[0]
_,e_before=fit(lv,tf(mirror,rv),pL,iters=0)
Rf,_=fit(lv,tf(mirror,rv),pL)
Rh=Ro.from_rotvec(Ro.from_matrix(Rf).as_rotvec()*0.5).as_matrix(); CL=rot_about(Rh,pL); lv2=tf(CL,lv)
Rr,e_after=fit(rv,tf(mirror,lv2),pR); CR=rot_about(Rr,pR)
deg=lambda R: np.degrees(np.linalg.norm(Ro.from_matrix(R).as_rotvec()))
print(f'ilium: L turns {deg(Rh):.1f} deg {np.round(np.degrees(Ro.from_matrix(Rh).as_euler("xyz")),1)}, R turns {deg(Rr):.1f} deg {np.round(np.degrees(Ro.from_matrix(Rr).as_euler("xyz")),1)}; mirror mismatch {e_before:.1f} -> {e_after:.1f} mm')
for side,C in (('left',CL),('right',CR)):
    for part in ('hip','femur','tibia','foot'):
        n=f'{part}_{side}'
        base = G[n] if n in G else Pinv@D(n)
        # targets live before the global pelvis turn: T' = Pinv C P T
        G[n]=Pinv@C@P@base
np.savez(OUT, **G)
