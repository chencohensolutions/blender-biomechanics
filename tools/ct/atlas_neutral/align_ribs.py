import sys, numpy as np, trimesh, json
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S=sys.argv[1]; MODE=sys.argv[2]
exec(open(f'{S}/atlas_lib.py').read())
cs=load_addon_module('chain_solver'); rc=load_addon_module('rotation_center'); cp=load_addon_module('chain_package')
G=dict(np.load(f'{S}/geo_targets_{MODE}.npz')); P=G['P']; Pinv=np.linalg.inv(P)
poses=np.load(f'{S}/geo_{MODE}_poses.npz'); names=list(poses['names'])
RV=dict(np.load(f'{S}/rib_verts.npz'))
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
bodies=[cs.Body(n,arr['body_position'][i],arr['body_quaternion'][i]) for i,n in enumerate(meta['bodies'])]
cons=[cs.DistanceConstraint(bodies[int(arr['c_a'][i])],arr['c_local_a'][i],bodies[int(arr['c_b'][i])],arr['c_local_b'][i],float(arr['c_rest'][i]),compliance=float(arr['c_compliance'][i])) for i in range(len(arr['c_a']))]
B={b.name:b for b in bodies}
def D(name):   # scan -> aligned world transform of a body
    j=names.index(name); a,b=poses['start'][j],poses['end'][j]
    R0=cs.quat_to_matrix(a[3:]); R1=cs.quat_to_matrix(b[3:]); M=np.eye(4); M[:3,:3]=R1@R0.T; M[:3,3]=b[:3]-M[:3,:3]@a[:3]; return M
def tf(M,v): return v@M[:3,:3].T+M[:3,3]
# midline: x of the aligned spine (vertebrae were put on it)
mid=np.mean([tf(D('vertebrae_'+l),np.array([B['vertebrae_'+l].position]))[0,0] for l in ['L3','T8','T1']])
mirror=np.diag([-1.,1,1,1]); mirror[0,3]=2*mid
def rot_about(R,p): M=np.eye(4); M[:3,:3]=R; M[:3,3]=p-R@p; return M
T={}
for i in range(1,13):
    L,Rn=f'rib_left_{i}',f'rib_right_{i}'
    if L not in RV or Rn not in RV: continue
    DL,DR=D(L),D(Rn); lv,rv=tf(DL,RV[L]),tf(DR,RV[Rn])
    vert='vertebrae_T%d'%i
    pL=tf(D(L),np.array([rc.free_rotation_center(cons,B[L],B[vert])]))[0]
    pR=tf(D(Rn),np.array([rc.free_rotation_center(cons,B[Rn],B[vert])]))[0]
    # rotation about the left rib's spine joint that best lays it onto the mirrored right rib
    def fit(src,dst,p,iters=40):
        src=sub(src,3000); dst=sub(dst,6000); tree=cKDTree(dst); R=np.eye(3)
        for _ in range(iters):
            q=(src-p)@R.T+p; d,j=tree.query(q); k=d<=np.quantile(d,0.9)
            A=src[k]-p; Bq=dst[j[k]]-p; H=A.T@Bq; U,_,Vt=np.linalg.svd(H); Dg=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))]); R=Vt.T@Dg@U.T
        return R, np.sqrt((tree.query((src-p)@R.T+p)[0]**2).mean())*1000
    Rfull,e0=fit(lv,tf(mirror,rv),pL)
    Rhalf=Ro.from_matrix(Rfull); Rhalf=Ro.from_rotvec(Rhalf.as_rotvec()*0.5).as_matrix()
    CL=rot_about(Rhalf,pL); lv2=tf(CL,lv)
    Rr,e1=fit(rv,tf(mirror,lv2),pR); CR=rot_about(Rr,pR)
    print(f'rib {i:2d}: mismatch before {e0:4.1f} mm, turns L {np.degrees(np.linalg.norm(Ro.from_matrix(Rhalf).as_rotvec())):4.1f} deg R {np.degrees(np.linalg.norm(Ro.from_matrix(Rr).as_rotvec())):4.1f} deg, after {e1:4.1f} mm')
    T[L]=Pinv@CL@DL; T[Rn]=Pinv@CR@DR
G.update(T)
np.savez(f'{S}/geo_targets_{MODE}_ribs.npz', **G)
