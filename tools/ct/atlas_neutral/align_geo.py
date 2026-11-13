import sys, json, numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Ro
S=sys.argv[1]; MODE=sys.argv[2] if len(sys.argv)>2 else 'neutral'
exec(open(f'{S}/atlas_lib.py').read())
V={**dict(np.load(f'{S}/spine_verts.npz')), **dict(np.load(f'{S}/leg_verts.npz')), **dict(np.load(f'{S}/head_verts.npz'))}
def symplane(v, n0=np.array([1.,0,0])):
    """normal n (x-ish) and a point on the best mirror plane of the point cloud"""
    v=sub(v,6000); c=v.mean(0); p=v-c; tree=cKDTree(p)
    def cost(x):
        n=Ro.from_rotvec([0,x[1],x[0]]).apply(n0); q=p-2*np.outer(p@n-x[2],n); d,_=tree.query(q); return np.mean(np.minimum(d,0.01)**2)
    best=min((minimize(cost,[y0,0,0],method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-13,maxiter=600)) for y0 in np.radians([-15,0,15])), key=lambda r:r.fun)
    n=Ro.from_rotvec([0,best.x[1],best.x[0]]).apply(n0)
    return n, c+best.x[2]*n, np.sqrt(best.fun)*1000
def align(a,b):
    v=np.cross(a,b); c=a@b; k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+k+k@k/(1+c)
ex=np.array([1.,0,0])
# 1. pelvis: its mirror plane becomes the world's sagittal plane (x = const); sagittal tilt kept
pel=np.vstack([V['sacrum'],V['hip_left'],V['hip_right']])
npel,ppel,r=symplane(pel); print('pelvis plane normal',np.round(npel,3),'rms %.1f'%r)
Rp=align(npel,ex); pc=pel.mean(0)
P=np.eye(4); P[:3,:3]=Rp; P[:3,3]=pc-Rp@pc
mid=(P[:3,:3]@ppel+P[:3,3])[0]   # midline x after the pelvis turn
Pinv=np.linalg.inv(P)
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]
T={}
def target(name, v):
    n,pt,r=symplane(v); c=v.mean(0)
    R=align(n,ex); A=np.eye(4); A[:3,:3]=R; A[:3,3]=c-R@c
    newpt=R@(pt-c)+c; A[0,3]+=mid-newpt[0]          # onto the midline
    print(f'{name:8s} tilt/turn {np.degrees(np.arccos(np.clip(n@ex,-1,1))):4.1f} deg  off-midline {(pt[0]-mid)*1000:6.1f} mm  rms {r:.1f}')
    return Pinv@A      # targets are given before the global pelvis turn
for lv in L: T['vertebrae_'+lv]=target(lv,V[lv])
T['skull']=target('skull',np.vstack([V['skull'],V['mandible']]))
# legs: atlas relative frames as before (hips/knees straight), from body_targets_coronal
old=dict(np.load(f'{S}/body_targets.npz'))
for k in old:
    if k.startswith(('femur','tibia','foot')): T[k]=old[k]
if MODE in ('standing','curves'):
    st=dict(np.load(f'{S}/atlas_targets_'+MODE+'.npz'))
    # sagittal standing curve on top: add each level's standing sagittal rotation about its own pivot
    # (computed in the scan frame, applied before the side alignment)
    if MODE=='curves':
        # sagittal chain built on the ALIGNED spine: each level turns about its own pivot as the
        # alignment placed it, so neighbours stay joined
        import json
        ang=json.load(open(f'{S}/curve_angles.json'))
        cp_=load_addon_module('chain_package') if 'load_addon_module' in dir() else None
        sys.path.insert(0,'tools')
        from _addon_import import load_addon_module
        cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center')
        meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6'); piv=rc.centers_from_package(meta,arr)
        A={k:P@T[k] for k in T}            # aligned world transforms (scan -> aligned)
        chain=['sacrum']+list(reversed(L)); W={'sacrum':np.eye(4)}
        for lower,upper in zip(chain[:-1],chain[1:]):
            name='vertebrae_'+upper; p=A[name][:3,:3]@piv[name]+A[name][:3,3]
            dR=Ro.from_rotvec([ang.get(upper,0.0),0,0]).as_matrix(); M=np.eye(4); M[:3,:3]=dR; M[:3,3]=p-dR@p
            W[upper]=W[lower]@M
        for lv in L: T['vertebrae_'+lv]=Pinv@W[lv]@A['vertebrae_'+lv]
        T['skull']=Pinv@W['C1']@A['skull']
    else:
        for k,v in st.items():
            if k in T: T[k]=T[k]@v
        T['skull']=T['skull']@st['vertebrae_C1']   # the head rides on C1's standing change
    # the atlas's forward pelvic tilt (sagittal part of the whole-pelvis fit), about the pelvis center
    q=Ro.from_matrix(np.load(f'{S}/pelvis_R.npy')).as_quat(); tw=np.array([q[0],0,0,q[3]]); tw/=np.linalg.norm(tw)
    Rt=Ro.from_quat(tw).as_matrix()
    # the pelvis tips about the line through the hip joint centres, so the legs can stay standing
    sys.path.insert(0,'tools')
    from _addon_import import load_addon_module
    cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center'); cs=load_addon_module('chain_solver')
    meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
    bodies=[cs.Body(n,arr['body_position'][i],arr['body_quaternion'][i]) for i,n in enumerate(meta['bodies'])]
    cons=[cs.DistanceConstraint(bodies[int(arr['c_a'][i])],arr['c_local_a'][i],bodies[int(arr['c_b'][i])],arr['c_local_b'][i],float(arr['c_rest'][i]),compliance=float(arr['c_compliance'][i])) for i in range(len(arr['c_a']))]
    B={b.name:b for b in bodies}
    hips=np.mean([rc.free_rotation_center(cons,B['femur_'+sd],B['hip_'+sd]) for sd in ('left','right')],axis=0)
    c=P[:3,:3]@hips+P[:3,3]; Tt=np.eye(4); Tt[:3,:3]=Rt; Tt[:3,3]=c-Rt@c
    Pold=P.copy(); P=Tt@P
    Pn_inv=np.linalg.inv(P)
    for k in list(T):
        if k.startswith(('femur','tibia','foot')): T[k]=Pn_inv@Pold@T[k]   # legs keep their world pose
np.savez(f'{S}/geo_targets_{MODE}.npz', P=P, **T)
