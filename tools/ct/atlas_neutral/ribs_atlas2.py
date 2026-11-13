import sys, json, numpy as np, trimesh
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S,TG,OUT=sys.argv[1:4]
exec(open(f'{S}/atlas_lib.py').read())
cs=load_addon_module('chain_solver'); cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center')
G=dict(np.load(TG))
V=dict(np.load(f'{S}/spine_verts.npz')); RV=dict(np.load(f'{S}/rib_verts.npz'))
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
bodies=[cs.Body(n,arr['body_position'][i],arr['body_quaternion'][i]) for i,n in enumerate(meta['bodies'])]
cons=[cs.DistanceConstraint(bodies[int(arr['c_a'][i])],arr['c_local_a'][i],bodies[int(arr['c_b'][i])],arr['c_local_b'][i],float(arr['c_rest'][i]),compliance=float(arr['c_compliance'][i])) for i in range(len(arr['c_a']))]
B={b.name:b for b in bodies}
ORD=['First','Second','Third','Fourth','Fifth','Sixth','Seventh','Eighth','Ninth','Tenth','Eleventh','Twelfth']
def umeyama(src,dst):   # dst ~ s R src + t, with correspondences from nearest neighbours (ICP)
    src=sub(src,3000); dst=sub(dst,6000); tree=cKDTree(dst)
    s=1.0; R=np.eye(3); t=dst.mean(0)-src.mean(0)
    for _ in range(60):
        q=s*src@R.T+t; d,j=tree.query(q); k=d<=np.quantile(d,0.9); a=src[k]; b=dst[j[k]]
        ma,mb=a.mean(0),b.mean(0); A=a-ma; Bm=b-mb; U,Sg,Vt=np.linalg.svd(A.T@Bm); D=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))])
        R=Vt.T@D@U.T; s=np.trace(np.diag(Sg)@D)/(A**2).sum(); t=mb-s*R@ma
    return s,R,t,np.sqrt((tree.query(s*src@R.T+t)[0]**2).mean())*1000
def rot_fit(src,dst,p):
    src=sub(src,3000); dst=sub(dst,6000); tree=cKDTree(dst); R=np.eye(3)
    for _ in range(60):
        q=(src-p)@R.T+p; d,j=tree.query(q); k=d<=np.quantile(d,0.85)
        H=(src[k]-p).T@(dst[j[k]]-p); U,_,Vt=np.linalg.svd(H); D=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))]); R=Vt.T@D@U.T
    return R,np.sqrt((tree.query((src-p)@R.T+p)[0]**2).mean())*1000
def rib_frame(v,p):
    d=v-p; tip=v[np.argmax(np.linalg.norm(d,axis=1))]; a=(tip-p)/np.linalg.norm(tip-p)
    b=v.mean(0)-p; b=b-a*(b@a); b/=np.linalg.norm(b)        # toward the inside of the rib's curve
    return np.column_stack([a,b,np.cross(a,b)])
def frame_fit(src,dst,p):
    R=rib_frame(dst,p)@rib_frame(src,p).T
    d=cKDTree(sub(dst,6000)).query(sub((src-p)@R.T+p,3000))[0]
    return R,np.sqrt((d**2).mean())*1000
angs=[]
for i in range(1,13):
    # atlas vertebra -> your vertebra (similarity), carries the atlas rib onto your spine as the atlas holds it
    s,R,t,ev=umeyama(atlas(f'Vertebra T{i}'),V[f'T{i}'])
    for side,sx in (('left','l'),('right','r')):
        n=f'rib_{side}_{i}'
        if n not in G: continue
        ar=s*atlas(f'{ORD[i-1]} rib.{sx}')@R.T+t
        vt=cKDTree(V[f'T{i}']); d0=vt.query(RV[n])[0]; p=RV[n][np.argsort(d0)[:40]].mean(0)     # your rib head (touching T_i)
        da=vt.query(ar)[0]; pa=ar[np.argsort(da)[:40]].mean(0)                                    # the atlas rib head
        # scale the atlas rib about your rib head to your rib's length
        L_ct=np.linalg.norm(RV[n]-p,axis=1).max(); L_at=np.linalg.norm(ar-pa,axis=1).max(); ar=p+(ar-pa)*(L_ct/L_at)
        Rr,er=frame_fit(RV[n],ar,p)
        a=np.degrees(np.linalg.norm(Ro.from_matrix(Rr).as_rotvec())); angs.append(a)
        Mx=np.eye(4); Mx[:3,:3]=Rr; Mx[:3,3]=p-Rr@p
        G[n]=G[f"vertebrae_T{i}"]@Mx
        print(f'{n:13s} turned {a:4.1f} deg to the atlas rib (fit {er:4.1f} mm; vertebra fit {ev:.1f} mm)')
G.pop('sternum',None)
print('mean turn %.1f deg'%np.mean(angs))
np.savez(OUT,**G)
