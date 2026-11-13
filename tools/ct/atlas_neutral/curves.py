import sys, numpy as np
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
cs=load_addon_module('chain_solver'); cp=load_addon_module('chain_package')
S=sys.argv[1]
V=dict(np.load(f'{S}/spine_verts.npz'))
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]+['sacrum']
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6'); names=list(meta['bodies'])
def body(lv): return 'sacrum' if lv=='sacrum' else 'vertebrae_'+lv
# vertebral body axis per level: superior-inferior direction of the anterior body (front half of the vertebra), from its PCA in scan
def up_axis(v):
    c=v.mean(0); front=v[v[:,1]<np.median(v[:,1])]       # anterior (y smaller = anterior)
    w,E=np.linalg.eigh(np.cov((front-front.mean(0)).T)); return E[:,0] if abs(E[2,0])>0.5 else np.array([0,0,1.])
def curve_angles(poses):
    out={}
    pts={lv:None for lv in L}
    for lv in L:
        j=names.index(body(lv)); R=cs.quat_to_matrix(poses[j][3:]); R0=cs.quat_to_matrix(arr['body_quaternion'][j])
        c=V[lv].mean(0); p0=arr['body_position'][j]
        pts[lv]=R@R0.T@(c-p0)+poses[j][:3]
    def tangent(a,b): d=pts[b]-pts[a]; return np.degrees(np.arctan2(d[1],d[2]))   # sagittal angle of the line a->b
    # Cobb-like angle from centroid-curve tangents
    lord=tangent('L1','T12')-tangent('sacrum','L5')
    kyph=tangent('T4','T3')-tangent('T12','T11')
    return lord, kyph
for f in sys.argv[2:]:
    z=np.load(f); print(f.split('/')[-1], 'lordosis(L1-S1 tangent) %.0f deg, kyphosis(T4-T12 tangent) %.0f deg'%curve_angles(z['end']))
z=np.load(sys.argv[2]); print('scan', 'lordosis %.0f, kyphosis %.0f'%curve_angles(z['start']))
