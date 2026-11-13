import sys, numpy as np
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S=sys.argv[1]; LORD=float(sys.argv[2]); KYPH=float(sys.argv[3])   # wanted increase in degrees
cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center')
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
piv=rc.centers_from_package(meta,arr)
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]
chain=['sacrum']+list(reversed(L))
ang={}
# lumbar lordosis grows mostly low in the spine (L4-S1 carry about two thirds in normal backs)
for lv,w in zip(['L5','L4','L3','L2','L1'],[0.30,0.25,0.20,0.15,0.10]): ang[lv]=-np.radians(LORD)*w
kt=[f'T{i}' for i in range(5,13)]            # T4-T12 segments: rotation of T4..T11 relative to the level below
for lv in [f'T{i}' for i in range(4,12)]: ang[lv]=np.radians(KYPH)/8
tilt=Ro.from_matrix(np.load(f'{S}/pelvis_R.npy')).as_euler('xyz')[0]   # the atlas forward pelvic tilt
total=tilt+sum(ang.values())
for lv in ['C7','C6','C5','C4','C3','C2']: ang[lv]=-total/6               # neck curves back so the gaze stays level
T={'sacrum':np.eye(4)}
for lower,upper in zip(chain[:-1],chain[1:]):
    dR=Ro.from_rotvec([ang.get(upper,0.0),0,0]).as_matrix(); c=piv['vertebrae_'+upper]
    M=np.eye(4); M[:3,:3]=dR; M[:3,3]=c-dR@c; T[upper]=T[lower]@M
print('per level deg', {k:round(np.degrees(v),1) for k,v in ang.items()})
import json; json.dump({k:float(v) for k,v in ang.items()}, open(f'{S}/curve_angles.json','w'))
np.savez(f'{S}/atlas_targets_curves.npz', **{'vertebrae_'+k:v for k,v in T.items() if k!='sacrum'})
