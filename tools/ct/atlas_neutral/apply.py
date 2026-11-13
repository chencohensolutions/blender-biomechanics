import numpy as np, sys
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
cs=load_addon_module('chain_solver')
z=np.load(sys.argv[1]); out={}
for n,a,b in zip(z['names'],z['start'],z['end']):
    R0=cs.quat_to_matrix(a[3:]); R1=cs.quat_to_matrix(b[3:]); D=np.eye(4); D[:3,:3]=R1@R0.T; D[:3,3]=b[:3]-D[:3,:3]@a[:3]; out[str(n)]=D
np.savez(sys.argv[2],**out)
