import sys, numpy as np
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
import importlib.util
spec=importlib.util.spec_from_file_location('w','tools/ct_solver_worker.py'); w=importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
cp=load_addon_module('chain_package'); cs=load_addon_module('chain_solver')
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6'); s=cp.build_solver(meta,arr); mmu=1/meta['units_per_mm']
for f in sys.argv[1:]:
    z=np.load(f) if f!='scan' else None
    poses=z['end'] if z is not None else w.poses_of(s)
    for b,p in zip(s.bodies,poses): b.position[:]=p[:3]; b.quaternion[:]=p[3:]
    w.exact_contact_check(s)
    worst=sorted(((pr.last_penetration*mmu, pr) for pr in s.collision_pairs),key=lambda t:-t[0])[:5]
    print(f.split('/')[-1], 'max overlap %.2f mm'%worst[0][0], [(getattr(pr,'body_a',None).name if hasattr(pr,'body_a') else '?', getattr(pr,'body_b',None).name if hasattr(pr,'body_b') else '?', round(x,2)) for x,pr in worst if x>0.05])
