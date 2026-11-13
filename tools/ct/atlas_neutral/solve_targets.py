import sys, numpy as np, json
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
import importlib.util
spec=importlib.util.spec_from_file_location('w','tools/ct_solver_worker.py'); w=importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
cp=load_addon_module('chain_package'); fm=load_addon_module('chain_solver_fast'); jl=load_addon_module('joint_limits'); cs=load_addon_module('chain_solver')
S=sys.argv[1]
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
_,nets=jl.load_bundle('biomechanics_cache/ct_joint_limits_fullbody_6')
s=cp.build_solver(meta,arr); f=fm.FastSolver(s,limits=jl.limits_for_solver(s,nets),replace_contacts=True)
mmu=1/meta['units_per_mm']
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]
by={b.name:b for b in s.bodies}; T=np.load(sys.argv[2]); targets={k:T[k] for k in T.files if k!='P'}; PEL=T['P'] if 'P' in T.files else np.eye(4)
# pose targets for bodies (positions in solver units == Blender units here?)
print('length_scale',s.length_scale,'units_per_mm',meta['units_per_mm'])
def q_of(R): return cs.matrix_to_quat(R)
start=w.poses_of(s)
holds=[]
for name,A in targets.items():
    b=by[name]; R0=cs.quat_to_matrix(b.quaternion)
    p=A[:3,:3]@b.position+A[:3,3]; q=q_of(A[:3,:3]@R0)
    holds.append(cs.PoseConstraint(b,p,q,position_compliance=1e-4,rotation_compliance=1e-4,max_position_step=cs.PoseConstraint.DEFAULT_POSITION_STEP*s.length_scale))
s.pose_constraints=[h for h in s.pose_constraints if h.body.name not in targets]+holds
last=None; n=0
while n<6000:
    before=w.poses_of(s); f.solve(); after=w.poses_of(s); n+=1
    prev=before if last is None else last
    if last is not None and np.sum((after[:,:3]-prev[:,:3])*(after[:,:3]-before[:,:3]))<0: last=None
    else: w.extrapolate(s,prev,after,0.95); last=after
    mv=np.linalg.norm(w.poses_of(s)[:,:3]-before[:,:3],axis=1).max()*mmu
    if not s.is_finite(): print('DIVERGED'); break
    if mv<0.01: break
end=w.poses_of(s)
for row in end:
    row[:3]=PEL[:3,:3]@row[:3]+PEL[:3,3]; row[3:]=cs.matrix_to_quat(PEL[:3,:3]@cs.quat_to_matrix(row[3:]))
names=[b.name for b in s.bodies]
d=np.linalg.norm(end[:,:3]-start[:,:3],axis=1)*mmu
err=max(np.linalg.norm(by[k].position-h.target_position)*mmu for k,h in zip(targets,holds))
print('solves',n,'max hold error mm',round(err,2),'strain',round(s.max_strain()*100,1),'pen',round(s.max_penetration()*mmu,2))
for j in np.argsort(-d)[:15]: print(f'  {names[j]:18s} moved {d[j]:5.1f} mm')
ribs=[j for j,nm in enumerate(names) if nm.startswith('rib_')]
print('ribs moved mean',round(d[ribs].mean(),1),'max',round(d[ribs].max(),1))
np.savez(sys.argv[3], start=start, end=end, names=np.array(names), centers=arr['body_center'])
cn=meta['constraint_names']
st=sorted(((c.strain(),cn[i]) for i,c in enumerate(s.distance_constraints) if c.rest_length>=0.003),reverse=True)[:12]
for x,nm in st: print(f'  strain {x*100:5.1f}%  {nm}')
