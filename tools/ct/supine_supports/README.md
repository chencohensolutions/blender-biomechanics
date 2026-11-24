# Supine supports: cushions that bring the body into a target pose

Lying on the back like in the CT, where should soft supports go (place, height, firmness) so
gravity settles the body into a saved pose? The scan is the zero point: gravity is already in it,
so every joint is relaxed there; only the change from the scan costs anything.

    S=<scratch dir>
    # 1. export bone meshes + all saved poses from the running Blender (see export snippet below)
    .venv/bin/python tools/ct/supine_supports/ct_trunk.py $S/rig_export.npz $S/ct_trunk.npz
    .venv/bin/python tools/ct/supine_supports/solve_supports.py $S/rig_export.npz $S/ct_trunk.npz "POSE" $S/sup.json [--weight 75]
    .venv/bin/python tools/ct/supine_supports/forward_check.py $S/rig_export.npz $S/ct_trunk.npz $S/sup.json $S/fw.npz
    .venv/bin/python tools/ct/supine_supports/plot_supports.py $S/rig_export.npz $S/sup.json $S/fw.npz $S/supports.png
    .venv/bin/python tools/ct/supine_supports/show_in_blender.py $S/sup.json $S/fw.npz "SHORT NAME" [--load]

- `ct_trunk.py`: tissue mass per bone from the CT densities (601 abdomen + 404 chest), back skin and
  table. The CT field of view crops the sides, so only the distribution is used; the trunk total is
  de Leva 43.5 % of body weight.
- `body_model.py`: segment tree (pelvis, each vertebra with its ribs, head, legs; cage bones spread
  over T2-T7; arms left out), joint centres, masses, passive stiffness from the literature.
- `solve_supports.py`: inverse statics. Candidate cushions on the back skin (30 cm wide blocks),
  pillow, neck roll, thighs, calves, heels, side bolsters; non-negative least squares on the joint
  moment equations (weighted by 1/stiffness, so residual = degrees), pruned to ~12 cushions. Height =
  skin gap in the target + 8 mm squash (firm blocks: pose follows their heights, not the stiffness).
- `forward_check.py`: energy minimisation (joint springs + gravity + one-sided foam + bed), at half,
  nominal and double stiffness. Back cushions touch all skin in their footprint; the pillow is shaped
  to the head. Narrow off-centre pads were tried first: the trunk rolled off them.

Export snippet (run through tools/ct/blender_bridge.py exec): for every body in
ct_chain_package_fullbody_8/chain.json save `mats[pose][body]` from the `biomechanics_pose:<pose>`
properties and up to 4000 local mesh vertices as `v_<body>`; `names`, `poses` arrays.
