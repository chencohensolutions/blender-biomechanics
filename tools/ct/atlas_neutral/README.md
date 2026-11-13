# Atlas neutral pose (scratch pipeline, kept for reproducibility)

Run from the repository root with the .venv Python; S is a working folder holding
spine_verts.npz / leg_verts.npz (neutral world vertices exported from Blender).

1. sym.py S/spine_verts.npz S/sym.npy           vertebra symmetry planes (scoliosis measure)
2. atlas_spine.py S coronal                       per-level CT->atlas rotations; spine targets keep the
                                                  scan's sagittal curve (swing-twist about x)
3. atlas_body.py S                                pelvis (sideways + turn only) and leg targets
                                                  (hip, knee, ankle about their free rotation centers)
4. solve_targets.py S S/body_targets.npz S/out.npz  drives the fullbody_6 solver to the targets
                                                  (stiff holds, momentum), ribs and arms free

The resulting poses were written into Blender and saved as the poses "Atlas spine (sideways)"
and "Atlas neutral (spine, pelvis, legs)". The package and rest lengths are unchanged.
