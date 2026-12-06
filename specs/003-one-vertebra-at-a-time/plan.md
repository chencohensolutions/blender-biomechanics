# Plan: One Vertebra at a Time Animation

- `biomechanics_addon/movement_math.py`: `pass_order` (spine order and each bone's pass),
  `pass_turns` (degrees per pass) and `pass_pose` (a pose from per-pass factors, built on `mix`,
  which already turns each joint about its centre in its parent's coordinates).
- `biomechanics_addon/ct_poses.py`: `animate_sequence` keys every bone, disc and cartilage through
  the passes (location + quaternion, raw coordinates so the pin view still applies), after any
  existing keys; `clear_sequence` removes only those keys; operator
  `biomechanics.animate_sequence` and a button with "Each (s)" in the Poses box's Animation rows.
- No schema change. Constitution: bpy work stays on the main thread; the maths is host-testable.
