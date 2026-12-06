# Tasks: One Vertebra at a Time Animation

**Input**: [spec.md](spec.md), [plan.md](plan.md)

- [x] T001 [US1] Spine order and each bone's pass (FR-001, FR-002) — `movement_math.pass_order`
- [x] T002 [US1] Pose from per-pass factors; degrees per pass (FR-002, FR-003, FR-005) — `movement_math.pass_pose`, `pass_turns`
- [x] T003 [US1] Host tests: end points, one joint at a time, ribs with their vertebra (FR-006) — `tests/test_movement_math.py` `PassTests`
- [x] T004 [US1] Keyframes after the existing animation, markers, frame range; re-run replaces only its own keys (FR-003, FR-004, FR-005) — `ct_poses.animate_sequence`, `clear_sequence`
- [x] T005 [US1] Operator and Poses box button (FR-001) — `BIOMECHANICS_OT_animate_sequence`, `draw_poses`
- [x] T006 [US1] Checked in Blender 5.2 on the CT model, Scan to "Before chair view": 26 passes, first frame = Scan, last = target, one group moving per pass, old keys unchanged
- [x] T007 [US1] Camera behind each vertebra, toggle next to the button (FR-007) — `ct_poses._sequence_camera`, `biomechanics_anim_camera`
