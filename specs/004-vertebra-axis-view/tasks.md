# Tasks: View Along a Vertebra's Axes

**Input**: [spec.md](spec.md)

- [x] T001 [US1] Viewport rotation from a bone's anatomical axes and side (FR-001, FR-002) — `movement_math.view_basis`, `view_from`
- [x] T002 [US1] Helical axis of a joint between two poses, parent held still (FR-003) — `movement_math.joint_screw`
- [x] T003 [US1] Host tests — `tests/test_movement_math.py` `AxisViewTests`
- [x] T004 [US1] Operator, Play-tab box, stepping along the spine (FR-002, FR-003, FR-004) — `ct_axis_view`
- [x] T005 [US1] Checked headless on the CT model, "Before chair view" against Scan: L5 3.3°, axis 51 mm from the disc; L4 2.3°, 49 mm
