# Feature Specification: View Along a Vertebra's Axes

**Feature**: `004-vertebra-axis-view`

**Created**: 2026-12-07

**Status**: Implemented (see [tasks.md](tasks.md))

**Input**: "I want to set the view adjacent to an axis of a vertebra."

## User Scenarios & Testing

### User Story 1 - Look at a vertebra straight along its own axes (Priority: P1)

In the Play tab's "Vertebra View" box the user picks a vertebra (click it, or step with the up and
down arrows) and presses Front, Back, Left, Right, Top or Bottom: the 3D view turns to look along
that vertebra's own anatomical axis, orthographic, centred on the vertebra where it sits now.
"Joint axis" looks down the helical axis of the vertebra's joint between the Scan pose and now, and
says how far it turns, how far the axis passes from the disc centre and the slide along it.

**Independent Test**: `tests/test_movement_math.py` (`AxisViewTests`); in Blender, select L4 and
press each button.

## Requirements

- **FR-001**: The axes are the rig's anatomical frames (left from `anatomical_frames.json`, up from
  the discs), carried by the bone's current matrix, not the object's local axes.
- **FR-002**: Front, Back, Left and Right keep the vertebra's up at the top of the screen; Top puts
  its front at the top; Bottom is the radiology axial view (the body's left on the screen's right).
- **FR-003**: Joint axis: the screw axis of the vertebra's move from Scan to now with the bone below
  held still (the sacrum: in space), viewed with the axis pointing at the viewer (the turn reads
  counter-clockwise), centred on the axis point nearest the disc centre.
- **FR-004**: The up and down arrows select the next vertebra along the spine and repeat the last view.
