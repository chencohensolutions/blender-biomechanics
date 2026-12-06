# Feature Specification: One Vertebra at a Time Animation

**Feature**: `003-one-vertebra-at-a-time`

**Created**: 2026-12-06

**Status**: Implemented (see [tasks.md](tasks.md))

**Input**: "There is a pose named 'Before chair view'. I want to see the movement of every vertebra
that moves from the Scan pose into it, from the sacrum to C1, one pass on each vertebra at a time.
Add an animation in Blender so I can play it."

## User Scenarios & Testing

### User Story 1 - Watch a pose change one vertebra at a time (Priority: P1)

A user has two saved poses (Scan and a target). In the Poses box they press "One vertebra at a
time, sacrum up" and play the timeline: the sacrum moves first, then L5 on the sacrum, and so on up
to the skull. While one vertebra moves, the ones below are already in the target pose and the ones
above ride along unchanged.

**Independent Test**: `tests/test_movement_math.py` (`PassTests`); in Blender, press the button and
play.

**Acceptance Scenarios**:

1. **Given** a start and a target pose, **When** the animation is made, **Then** its first frame is
   the start pose and its last frame the target pose.
2. **Given** the pass of one vertebra, **When** it plays, **Then** only the joints of that vertebra
   and of the bones that hang on it (its ribs; the legs with the sacrum; sternum, shoulders and
   arms with the sternum's vertebra) change.
3. **Given** an animation already on the timeline, **When** the new one is made, **Then** the old
   keyframes are unchanged and the new frames start after them.

## Requirements

- **FR-001**: The order is the spine bottom up: sacrum, L5 to L1, T12 to T1, C7 to C1, skull.
- **FR-002**: A pass moves its vertebra against the vertebra below (the sacrum: in space), about
  the joint centre, with ease in and out; every non-spine bone takes its turn with the nearest
  spine bone it hangs on. Discs and cartilage are carried as in Load Pose.
- **FR-003**: First frame = start pose, last frame = target pose.
- **FR-004**: Existing keyframes are kept; the new ones start at the next round hundred after the
  last existing key. Making the animation again replaces only its own keys and markers.
- **FR-005**: Each pass has a timeline marker naming the vertebra and the degrees its joint turns;
  the scene's frame range is set to the new animation.
- **FR-007**: Optional camera: it sits straight behind each vertebra (350 mm back along the vertebra's own
  back axis in the target pose) for that vertebra's pass, glides to the next in the pause, and becomes the
  scene camera; the 3D views switch to it.
- **FR-006**: The pass maths is bpy-free and covered by host tests.
