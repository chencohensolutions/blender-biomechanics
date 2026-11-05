# Feature Specification: Bounded Two-Bone Movement Training

**Feature**: `001-bounded-movement-training`

**Created**: 2026-08-16

**Status**: Not implemented as written (see [plan.md](plan.md) and [tasks.md](tasks.md))

**Input**: The original plan, now [plan.md](plan.md). Everything below is derived from that
text; nothing is added beyond it.

## User Scenarios & Testing

### User Story 1 - Run a bounded, cancellable geometric training (Priority: P1)

A user picks a fixed and a moving mesh in the Rigid collection (first case: sacrum fixed,
right ilium moving), sees the planned workload, starts training, and can cancel at any
time. Blender stays responsive, and the source meshes are never moved.

**Why this priority**: The previous six-dimensional grid run blocked Blender and could grow
combinatorially; nothing else in this feature is usable until a run is safe to start.

**Independent Test**: Train the neutral pose only, then a deliberately small coupled grid,
then cancel a run; check transforms, progress, and cleanup each time.

**Acceptance Scenarios**:

1. **Given** a configuration above the hard sample cap, **When** the user starts training,
   **Then** it is rejected before any proxy or sample work begins.
2. **Given** a running training, **When** the user presses `Esc` or the panel Cancel
   button, **Then** the timer stops, temporary proxy data is deleted, all source transforms
   are restored, and either no result or an explicitly marked partial result remains.
3. **Given** a small coupled grid, **When** training runs, **Then** progress and elapsed
   time advance, Blender remains responsive, and the saved sample count matches the
   estimate.
4. **Given** a completed run, **When** the sacrum and ilium are inspected, **Then** their
   matrices and mesh datablocks are unchanged.

---

### User Story 2 - Check boundary poses against the full meshes (Priority: P2)

After a proxy-based run, the user validates selected boundary poses against the full Rigid
meshes and sees where the proxy and full-mesh classifications disagree.

**Why this priority**: Proxy results are approximations; their accuracy has to be checked
on the poses where it matters.

**Independent Test**: Run full-mesh validation on representative valid and invalid boundary
poses from a saved run.

**Acceptance Scenarios**:

1. **Given** a saved proxy run, **When** the user runs final validation, **Then** only the
   selected boundary poses are checked against the full meshes, not every coarse sample.
2. **Given** a proxy/full-mesh disagreement, **When** validation finishes, **Then** the
   mismatch is recorded and the proxy result is not silently overwritten.

---

### User Story 3 - Re-score spring constraints without repeating collision sampling (Priority: P3)

The user adds or retunes ligament springs (attachment points, slack length, stiffness)
and re-scores an existing geometric dataset without rebuilding proxies or resampling.

**Why this priority**: Anatomical spring parameters change far more often than meshes;
collision sampling is the expensive part.

**Independent Test**: Add a test ligament and re-score one dataset at two stiffness values.

**Acceptance Scenarios**:

1. **Given** a saved dataset, **When** it is re-scored at two stiffness values, **Then**
   collision metrics stay byte-for-byte unchanged while spring energy changes.
2. **Given** a pose where the ligament is slack, **When** it is scored, **Then** its force
   is zero.
3. **Given** a pose over the maximum strain, **When** it is scored, **Then** it gets a hard
   invalid reason.
4. **Given** changed meshes or neutral transforms, **When** re-scoring is requested,
   **Then** the geometry cache is invalid and the data must be retrained.

---

### Edge Cases

- The meshes already overlap or touch at neutral: neutral contact is a measured baseline,
  and arbitrary penetration is not accepted just because neutral overlaps.
- A proxy still exceeds the hard face budget after a coarser retry: abort before sampling
  with a clear diagnostic.
- The add-on is reloaded during or after training: no timers, handlers, temporary proxy
  objects, or orphan meshes remain, and Rigid transforms are unchanged.
- Saved data is stale (mesh or transform changed) or partial: clear errors, never silent use.

## Requirements

### Functional Requirements

**Geometry and data contracts**

- **FR-001**: Training MUST NOT move the Rigid source objects or change their meshes or
  neutral transforms.
- **FR-002**: Proxy construction, pose generation, pose evaluation, result serialization,
  and Blender UI orchestration MUST be separate units.
- **FR-003**: The proxy builder MUST verify the simplified face count, retry with a coarser
  setting when it is over budget, and abort before sampling with a diagnostic when either
  proxy still exceeds the hard face budget.
- **FR-004**: Results MUST record actual proxy vertex/face counts and simplification
  settings.
- **FR-005**: Saved results MUST use training format version 2, with stable sections for
  object identity and geometry fingerprints, neutral transforms, sampling settings, proxy
  metadata, per-pose coordinates, geometric metrics, constraint scores, and summary.
- **FR-006**: Translations MUST be stored in millimeters and rotations in degrees;
  matrices are retained for reproducibility.
- **FR-007**: Neutral contact MUST be recorded as an explicit baseline, with a configurable
  overlap-growth tolerance; results are documented as geometric feasibility, not validated
  physiology.

**Bounded, cancellable execution**

- **FR-008**: Training MUST run as a modal operator on a Blender timer that evaluates a
  small time-bounded batch per tick and returns control to Blender between batches.
- **FR-009**: Users MUST be able to cancel with `Esc` or a panel button; cancellation stops
  the timer, ends progress reporting, deletes temporary proxy data, restores all source
  transforms, and keeps no result or an explicitly marked partial result.
- **FR-010**: Before training, the UI MUST show the planned sample count, estimated proxy
  complexity, and the hard maximum sample count, and MUST reject configurations above the
  cap. Training starts only on an explicit action.
- **FR-011**: The first sacrum/right-ilium run MUST default to a small coarse grid.
- **FR-012**: Sampling MUST evaluate the neutral pose first, then a coarse coupled 6-DOF
  grid, then optional refinement only near validity/contact boundaries, with deterministic
  ordering and a fixed refinement budget. Dense unbounded `steps^6` runs are excluded.

**Evaluation and output**

- **FR-013**: The fixed proxy BVH MUST be cached once; the sampling loop MUST NOT use
  full-resolution meshes.
- **FR-014**: Each pose MUST record pose, overlap/contact metric, clearance, validity, and
  failure reason.
- **FR-015**: A separate final-validation action MUST check selected boundary poses against
  the full Rigid meshes, and every sample/result MUST be marked proxy-only or full-mesh
  validated.
- **FR-016**: Completed data MUST be saved as version-2 JSON in a Blender Text datablock,
  including `complete`, elapsed time, sample counts, proxy counts, neutral baseline, geometry
  fingerprints, and trainer settings, so stale data can be detected.
- **FR-017**: The panel MUST show conservative defaults, planned sample count,
  progress/status, Start/Cancel controls, a completion summary, and separate proxy training
  from full-mesh validation; fixed/moving selection is restricted to the Rigid collection.

**Spring-ready constraint layer**

- **FR-018**: A constraint-evaluator interface MUST take a saved relative pose and return
  named energy, strain, and hard-limit values; geometric validity stays a hard
  collision/contact result and constraint energy only ranks geometrically valid poses.
- **FR-019**: Ligaments MUST be tension-only springs with attachment points in each bone's
  local coordinates, rest/slack length, stiffness, and optional maximum strain, using
  `extension = max(0, length - slack_length)`, storing force/energy per ligament without
  changing the geometric sample.
- **FR-020**: A pubic-symphysis 6-DOF spring (per-axis translation and rotation stiffness,
  hard compression/separation/shear limits) MUST be a separate evaluator for later
  three-body pelvic-ring training, not the two-body SI run.
- **FR-021**: A `Re-score Constraints` action MUST recompute spring energies/validity on
  compatible saved samples without rebuilding proxies or repeating collision sampling;
  changed meshes or neutral transforms MUST invalidate the geometry cache.
- **FR-022**: Once spring data is ready, interaction SHOULD query the nearest/interpolated
  valid low-energy pose instead of the scalar translation/rotation clamp, keeping collision
  and maximum strain as hard constraints. Interaction behavior does not change until
  training output is validated.

**Documentation and cleanup**

- **FR-023**: README MUST document the safe training workflow, expected runtimes,
  cancellation, result location, and the geometric-versus-anatomical distinction;
  DEVELOPMENT_PLAN MUST record format version 2, invariants, and the re-scoring workflow.
- **FR-024**: Format-version-1 assumptions MUST be removed or migrated once version-2
  output is confirmed, keeping clear errors for stale or partial datasets.
- **FR-025**: Add-on unregister/reload MUST clean all temporary objects, meshes, handlers,
  and timers.

### Key Entities

- **Training result (format v2)**: identity and fingerprints, neutral transforms, settings,
  proxy metadata, per-pose samples, constraint scores, summary, completion flag.
- **Pose sample**: relative 6-DOF pose (mm, degrees), overlap/contact metric, clearance,
  validity, failure reason, proxy-only or full-mesh flag.
- **Constraint evaluator**: named energy, strain, and hard-limit values for one pose.
- **Ligament spring**: local attachment points, slack length, stiffness, optional maximum
  strain.

## Success Criteria

- **SC-001**: An oversized grid is rejected before any proxy or sample work begins.
- **SC-002**: After cancel, reload, or completion, the Rigid sacrum and ilium matrices and
  mesh datablocks are unchanged and no temporary data remains.
- **SC-003**: Proxy face counts never exceed the configured cap.
- **SC-004**: Re-scoring at a new stiffness leaves collision metrics byte-for-byte unchanged.

## Assumptions

- Initial scope is two Rigid meshes: fixed sacrum, moving right ilium. Original meshes are
  never training inputs.
- The first deliverable learns geometric feasibility only; it does not claim anatomical SI
  freedom from mesh shape.
- Training runs on Blender's main thread in modal batches because Blender mesh/BVH APIs are
  not generally thread-safe.
- Geometry is retrained when meshes or neutral transforms change; spring parameter changes
  alone need only re-scoring.
