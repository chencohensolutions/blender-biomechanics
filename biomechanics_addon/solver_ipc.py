"""Shared-memory link between Blender and the out-of-process chain solver (bpy-free).

Blender owns the block: it writes muscle activations and commands; the solver
process (`tools/ct_solver_worker.py`, run from the repository's .venv) writes body
poses. Neither side ever waits for the other: Blender's 60 Hz timer copies
whatever pose is newest, and the worker solves whenever the inputs changed or the
chain has not settled yet.

Layout (one block, little-endian):

    int64 header[HEADER_SLOTS]
    float64 activations[group_count]
    float64 poses[body_count, 7]       (position xyz, quaternion wxyz)
    float64 stats[STAT_SLOTS]
    float64 target[7]                  (a grabbed bone's pose: body center xyz, quaternion wxyz)

Poses use a sequence lock: the worker makes `pose_seq` odd while it writes and
even when it is done; a reader retries while the sequence is odd or changed
during its copy. Inputs use a plain counter (`input_seq`) the worker compares.
"""

import time

import numpy as np
from multiprocessing import shared_memory

MAGIC = 0x42494F4D  # "BIOM"
HEADER_SLOTS = 16
STAT_SLOTS = 8

# header slots
H_MAGIC = 0
H_BODIES = 1
H_GROUPS = 2
H_INPUT_SEQ = 3
H_COMMAND = 4
H_POSE_SEQ = 5
H_SOLVES = 6
H_SETTLED = 7
H_HEARTBEAT = 8
H_ERROR = 9
H_READY = 10
H_TARGET_BODY = 11  # body index the user is holding, or -1
H_TARGET_SEQ = 12  # bumped whenever the target changes

# commands
RUN = 0
PAUSE = 1
RESET = 2  # back to the package's start pose, forces cleared
QUIT = 3

# stats slots
S_SOLVE_MS = 0
S_MOVEMENT_MM = 1
S_PENETRATION_MM = 2
S_STRAIN_PERCENT = 3


def block_size(body_count, group_count):
    return 8 * (HEADER_SLOTS + group_count + body_count * 7 + STAT_SLOTS + 7)


class SharedState:
    """View of the block. create=True allocates it (Blender); otherwise attach by name (worker)."""

    def __init__(self, name=None, body_count=0, group_count=0, create=False):
        if create:
            self.memory = shared_memory.SharedMemory(create=True, size=block_size(body_count, group_count))
        else:
            # track=False: the worker must not unlink Blender's block when it exits.
            self.memory = shared_memory.SharedMemory(name=name, track=False)
        buffer = self.memory.buf
        self.header = np.ndarray((HEADER_SLOTS,), dtype=np.int64, buffer=buffer, offset=0)
        if create:
            self.header[:] = 0
            self.header[H_MAGIC] = MAGIC
            self.header[H_BODIES] = body_count
            self.header[H_GROUPS] = group_count
        elif self.header[H_MAGIC] != MAGIC:
            raise ValueError("shared block is not a biomechanics solver block")
        self.body_count = int(self.header[H_BODIES])
        self.group_count = int(self.header[H_GROUPS])
        offset = 8 * HEADER_SLOTS
        self.activations = np.ndarray((self.group_count,), dtype=np.float64, buffer=buffer, offset=offset)
        offset += 8 * self.group_count
        self.poses = np.ndarray((self.body_count, 7), dtype=np.float64, buffer=buffer, offset=offset)
        offset += 8 * self.body_count * 7
        self.stats = np.ndarray((STAT_SLOTS,), dtype=np.float64, buffer=buffer, offset=offset)
        offset += 8 * STAT_SLOTS
        self.target = np.ndarray((7,), dtype=np.float64, buffer=buffer, offset=offset)
        if create:
            self.target[:] = 0.0
            self.header[H_TARGET_BODY] = -1
            self.activations[:] = 0.0
            self.poses[:] = 0.0
            self.stats[:] = 0.0
        self.owner = create

    @property
    def name(self):
        return self.memory.name

    # Blender side -------------------------------------------------------------------

    def set_activations(self, values):
        self.activations[:] = values
        self.header[H_INPUT_SEQ] += 1

    def set_command(self, command):
        self.header[H_COMMAND] = command
        self.header[H_INPUT_SEQ] += 1

    def set_target(self, body, pose):
        """Hold body `body` at `pose` (center xyz + quaternion wxyz); body -1 lets go."""
        if body >= 0:
            self.target[:] = pose
        self.header[H_TARGET_BODY] = body
        self.header[H_TARGET_SEQ] += 1

    def read_poses(self, last_seq=None, attempts=50):
        """Return (seq, poses copy) of the newest complete pose, or (last_seq, None) if unchanged."""
        for _attempt in range(attempts):
            first = int(self.header[H_POSE_SEQ])
            if first % 2 == 1:
                time.sleep(0.0002)
                continue
            if last_seq is not None and first == last_seq:
                return last_seq, None
            poses = self.poses.copy()
            if int(self.header[H_POSE_SEQ]) == first:
                return first, poses
        return last_seq, None

    # worker side --------------------------------------------------------------------

    def write_poses(self, poses, stats=None):
        self.header[H_POSE_SEQ] += 1  # odd: writing
        self.poses[:] = poses
        if stats is not None:
            self.stats[: len(stats)] = stats
        self.header[H_POSE_SEQ] += 1  # even: complete

    def close(self):
        # Drop the numpy views first; the buffer cannot close while they export it.
        self.header = self.activations = self.poses = self.stats = self.target = None
        self.memory.close()
        if self.owner:
            try:
                self.memory.unlink()
            except FileNotFoundError:
                pass
