"""Play / Lab split for the CT spine rig.

Two workspaces made by Setup Workspaces (biomechanics.setup_workspaces), each a copy of the
current layout:

* Play: a "Play" sidebar tab with the solver state, three modes (Pose, Contract, View) and Reset
  Pose, plus a hint bar along the bottom of the viewport. Entering Play starts the solver; a 1 s
  watchdog restarts it when its heartbeat stops for 3 s or it exits (at most 3 times a minute).
* Lab: a "Lab" sidebar tab with the CT rig tuning panel (panels.py) and a Training progress box
  that reads the trainers' training_live.json (file read only).

Panels show only in their workspace; when neither workspace exists, both show everywhere.
"""

import collections
import json
import os
import time

import blf  # pyright: ignore[reportMissingImports]
import bpy  # pyright: ignore[reportMissingImports]
import gpu  # pyright: ignore[reportMissingImports]
from gpu_extras.batch import batch_for_shader  # pyright: ignore[reportMissingImports]

from . import ct_rig
from .solver_ipc import H_HEARTBEAT

PLAY = "Play"
LAB = "Lab"
WATCHDOG_SECONDS = 1.0
STALL_SECONDS = 3.0
STARTUP_GRACE_SECONDS = 90.0  # first heartbeat can wait for the worker's compile
MAX_RESTARTS = 3
RESTART_WINDOW = 60.0
TRAINING_READ_SECONDS = 2.0
LIVE_FILE = "training_live.json"

MODE_HINTS = {
    "POSE": "POSE   click a bone  |  G move  |  R rotate (vertebrae turn about their disc)  |  click to confirm, Esc/RMB cancel  |  Release Bone lets it settle",
    "CONTRACT": "CONTRACT   hold LMB on a muscle to contract   |   hold RMB to relax, quick RMB releases",
    "VIEW": "VIEW   MMB orbit   |   Shift+MMB pan   |   wheel zoom",
}


# ---------------------------------------------------------------------------
# Workspace helpers


def split_exists():
    workspaces = bpy.data.workspaces
    return PLAY in workspaces or LAB in workspaces


def in_workspace(context, name):
    """True in the named workspace, or anywhere when neither Play nor Lab exists yet."""
    if not split_exists():
        return True
    workspace = getattr(context, "workspace", None)
    return workspace is not None and workspace.name == name


def _windows_in(name):
    manager = bpy.context.window_manager
    if manager is None:
        return []
    return [window for window in manager.windows if window.workspace is not None and window.workspace.name == name]


# ---------------------------------------------------------------------------
# Solver watchdog


class _Watch:
    want = False  # Play wants the solver running (auto-start / restart)
    last_heartbeat = None
    last_change = 0.0
    started = 0.0
    stalled = False
    restarts = collections.deque()
    message = ""
    play_visible = False
    tick = 0
    owned = None  # the SolverLink play_lab started; only that one is restarted


def solver_state():
    """'running', 'starting', 'stalled' or 'stopped'."""
    if not ct_rig.solver_running():
        return "stopped"
    if _Watch.stalled:
        return "stalled"
    try:
        status = ct_rig.link().status()
    except Exception:
        return "starting"
    if not status["alive"]:
        return "stopped"
    return "running" if status["ready"] else "starting"


def _start(scene, reason):
    """Start (or restart) the solver; returns True when it is running."""
    try:
        ct_rig.start_solver(scene)
    except (ValueError, OSError) as error:
        _Watch.message = f"Could not start the solver: {error}"
        _Watch.want = False
        return False
    _Watch.owned = ct_rig.link()
    now = time.monotonic()
    _Watch.last_heartbeat = None
    _Watch.last_change = now
    _Watch.started = now
    _Watch.stalled = False
    if reason:
        _Watch.message = reason
    return True


def _auto(scene):
    return scene is not None and getattr(scene, "biomechanics_play_auto_restart", True)


def ensure_running(scene):
    """Ask for a running solver; the watchdog timer starts it on its next tick (never from draw)."""
    _Watch.want = True


def _restart(scene, why):
    now = time.monotonic()
    while _Watch.restarts and now - _Watch.restarts[0] > RESTART_WINDOW:
        _Watch.restarts.popleft()
    if len(_Watch.restarts) >= MAX_RESTARTS:
        _Watch.want = False
        _Watch.message = f"Solver {why} {MAX_RESTARTS} times in a minute; auto-restart paused. Press Restart."
        return
    _Watch.restarts.append(now)
    _start(scene, f"Solver {why}; restarted ({len(_Watch.restarts)} of {MAX_RESTARTS} this minute)")


def _check_heartbeat(now):
    try:
        heartbeat = int(ct_rig.link().state.header[H_HEARTBEAT])
    except Exception:
        return
    if heartbeat != _Watch.last_heartbeat:
        _Watch.last_heartbeat = heartbeat
        _Watch.last_change = now
        _Watch.stalled = False
        return
    limit = STALL_SECONDS if heartbeat > 0 else STARTUP_GRACE_SECONDS
    if now - _Watch.last_change > limit:
        _Watch.stalled = True


def _watchdog():
    try:
        now = time.monotonic()
        play_windows = _windows_in(PLAY)
        entered = bool(play_windows) and not _Watch.play_visible
        _Watch.play_visible = bool(play_windows)
        scene = play_windows[0].scene if play_windows else bpy.context.scene
        if entered and _auto(scene):
            _Watch.want = True
        current = ct_rig.link()
        mine = current is not None and current is _Watch.owned
        if current is not None:
            if mine:
                _check_heartbeat(now)
            else:
                _Watch.stalled = False  # started elsewhere (Lab button, another tool): watch, never touch
                _Watch.want = False  # and if it stops later, leave it stopped
            if mine and _Watch.stalled and _Watch.play_visible and _Watch.want and _auto(scene):
                _restart(scene, "stalled (no heartbeat for 3 s)")
        elif _Watch.play_visible and _Watch.want and scene is not None and ct_rig.is_ct_scene(scene):
            ended = ct_rig.last_exit()
            if _Watch.owned is None:
                _start(scene, "")  # first start from Play
            elif ended is not None and _auto(scene):
                _restart(scene, f"exited ({ended['text']})")  # play_lab's own worker crashed
            else:
                # stopped on purpose (Stop button, another tool) or auto-restart off: leave it stopped
                _Watch.owned = None
                _Watch.want = False
        _Watch.tick += 1
        for window in play_windows + (_windows_in(LAB) if _Watch.tick % 2 == 0 else []):
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception as error:  # a timer that raises is dropped by Blender; keep watching
        print(f"Biomechanics Play watchdog: {error}")
    return WATCHDOG_SECONDS


# ---------------------------------------------------------------------------
# Modes


def _apply_mode(scene, _context=None):
    mode = scene.biomechanics_play_mode
    if mode in ("POSE", "CONTRACT"):
        ensure_running(scene)
    scene.biomechanics_ct_move_bones = mode == "POSE"


# ---------------------------------------------------------------------------
# Training progress (file read only)


_training = {"read": 0.0, "value": None}


def _training_files(scene):
    try:
        directory = ct_rig.cache_directory(scene)
    except Exception:
        return []
    return [os.path.join(directory, bundle, LIVE_FILE) for bundle in (ct_rig.PREDICTOR_BUNDLE, ct_rig.LIMITS_BUNDLE)]


def training_progress(scene):
    """Newest training_live.json, summarised; re-read at most every 2 s."""
    now = time.monotonic()
    if now - _training["read"] < TRAINING_READ_SECONDS:
        return _training["value"]
    _training["read"] = now
    newest = None
    for path in _training_files(scene):
        try:
            with open(path, encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, ValueError):
            continue
        if newest is None or state.get("updated", 0) > newest[1].get("updated", 0):
            newest = (path, state)
    _training["value"] = None if newest is None else _summarise(*newest)
    return _training["value"]


def _summarise(path, state):
    stage = state.get("stage", "?")
    tool = state.get("tool", "joint_limits" if "pair_total" in state else "training")
    started = state.get("started") or 0.0
    updated = state.get("updated") or started
    elapsed = max(0.0, updated - started)
    done = total = None
    loss = ""
    epochs = state.get("epochs") or []
    if stage == "collect":
        total = state.get("chunks_total")
        done = state.get("chunks_done")
        new = len(state.get("chunks") or [])
        rate = elapsed / new if new else None
        unit = "chunks"
    elif stage in ("fit", "train", "done") and epochs:
        last = epochs[-1]
        done = int(last[0])
        total = state.get("total_epochs") or state.get("epochs_total")
        rate = elapsed / done if done else None
        unit = "epochs"
        if len(last) >= 4:
            loss = f"loss {last[1]:.4f}, holdout {last[2]:.3f} mm / {last[3]:.3f} deg"
        elif len(last) >= 3:
            loss = f"loss {last[1]:.4f}, holdout {last[2]:.3f} mm"
    else:
        rate = None
        unit = ""
    if "pair_total" in state and state.get("pair_index") is not None:
        unit = f"{unit} (pair {int(state['pair_index']) + 1} of {state['pair_total']})"
    eta = None
    if rate and total and done is not None and stage != "done":
        eta = rate * max(0, total - done)
    log = os.path.join(os.path.dirname(path), "training.log")
    return {
        "tool": tool,
        "stage": stage,
        "done": done,
        "total": total,
        "unit": unit,
        "loss": loss,
        "eta": eta,
        "age": time.time() - updated,
        "path": path,
        "log": log if os.path.exists(log) else path,
    }


def _duration(seconds):
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60} min"
    if seconds >= 60:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds} s"


# ---------------------------------------------------------------------------
# Operators


class BIOMECHANICS_OT_setup_workspaces(bpy.types.Operator):
    """Make the Play and Lab workspaces, each a copy of the current layout"""

    bl_idname = "biomechanics.setup_workspaces"
    bl_label = "Set Up Play / Lab Workspaces"

    def execute(self, context):
        if context.window is None:
            self.report({"ERROR"}, "Needs a window (not available in background mode)")
            return {"CANCELLED"}
        made = []
        for name in (PLAY, LAB):
            if name in bpy.data.workspaces:
                continue
            before = set(bpy.data.workspaces.keys())
            bpy.ops.workspace.duplicate()
            new = [ws for ws in bpy.data.workspaces if ws.name not in before]
            if not new:
                self.report({"ERROR"}, f"Could not duplicate the workspace for {name}")
                return {"CANCELLED"}
            new[0].name = name
            made.append(name)
        window = context.window

        def switch():  # switch on a later tick, not inside the duplicate's own update
            try:
                if PLAY in bpy.data.workspaces:
                    window.workspace = bpy.data.workspaces[PLAY]
            except (ReferenceError, RuntimeError):
                pass
            return None

        bpy.app.timers.register(switch, first_interval=0.2)
        self.report({"INFO"}, f"Made {', '.join(made)}" if made else "Play and Lab already exist; switched to Play")
        return {"FINISHED"}


class BIOMECHANICS_OT_play_restart_solver(bpy.types.Operator):
    """Start the solver again (clears the restart limit)"""

    bl_idname = "biomechanics.play_restart_solver"
    bl_label = "Restart"

    @classmethod
    def poll(cls, context):
        return ct_rig.is_ct_scene(context.scene)

    def execute(self, context):
        _Watch.restarts.clear()
        _Watch.want = True
        if not _start(context.scene, ""):
            self.report({"ERROR"}, _Watch.message)
            return {"CANCELLED"}
        _Watch.message = ""
        return {"FINISHED"}


class BIOMECHANICS_OT_play_reset_pose(bpy.types.Operator):
    """Put the skeleton back at its neutral pose and restart the solver from there"""

    bl_idname = "biomechanics.play_reset_pose"
    bl_label = "Reset Pose"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return ct_rig.is_ct_scene(context.scene)

    def execute(self, context):
        was_running = ct_rig.solver_running() or _Watch.want
        if ct_rig.solver_running():
            ct_rig.stop_solver(restore=False)
        moved = ct_rig.reset_to_neutral()
        if was_running:
            _start(context.scene, "")
        self.report({"INFO"}, f"Reset {moved} objects to neutral")
        return {"FINISHED"}


class BIOMECHANICS_OT_open_training_log(bpy.types.Operator):
    """Open the training progress file"""

    bl_idname = "biomechanics.open_training_log"
    bl_label = "Open Log"

    path: bpy.props.StringProperty(options={"HIDDEN"})  # type: ignore[valid-type]

    def execute(self, _context):
        if not os.path.exists(self.path):
            self.report({"ERROR"}, f"Not found: {self.path}")
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=self.path)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Panels


STATE_LOOK = {
    "running": ("Solver running", "STRIP_COLOR_04"),
    "starting": ("Solver starting...", "STRIP_COLOR_03"),
    "stalled": ("Solver stalled", "STRIP_COLOR_01"),
    "stopped": ("Solver stopped", "STRIP_COLOR_01"),
}


class BIOMECHANICS_PT_play_panel(bpy.types.Panel):
    bl_label = "Play"
    bl_idname = "BIOMECHANICS_PT_play_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Play"

    @classmethod
    def poll(cls, context):
        return in_workspace(context, PLAY)

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        if not ct_rig.is_ct_scene(scene):
            layout.label(text="Open the CT rig scene to play", icon="INFO")
            layout.operator(BIOMECHANICS_OT_setup_workspaces.bl_idname, icon="WORKSPACE")
            return
        state = solver_state()
        text, icon = STATE_LOOK[state]
        box = layout.box()
        row = box.row(align=True)
        row.scale_y = 1.6
        row.alert = state in ("stalled", "stopped")
        row.label(text=text, icon=icon)
        if state != "running":
            row.operator(BIOMECHANICS_OT_play_restart_solver.bl_idname, icon="FILE_REFRESH")
        if state == "stopped" and ct_rig.last_exit() is not None:
            box.label(text=ct_rig.last_exit()["text"], icon="ERROR")
        if _Watch.message:
            box.label(text=_Watch.message, icon="INFO")
        box.prop(scene, "biomechanics_play_auto_restart")

        row = layout.row(align=True)
        row.scale_y = 2.2
        row.prop(scene, "biomechanics_play_mode", expand=True)
        try:
            from . import ct_poses

            ct_poses.draw_poses(layout, context)  # draws its own "Poses" box
            from . import ct_rib_handles

            ct_rib_handles.draw_rib_tools(layout, context)
        except Exception as error:
            layout.label(text=f"Poses unavailable: {error}", icon="ERROR")
        row = layout.row()
        row.scale_y = 1.4
        row.operator(BIOMECHANICS_OT_play_reset_pose.bl_idname, icon="LOOP_BACK")


class BIOMECHANICS_PT_lab_training_panel(bpy.types.Panel):
    bl_label = "Training progress"
    bl_idname = "BIOMECHANICS_PT_lab_training_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Lab"

    @classmethod
    def poll(cls, context):
        return in_workspace(context, LAB)

    def draw(self, context):
        layout = self.layout
        if not split_exists():
            layout.operator(BIOMECHANICS_OT_setup_workspaces.bl_idname, icon="WORKSPACE")
        info = training_progress(context.scene)
        if info is None:
            layout.label(text="No training_live.json found", icon="INFO")
            return
        column = layout.column(align=True)
        stale = info["age"] > 30 and info["stage"] != "done"
        column.label(text=f"{info['tool']}: {info['stage']}" + (" (no update for " + _duration(info["age"]) + ")" if stale else ""), icon="TIME")
        if info["total"]:
            percent = 100.0 * (info["done"] or 0) / info["total"]
            column.label(text=f"{info['done']} of {info['total']} {info['unit']} ({percent:.0f}%)", icon="DOT")
        if info["loss"]:
            column.label(text=info["loss"], icon="DOT")
        if info["eta"] is not None:
            column.label(text=f"ETA {_duration(info['eta'])}", icon="DOT")
        column.label(text=info["log"], icon="FILE")
        layout.operator(BIOMECHANICS_OT_open_training_log.bl_idname, icon="TEXT").path = info["log"]


# ---------------------------------------------------------------------------
# Viewport hint bar


_draw_handle = None


MAX_HELD_SHOWN = 3


def _short(name):
    return name.replace("_left", " L").replace("_right", " R").replace("_", " ")


def contract_lines():
    """Hover and held-muscle lines for Contract mode. Reads ct_contract's cached state only
    (hovered_muscle / held_activations); never picks, which costs ~40 ms."""
    try:
        from . import ct_contract

        hovered = ct_contract.hovered_muscle()
        held = ct_contract.held_activations()
    except Exception:
        return []
    lines = []
    active = sorted(((value, muscle) for muscle, value in held.items() if value > 0.0), reverse=True)
    if active:
        shown = ", ".join(f"{_short(muscle)} {value:.2f}" for value, muscle in active[:MAX_HELD_SHOWN])
        extra = len(active) - MAX_HELD_SHOWN
        lines.append("Held: " + shown + (f"  +{extra} more" if extra > 0 else ""))
    if hovered:
        lines.append(f"Hover: {_short(hovered)}   hold LMB to contract  |  hold RMB to relax, quick RMB releases")
    return lines


def _draw_hint_bar():
    context = bpy.context
    workspace = getattr(context, "workspace", None)
    if workspace is None or workspace.name != PLAY:
        return
    scene = context.scene
    if scene is None or not hasattr(scene, "biomechanics_play_mode"):
        return
    region = context.region
    if region is None:
        return
    scale = context.preferences.system.ui_scale
    lines = [MODE_HINTS.get(scene.biomechanics_play_mode, "")]
    if scene.biomechanics_play_mode == "CONTRACT":
        lines += contract_lines()[::-1]  # drawn bottom-up: mode line, then Hover, then Held on top
    line_height = int(20 * scale)
    height = int(8 * scale) + line_height * len(lines)
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "TRI_FAN", {"pos": ((0, 0), (region.width, 0), (region.width, height), (0, height))})
    gpu.state.blend_set("ALPHA")
    shader.bind()
    shader.uniform_float("color", (0.0, 0.0, 0.0, 0.55))
    batch.draw(shader)
    gpu.state.blend_set("NONE")

    font = 0
    blf.size(font, 13 * scale)
    y = int(9 * scale)
    for index, line in enumerate(lines):
        if index == 0:
            blf.color(font, 1.0, 1.0, 1.0, 1.0)
        elif line.startswith("Hover"):
            blf.color(font, 1.0, 0.65, 0.2, 1.0)  # orange, like the hover highlight
        else:
            blf.color(font, 1.0, 0.45, 0.4, 1.0)  # red, like held strings
        blf.position(font, int(12 * scale), y + index * line_height, 0)
        blf.draw(font, line)

    state = solver_state()
    text, _icon = STATE_LOOK[state]
    color = {"running": (0.45, 0.9, 0.45), "starting": (1.0, 0.85, 0.3)}.get(state, (1.0, 0.4, 0.4))
    width, _ = blf.dimensions(font, text)
    blf.color(font, *color, 1.0)
    blf.position(font, int(region.width - width - 12 * scale), y, 0)
    blf.draw(font, text)


# ---------------------------------------------------------------------------
# Registration


CLASSES = (
    BIOMECHANICS_OT_setup_workspaces,
    BIOMECHANICS_OT_play_restart_solver,
    BIOMECHANICS_OT_play_reset_pose,
    BIOMECHANICS_OT_open_training_log,
    BIOMECHANICS_PT_play_panel,
    BIOMECHANICS_PT_lab_training_panel,
)


_HANDLES_KEY = "biomechanics_play_lab_handles"


def _window_menu(self, _context):
    """Window menu entry (F3 searches menu entries, so this also makes it findable there)."""
    self.layout.separator()
    self.layout.operator(BIOMECHANICS_OT_setup_workspaces.bl_idname, icon="WORKSPACE")


def _remove_stale_handles():
    """A reload that skipped unregister leaves the old module's timer and draw handler behind."""
    stale = bpy.app.driver_namespace.pop(_HANDLES_KEY, None)
    if not stale:
        return
    timer, draw, menu = stale
    try:
        bpy.types.TOPBAR_MT_window.remove(menu)
    except Exception:
        pass
    try:
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    except Exception:
        pass
    try:
        bpy.types.SpaceView3D.draw_handler_remove(draw, "WINDOW")
    except Exception:
        pass


def register():
    global _draw_handle
    _remove_stale_handles()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.biomechanics_play_mode = bpy.props.EnumProperty(
        name="Mode",
        items=(
            ("POSE", "Pose", "Grab a bone with G / R; the skeleton follows (Move Bones)", "VIEW_PAN", 0),
            ("CONTRACT", "Contract", "Hold the left mouse on a muscle string to contract it", "FORCE_FORCE", 1),
            ("VIEW", "View", "Look around; nothing is moved", "HIDE_OFF", 2),
        ),
        default="VIEW",
        update=_apply_mode,
    )
    bpy.types.Scene.biomechanics_play_auto_restart = bpy.props.BoolProperty(
        name="Auto-restart",
        description="Restart the solver Play started when it stalls or crashes (at most 3 times a minute)",
        default=True,
    )
    _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_hint_bar, (), "WINDOW", "POST_PIXEL")
    if not bpy.app.timers.is_registered(_watchdog):
        bpy.app.timers.register(_watchdog, first_interval=WATCHDOG_SECONDS, persistent=True)
    bpy.types.TOPBAR_MT_window.append(_window_menu)
    bpy.app.driver_namespace[_HANDLES_KEY] = (_watchdog, _draw_handle, _window_menu)


def unregister():
    global _draw_handle
    if bpy.app.timers.is_registered(_watchdog):
        bpy.app.timers.unregister(_watchdog)
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
    bpy.app.driver_namespace.pop(_HANDLES_KEY, None)
    try:
        bpy.types.TOPBAR_MT_window.remove(_window_menu)
    except Exception:
        pass
    _Watch.want = False
    _Watch.owned = None
    _Watch.play_visible = False
    for name in ("biomechanics_play_mode", "biomechanics_play_auto_restart"):
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
