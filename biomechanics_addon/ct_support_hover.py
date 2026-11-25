"""Hover readout for the lying-down support surface: the height under the mouse, by the cursor.

Any mesh object with the custom property ``support_bed_y`` (the bed's y in the scene, metres;
posterior is +y) is a support surface. While the readout is on, moving the mouse over such an
object in a 3D viewport shows the surface height above the bed there (mm), and where along and
across the body the spot is. The operator only watches mouse moves and passes every event on, so
navigation, selection and the other tools keep working; it ends when the toggle is switched off
or the module is unregistered.

Stand-alone on purpose: ``register()`` adds one operator and one window-manager toggle and can be
called on a live Blender without reloading the add-on.
"""

import blf  # pyright: ignore[reportMissingImports]
import bpy  # pyright: ignore[reportMissingImports]
from bpy_extras import view3d_utils  # pyright: ignore[reportMissingImports]

PROP = "support_bed_y"
_state = {"handler": None, "running": False, "text": None, "region": None, "xy": (0, 0)}


def _supports(context):
    return [o for o in context.view_layer.objects if o.type == "MESH" and PROP in o and o.visible_get()]


def _view_under_mouse(context, event):
    for area in context.window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        for region in area.regions:
            if region.type != "WINDOW":
                continue
            x, y = event.mouse_x - region.x, event.mouse_y - region.y
            if 0 <= x < region.width and 0 <= y < region.height:
                return area, region, (x, y)
    return None, None, None


def _probe(context, event):
    area, region, xy = _view_under_mouse(context, event)
    if region is None:
        return None, None, None
    rv3d = area.spaces.active.region_3d
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, xy)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, xy)
    if rv3d.view_perspective == "ORTHO":
        origin = origin - direction * 100.0  # an ortho ray may start inside the scene
    best = None
    for ob in _supports(context):
        inv = ob.matrix_world.inverted()
        o_local = inv @ origin
        d_local = (inv.to_3x3() @ direction).normalized()
        hit, loc, _normal, _index = ob.ray_cast(o_local, d_local)
        if not hit:
            continue
        world = ob.matrix_world @ loc
        dist = (world - origin).length
        if best is None or dist < best[0]:
            best = (dist, world, ob)
    if best is None:
        return None, region, xy
    _, world, ob = best
    height = (float(ob[PROP]) - world.y) * 1000.0
    side = "left" if world.x >= 0 else "right"
    text = [f"{height:.0f} mm above the bed", f"{abs(world.x) * 1000:.0f} mm {side} of centre, {world.z * 1000:+.0f} mm along"]
    return text, region, xy


def _draw():
    text = _state["text"]
    if not text or bpy.context.region != _state["region"]:
        return
    scale = bpy.context.preferences.system.ui_scale
    x, y = _state["xy"]
    font = 0
    blf.enable(font, blf.SHADOW)
    blf.shadow(font, 5, 0.0, 0.0, 0.0, 0.95)
    blf.color(font, 1.0, 1.0, 1.0, 1.0)
    blf.size(font, 17.0 * scale)
    blf.position(font, x + 16 * scale, y + 14 * scale, 0)
    blf.draw(font, text[0])
    blf.size(font, 11.0 * scale)
    blf.color(font, 0.85, 0.9, 1.0, 1.0)
    blf.position(font, x + 16 * scale, y - 2 * scale, 0)
    blf.draw(font, text[1])
    blf.disable(font, blf.SHADOW)


def _stop():
    if _state["handler"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_state["handler"], "WINDOW")
        _state["handler"] = None
    region = _state["region"]
    _state.update(running=False, text=None, region=None)
    try:
        if region is not None:
            region.tag_redraw()
    except ReferenceError:
        pass


class BIOMECHANICS_OT_support_hover(bpy.types.Operator):
    """Show the support surface's height above the bed under the mouse (switch the toggle off to stop)"""

    bl_idname = "biomechanics.support_hover"
    bl_label = "Support Height Under Mouse"

    def invoke(self, context, event):
        if _state["running"]:
            return {"CANCELLED"}
        _state["running"] = True
        _state["handler"] = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        try:
            if not getattr(context.window_manager, "biomechanics_support_hover", False) or not _state["running"]:
                _stop()
                return {"FINISHED"}
            if event.type == "MOUSEMOVE":
                old_region = _state["region"]
                text, region, xy = _probe(context, event)
                changed = text != _state["text"] or xy != _state["xy"]
                _state.update(text=text, region=region, xy=xy or (0, 0))
                if changed:
                    for r in (old_region, region):
                        try:
                            if r is not None:
                                r.tag_redraw()
                        except ReferenceError:
                            pass
        except Exception as error:  # never leave a broken watcher behind
            print("support hover stopped:", error)
            _stop()
            return {"FINISHED"}
        return {"PASS_THROUGH"}


def _toggle(self, context):
    if self.biomechanics_support_hover:
        if not _state["running"]:
            bpy.ops.biomechanics.support_hover("INVOKE_DEFAULT")
    else:
        _state["running"] = False  # the operator ends itself on the next event
        _state["text"] = None


def draw(layout, context):
    layout.prop(context.window_manager, "biomechanics_support_hover", toggle=True, icon="RESTRICT_SELECT_OFF")


class BIOMECHANICS_PT_support_surface(bpy.types.Panel):
    bl_label = "Support Surface"
    bl_idname = "BIOMECHANICS_PT_support_surface"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Play"

    def draw(self, context):
        draw(self.layout, context)


def register():
    bpy.utils.register_class(BIOMECHANICS_OT_support_hover)
    bpy.utils.register_class(BIOMECHANICS_PT_support_surface)
    bpy.types.WindowManager.biomechanics_support_hover = bpy.props.BoolProperty(
        name="Support Height Under Mouse", description="Show the support surface's height above the bed under the mouse", default=False, update=_toggle)


def unregister():
    _stop()
    if hasattr(bpy.types.WindowManager, "biomechanics_support_hover"):
        del bpy.types.WindowManager.biomechanics_support_hover
    for cls in (BIOMECHANICS_PT_support_surface, BIOMECHANICS_OT_support_hover):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
