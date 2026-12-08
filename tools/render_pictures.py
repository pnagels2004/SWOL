"""Render a picture of every object and one of all objects together.

    python tools/render_pictures.py            (run from the SWOL root)

Writes pictures/<name>.png (with the collision boxes and cylinders as a
translucent red overlay), pictures/all_objects.png and
pictures/collision_example.png (EXAMPLE without and with its collision
geometry), rendered with
Drake's VTK renderer (offscreen, EGL). Objects stand on the (invisible) ground in their
default orientation, on a white background.
"""

import os
import sys

import numpy as np
from PIL import Image
from pydrake.all import (
    AddMultibodyPlantSceneGraph, Box, CameraInfo, ClippingRange, Cylinder, DepthRange, DepthRenderCamera, DiagramBuilder,
    MakeRenderEngineVtk, Parser, RenderCameraCore, RenderEngineVtkParams, RgbdSensor, RigidTransform,
    RotationMatrix,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_ewaste import OBJECTS, is_cyl, shape_points, shape_pose  # noqa: E402

SHAPES = {o[0]: o[4] for o in OBJECTS}  # collision boxes and cylinders, in mm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "pictures")
BACKGROUND = np.array([1.0, 1.0, 1.0])
# group picture: rows from back to front (tall objects at the back)
ROWS = [["drill", "headset", "camera", "hair_dryer", "hand_mixer"],
        ["ebike_battery_frame", "robot_vacuum", "alarm_clock"],
        ["ebike_battery_tube", "ebike_battery_rack", "speaker"],
        ["laptop", "router", "keyboard", "hedge_trimmer"],
        ["hdd_3_5", "hdd_2_5", "calculator", "tv_remote", "phone_handset", "mouse"]]
COLLISION_RGBA = np.array([1.0, 0.25, 0.25, 0.35])  # light red, translucent
EXAMPLE = "drill"
YAW = {"headset": np.pi / 2}  # turned to face the camera in the group picture


def outline(shapes, yaw=0.0):
    """Points on the collision geometry [m], turned by ``yaw`` about z."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.vstack([shape_points(sh, 96) for sh in shapes]) @ R.T / 1000


def resting_height(shapes):
    """z of the body origin when the lowest collision point touches the floor [m]."""
    return -outline(shapes)[:, 2].min()


def look_at(target, azimuth, elevation, dist):
    target = np.asarray(target, float)
    p = target + dist * np.array([np.cos(elevation) * np.cos(azimuth),
                                  np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    z = (target - p) / np.linalg.norm(target - p)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    return RigidTransform(RotationMatrix(np.column_stack([x, np.cross(z, x), z])), p)


def render(placements, X_WC, size=(1600, 1200), fov=np.pi / 6, collision=False):
    """placements: [(name, X_W_body)] -> RGB image. With ``collision``, the
    collision shapes are drawn on top in translucent red."""
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, 0.0)
    scene_graph.AddRenderer("vtk", MakeRenderEngineVtk(
        RenderEngineVtkParams(backend="EGL", default_clear_color=BACKGROUND)))
    parser = Parser(plant)
    parser.SetAutoRenaming(True)
    for name, X in placements:
        model = parser.AddModels(os.path.join(ROOT, "urdf", f"{name}.urdf"))[0]
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(name, model), X)
        if collision:
            body = plant.GetBodyByName(name, model)
            for i, sh in enumerate(SHAPES[name]):  # 0.5 mm larger, so faces don't flicker
                c, R = shape_pose(sh)
                geom = (Cylinder((sh[2] + 0.5) / 1000, (sh[3] + 1.0) / 1000) if is_cyl(sh)
                        else Box(*((np.array(sh[1]) + 1.0) / 1000)))
                plant.RegisterVisualGeometry(body, RigidTransform(RotationMatrix(R), c / 1000), geom,
                                             f"collision_{i}", COLLISION_RGBA)
    plant.Finalize()
    core = RenderCameraCore("vtk", CameraInfo(size[0], size[1], fov), ClippingRange(0.01, 20), RigidTransform())
    sensor = builder.AddSystem(RgbdSensor(plant.GetBodyFrameIdOrThrow(plant.world_body().index()), X_WC,
                                          DepthRenderCamera(core, DepthRange(0.02, 19))))
    builder.Connect(scene_graph.get_query_output_port(), sensor.query_object_input_port())
    diagram = builder.Build()
    context = diagram.CreateDefaultContext()
    image = sensor.color_image_output_port().Eval(sensor.GetMyContextFromRoot(context))
    return crop(Image.fromarray(np.array(image.data)[:, :, :3]))


def crop(img, margin=0.06):
    """Crop to the objects plus a margin (the background is pure white)."""
    a = np.asarray(img)
    rows, cols = np.where(np.any(a < 250, axis=2))
    if rows.size == 0:
        return img
    m = int(margin * max(np.ptp(rows), np.ptp(cols)))
    return img.crop((max(cols.min() - m, 0), max(rows.min() - m, 0),
                     min(cols.max() + m + 1, a.shape[1]), min(rows.max() + m + 1, a.shape[0])))


def main():
    os.makedirs(OUT, exist_ok=True)
    # one picture per object
    for name, _, _, _, shapes in OBJECTS:
        pts = outline(shapes)
        z = resting_height(shapes)
        radius = np.linalg.norm(pts, axis=1).max()
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        X_WC = look_at((lo + hi) / 2 + [0, 0, z], np.radians(-55), np.radians(32), 4.0 * radius)
        placement = [(name, RigidTransform([0, 0, z]))]
        render(placement, X_WC, collision=True).save(os.path.join(OUT, f"{name}.png"))
        print(f"pictures/{name}.png")
        if name == EXAMPLE:  # visual and collision side by side, for the README
            a, b = render(placement, X_WC), render(placement, X_WC, collision=True)
            pair = Image.new("RGB", (a.width + b.width, max(a.height, b.height)), (255, 255, 255))
            pair.paste(a, (0, 0))
            pair.paste(b, (a.width, 0))
            pair.save(os.path.join(OUT, "collision_example.png"))
            print("pictures/collision_example.png")
    # all objects together
    objects = SHAPES
    assert sorted(objects) == sorted(n for row in ROWS for n in row), "ROWS must list every object once"
    placements, y, gap = [], 0.0, 0.05
    for row in ROWS:
        def half(n, axis):  # half extent along x (0) or y (1) of the (possibly turned) object
            return np.abs(outline(objects[n], YAW.get(n, 0.0))[:, axis]).max()
        depth = max(half(n, 1) for n in row)
        widths = [half(n, 0) for n in row]
        x = -(sum(2 * w for w in widths) + gap * (len(row) - 1)) / 2
        y -= depth
        for name, w in zip(row, widths):
            x += w
            placements.append((name, RigidTransform(RotationMatrix.MakeZRotation(YAW.get(name, 0.0)),
                                                    [x, y, resting_height(objects[name])])))
            x += w + gap
        y -= depth + gap
    X_WC = look_at([0, (y + gap) / 2, 0.0], np.radians(-90), np.radians(50), 2.3)
    render(placements, X_WC, size=(2400, 1500)).save(os.path.join(OUT, "all_objects.png"))
    print("pictures/all_objects.png")


if __name__ == "__main__":
    main()
