# SWOL: Simple WEEE Object Library

A library of waste electrical and electronic equipment (WEEE) objects for
robot simulation, made for e-waste bin picking in
[Drake](https://drake.mit.edu). Every object is a URDF with a detailed visual
mesh (labels, ports, buttons, screws, …) and simple box and cylinder collision geometry with
hydroelastic contact, so it simulates fast and grasps reliably.

All objects are generated procedurally by a Python script, so they can be
changed, rescaled or extended without a CAD tool.

![All SWOL objects](pictures/all_objects.png)

> **Built with AI.** This library was created with AI assistance: the object
> builders, the mesh toolkit, the URDFs and this README were written by an AI
> coding assistant (Claude, by Anthropic), directed and reviewed by the author.
> Dimensions and masses are realistic estimates, not measurements of specific
> products.
>
> **Not affiliated.** SWOL is an independent project. It is not affiliated
> with, endorsed by, or sponsored by MIT, the Drake project, or Toyota
> Research Institute (TRI).

## Objects

| Name | Object | Size [mm] | Mass [kg] | Collision shapes | Bounding radius [m] |
|---|---|---|---|---|---|
| `hdd_3_5` | 3.5" SATA hard disk drive | 147 × 101.6 × 26.1 | 0.62 | 1 box | 0.0903 |
| `hdd_2_5` | 2.5" SATA hard disk drive | 100 × 69.85 × 9.5 | 0.11 | 1 box | 0.0612 |
| `drill` | 18 V cordless drill/driver with 2 Ah battery pack | 240 × 80 × 236 | 1.45 | 2 boxes, 2 cyl. | 0.1739 |
| `tv_remote` | TV remote control | 180 × 50 × 22 | 0.11 | 1 box | 0.0941 |
| `alarm_clock` | Digital bedside alarm clock with LED display | 140 × 75 × 60 | 0.32 | 3 boxes | 0.0849 |
| `camera` | DSLR camera with 18–55 mm kit lens | 145 × 130 × 102 | 0.95 | 1 box, 1 cyl. | 0.1198 |
| `calculator` | Solar desk calculator | 145 × 80 × 14 | 0.10 | 1 box | 0.0831 |
| `phone_handset` | Cordless DECT landline handset (no base) | 158 × 50 × 28 | 0.13 | 1 box | 0.0842 |
| `laptop` | Closed 14" laptop | 323 × 224 × 18 | 1.60 | 1 box | 0.1967 |
| `ebike_battery_tube` | Slim down-tube e-bike battery, 36 V 482 Wh | 360 × 82 × 70 | 2.80 | 1 box | 0.1879 |
| `ebike_battery_frame` | Frame-mounted e-bike battery with carry handle, 36 V 500 Wh | 325 × 92 × 90 | 2.60 | 1 box | 0.1748 |
| `ebike_battery` | Rear-rack (carrier) e-bike battery, 36 V 418 Wh | 364 × 112 × 74 | 2.60 | 1 box | 0.1959 |
| `hand_mixer` | Kitchen hand mixer without beaters, 350 W | 190 × 84 × 131 | 0.95 | 4 boxes | 0.1182 |
| `router` | Wi-Fi router, two antennas folded flat on top | 220 × 143 × 43 | 0.45 | 3 boxes | 0.1316 |
| `keyboard` | 64-key (65 %) mechanical keyboard | 296 × 104 × 25 | 0.62 | 2 boxes | 0.1576 |
| `hedge_trimmer` | Handheld cordless hedge/shrub shear, short blade, no pole | 348 × 64 × 80 | 0.75 | 2 boxes | 0.1788 |
| `headset` | Over-ear wireless headset | 96 × 204 × 201 | 0.28 | 9 cyl. | 0.1571 |
| `hair_dryer` | Hair dryer, 2000 W (+ cord stub) | 210 × 72 × 186 | 0.55 | 3 cyl. | 0.1584 |
| `robot_vacuum` | Robot vacuum cleaner with lidar turret | Ø 340 × 95 | 3.00 | 2 cyl. | 0.1759 |
| `speaker` | Portable cylindrical Bluetooth speaker | 182 × 73 × 73 | 0.55 | 1 cyl. | 0.0980 |
| `mouse` | Wireless optical mouse | 115 × 62 × 38 | 0.09 | 2 boxes | 0.0680 |

A picture of every object is in [`pictures/`](pictures), e.g.
[`pictures/hand_mixer.png`](pictures/hand_mixer.png). The collision geometry is
drawn over each object in translucent red.

The bounding radius is the distance from the body origin to the farthest
point of the collision geometry. It is useful for placing objects without overlap, for
example when dropping a random pile into a bin.

## Using the objects in Drake

```python
from pydrake.all import AddMultibodyPlantSceneGraph, DiagramBuilder, Parser, RigidTransform

builder = DiagramBuilder()
plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.004)
parser = Parser(plant)
parser.SetAutoRenaming(True)           # allows loading the same object twice
hdd = parser.AddModels("SWOL/urdf/hdd_3_5.urdf")[0]
plant.SetDefaultFloatingBaseBodyPose(plant.GetBodyByName("hdd_3_5", hdd), RigidTransform([0, 0, 0.1]))
plant.Finalize()
```

Each URDF has a single link with the same name as the file. Mesh paths in the
URDFs are relative (`../meshes/<name>/...`), so the folder can be placed anywhere.

### Visual vs. collision geometry
The detailed mesh is used only for rendering (and so for simulated cameras).
Contact uses a few boxes and cylinders per object, red in the pictures. Below
is the drill, without and with its collision geometry (cylinders for the motor
and chuck, boxes for the handle and battery):

![Drill: visual mesh (left) and collision geometry (right)](pictures/collision_example.png)

Concave details are therefore solid for contact: the gap under the hand-mixer
handle and under the handle of `ebike_battery_frame`, the space between the keycaps, the
inside of the headband.

### Contact properties
All collision geometry uses the same proximity properties:

- compliant hydroelastic contact, hydroelastic modulus 1e7 Pa
- Hunt–Crossley dissipation 3 s/m
- friction μ_static 0.5, μ_dynamic 0.4 (hard plastic); Drake combines the
  coefficients of two bodies as 2·μ1·μ2 / (μ1 + μ2)

Hydroelastic contact needs a discrete `MultibodyPlant` with
`plant.set_contact_model(ContactModel.kHydroelasticWithFallback)`. Point
contact also works, but grasps are less stable.

Mass and inertia assume uniform density over the collision geometry.

## Layout

```
urdf/<name>.urdf       one URDF per object
meshes/<name>/         visual meshes: one OBJ per colour, plus OBJ/MTL/PNG per textured label
tools/gen_ewaste.py    the object builders and the URDF writer
tools/meshlib.py       small procedural-mesh toolkit (trimesh + shapely)
tools/render_pictures.py  renders pictures/ (needs Drake)
pictures/              a picture of every object, and of all objects together
```

## Regenerating or adding objects

```bash
pip install -r requirements.txt
python tools/gen_ewaste.py                  # all objects
python tools/gen_ewaste.py router keyboard  # only these
```

Each object is a builder function in `tools/gen_ewaste.py`, for example
`router()`. It is built in millimetres around its body origin from primitives
in `meshlib.py`:
- boxes and rounded boxes,
- cylinders, rings and revolved profiles,
- extruded 2D outlines,
- lofts through rounded-rectangle sections, and convex hulls,
- tubes swept along a path.

Text, labels and displays are drawn with Pillow and placed on flat textured
patches.

To add an object:
1. Write a builder that returns a `Parts` collection.
2. Add an entry to `OBJECTS` with the name, a description, the mass, the
   builder, and the collision shapes in mm: boxes as `((cx, cy, cz), (sx, sy, sz))`,
   cylinders as `("cyl", (cx, cy, cz), radius, length, axis)` with axis `"x"`,
   `"y"`, `"z"` or a roll-pitch-yaw tuple (see `arc_cylinders` for a curved
   headband made of cylinders).
3. Run the script. It writes the meshes and the URDF and prints the bounding
   radius.
4. Add the object to `ROWS` in `tools/render_pictures.py` and run
   `python tools/render_pictures.py` to update the pictures.

The labels use the Noto Sans font at
`/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf`. If it is not found, the
script falls back to Pillow's default font. Set `FONT_PATH` in
`gen_ewaste.py` to use another font.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
