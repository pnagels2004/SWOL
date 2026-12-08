"""Generate detailed visual meshes + URDFs for the e-waste in the bin.

    python tools/gen_ewaste.py [names...]     (run from the SWOL root; no names = all)

Visuals are procedural meshes (OBJ per colour, a few textured labels/faces).
Collision stays a handful of boxes/cylinders per object so the contact simulation
cost is unchanged. Everything is built in millimetres, written in metres.
Body frame = origin of the coordinates used below.
"""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely import affinity
from shapely.geometry import Point, Polygon, box as sbox
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshlib import (  # noqa: E402
    hull, box, cyl, disc, ext_xy, ext_xz, ext_yz, loft_rrect, pillow_xz, quad, rbox, rev, ring,
    rrect, soften, sphere, star, tf, torus, tube, write_obj, write_textured_obj,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
URDF_DIR = os.path.join(ROOT, "urdf")
MESH_DIR = os.path.join(ROOT, "meshes")

COLORS = {
    "alu": (0.62, 0.63, 0.65, 1), "steel": (0.80, 0.81, 0.83, 1),
    "steel_dark": (0.45, 0.46, 0.48, 1), "pcb": (0.04, 0.30, 0.14, 1),
    "chip": (0.07, 0.07, 0.08, 1), "smd": (0.55, 0.45, 0.30, 1),
    "gold": (0.85, 0.66, 0.22, 1), "black": (0.05, 0.05, 0.05, 1),
    "plastic_black": (0.10, 0.10, 0.11, 1), "rubber": (0.06, 0.06, 0.06, 1),
    "teal": (0.05, 0.42, 0.50, 1), "dark_grey": (0.22, 0.22, 0.24, 1),
    "grey": (0.30, 0.30, 0.32, 1), "light_grey": (0.55, 0.56, 0.58, 1),
    "white": (0.92, 0.92, 0.90, 1), "chrome": (0.86, 0.87, 0.89, 1),
    "brass": (0.80, 0.64, 0.30, 1), "red": (0.72, 0.07, 0.07, 1),
    "red_bright": (0.85, 0.10, 0.08, 1), "green_led": (0.15, 0.85, 0.25, 1),
    "green": (0.10, 0.60, 0.20, 1), "yellow": (0.90, 0.78, 0.10, 1),
    "blue": (0.10, 0.30, 0.80, 1), "glass": (0.06, 0.08, 0.16, 1),
    "glass_clear": (0.90, 0.95, 1.00, 0.18), "ir": (0.28, 0.03, 0.03, 1),
    "body_cam": (0.12, 0.12, 0.13, 1), "orange": (0.95, 0.50, 0.10, 1),
    "calc_plate": (0.60, 0.61, 0.64, 1), "laptop_base": (0.33, 0.34, 0.37, 1), "kb_key": (0.13, 0.13, 0.15, 1), "dryer": (0.50, 0.10, 0.22, 1),
    "fabric_blue": (0.12, 0.25, 0.45, 1), "phone_body": (0.17, 0.17, 0.19, 1), "screen": (0.03, 0.04, 0.06, 1),
    "batt_body": (0.15, 0.155, 0.165, 1), "batt_cover": (0.19, 0.195, 0.205, 1),
    "batt_panel": (0.16, 0.165, 0.175, 1),
    "rack_dark": (0.13, 0.135, 0.145, 1), "gunmetal": (0.36, 0.38, 0.42, 1),
}

FONT_PATH = "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf"


def font(size, bold=True):
    try:
        f = ImageFont.truetype(FONT_PATH, size)
        f.set_variation_by_name("Bold" if bold else "Regular")
        return f
    except Exception:
        return ImageFont.load_default(size)


class Parts:
    def __init__(self):
        self.groups = {}
        self.textured = []  # (file stem, PIL image, verts, uvs, faces, normal)

    def add(self, color, *meshes):
        self.groups.setdefault(color, []).extend(meshes)

    def tex(self, stem, image, patch, normal):
        verts, uvs, faces = patch
        self.textured.append((stem, image, verts, uvs, faces, normal))


# =================================================================== textures
def weee_bin_icon(d, x, y, s, ink):
    """Crossed-out wheelie bin (WEEE symbol)."""
    d.rectangle([x + .2 * s, y + .25 * s, x + .8 * s, y + .9 * s], outline=ink, width=max(2, s // 18))
    d.rectangle([x + .12 * s, y + .15 * s, x + .88 * s, y + .25 * s], fill=ink)
    d.line([x, y, x + s, y + s], fill=ink, width=max(2, s // 14))
    d.line([x + s, y, x, y + s], fill=ink, width=max(2, s // 14))
    d.rectangle([x, y + 1.05 * s, x + s, y + 1.15 * s], fill=ink)


def barcode(d, x, y, w, h, rng):
    cx = x
    while cx < x + w:
        bw = rng.integers(1, 4) * 2
        if rng.random() < 0.55:
            d.rectangle([cx, y, cx + bw - 1, y + h], fill=(20, 20, 20))
        cx += bw


def hdd_label(w_px, h_px, cap, form, rpm, model, seed):
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (w_px, h_px), (236, 236, 232))
    d = ImageDraw.Draw(img)
    s = w_px / 1200
    ink, blue = (25, 25, 30), (20, 60, 120)
    d.rectangle([0, 0, w_px, int(150 * s)], fill=blue)
    d.ellipse([int(30 * s), int(25 * s), int(130 * s), int(125 * s)], outline=(230, 230, 230), width=int(8 * s))
    d.ellipse([int(68 * s), int(63 * s), int(92 * s), int(87 * s)], fill=(230, 230, 230))
    d.text((int(160 * s), int(30 * s)), f"{form} SATA HARD DISK DRIVE", font=font(int(54 * s)), fill=(240, 240, 240))
    d.text((int(160 * s), int(92 * s)), f"6 Gb/s  ·  {rpm} RPM", font=font(int(38 * s), False), fill=(200, 210, 230))
    d.text((int(40 * s), int(175 * s)), cap, font=font(int(170 * s)), fill=ink)
    lines = [f"MODEL: {model}", f"S/N: {''.join(rng.choice(list('ABCDEFGHJKLMNPQRSTWXYZ0123456789'), 8))}",
             f"DATE: 20{rng.integers(14, 22)}-{rng.integers(1, 13):02d}   FW: {rng.integers(10, 99)}A{rng.integers(1, 9)}",
             "+5V ⎓ 0.55A   +12V ⎓ 0.45A", "MADE IN THAILAND"]
    for i, t in enumerate(lines):
        d.text((int(560 * s), int((185 + 62 * i) * s)), t, font=font(int(40 * s), False), fill=ink)
    barcode(d, int(40 * s), int(520 * s), int(620 * s), int(150 * s), rng)
    barcode(d, int(700 * s), int(520 * s), int(450 * s), int(150 * s), rng)
    d.text((int(40 * s), int(685 * s)), "Do not cover breather hole. Handle with care: ESD sensitive device.",
           font=font(int(30 * s), False), fill=ink)
    weee_bin_icon(d, int(1010 * s), int(720 * s), int(90 * s), ink)
    d.text((int(860 * s), int(740 * s)), "CE", font=font(int(80 * s)), fill=ink)
    d.rectangle([int(40 * s), int(760 * s), int(780 * s), int(780 * s)], fill=blue)
    return img


def clock_face(px=1024):
    img = Image.new("RGB", (px, px), (245, 242, 232))
    d = ImageDraw.Draw(img)
    c, R = px / 2, px / 2
    ink = (25, 22, 20)
    for i in range(60):
        a = np.radians(i * 6)
        r0, r1 = (0.86 if i % 5 == 0 else 0.90) * R, 0.96 * R
        w = 10 if i % 5 == 0 else 4
        d.line([c + r0 * np.sin(a), c - r0 * np.cos(a), c + r1 * np.sin(a), c - r1 * np.cos(a)], fill=ink, width=w)
    d.ellipse([c - 0.97 * R, c - 0.97 * R, c + 0.97 * R, c + 0.97 * R], outline=ink, width=4)
    f = font(int(0.17 * R))
    for h in range(1, 13):
        a = np.radians(h * 30)
        x, y = c + 0.70 * R * np.sin(a), c - 0.70 * R * np.cos(a)
        d.text((x, y), str(h), font=f, fill=ink, anchor="mm")
    d.text((c, c + 0.36 * R), "ALARM", font=font(int(0.07 * R)), fill=(140, 20, 20), anchor="mm")
    d.text((c, c - 0.36 * R), "TWIN BELL", font=font(int(0.055 * R), False), fill=ink, anchor="mm")
    return img


REMOTE_CELLS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "+", "−", "OK", "rew", "play", "pause", "ff", "pwr"]


def remote_atlas(cell=128, cols=6):
    rows = int(np.ceil(len(REMOTE_CELLS) / cols))
    img = Image.new("RGB", (cell * cols, cell * rows))
    d = ImageDraw.Draw(img)
    bg = {k: tuple(int(255 * v) for v in COLORS["grey"][:3]) for k in REMOTE_CELLS}
    bg["OK"] = tuple(int(255 * v) for v in COLORS["light_grey"][:3])
    bg["pwr"] = tuple(int(255 * v) for v in COLORS["red_bright"][:3])
    uv = {}
    for i, k in enumerate(REMOTE_CELLS):
        cx0, cy0 = (i % cols) * cell, (i // cols) * cell
        d.rectangle([cx0, cy0, cx0 + cell - 1, cy0 + cell - 1], fill=bg[k])
        m, wh = cx0 + cell / 2, cy0 + cell / 2
        ink = (235, 235, 235)
        if k in ("rew", "ff", "play"):
            n = 1 if k == "play" else 2
            for j in range(n):
                ox = (j - (n - 1) / 2) * 26
                tri = [(m + ox - 18, wh - 22), (m + ox - 18, wh + 22), (m + ox + 18, wh)]
                if k == "rew":
                    tri = [(2 * m - x, y) for x, y in tri]
                d.polygon(tri, fill=ink)
        elif k == "pause":
            d.rectangle([m - 18, wh - 22, m - 6, wh + 22], fill=ink)
            d.rectangle([m + 6, wh - 22, m + 18, wh + 22], fill=ink)
        elif k == "pwr":
            d.arc([m - 28, wh - 28, m + 28, wh + 28], -60, 240, fill=ink, width=8)
            d.line([m, wh - 36, m, wh - 4], fill=ink, width=8)
        else:
            d.text((m, wh), k, font=font(70 if len(k) == 1 else 54), fill=ink, anchor="mm")
        W, H = img.size
        inset = 4
        uv[k] = ((cx0 + inset) / W, 1 - (cy0 + cell - inset) / H, (cx0 + cell - inset) / W, 1 - (cy0 + inset) / H)
    return img, uv


# =================================================================== objects
def hdd(cfg):
    P = Parts()
    L, W, H = cfg["L"], cfg["W"], cfg["H"]
    zb, zt = -H / 2, H / 2
    b0, b1, c1 = cfg["base_z"][0], cfg["base_z"][1], cfg["cover_top"]
    xr, zc_top = cfg["rear_cut_x"], cfg["rear_cut_z"]
    outline = rrect(L, W, cfg["r"])
    yl, yh = cfg["conn_y"]
    # base casting, with the connector bay at the rear left open
    P.add("alu",
          ext_xy(outline.intersection(sbox(xr, -W, L, W)), b1 - b0, b0),
          ext_xy(outline.intersection(sbox(-L, -W, xr, W)), b1 - zc_top, zc_top),
          ext_xy(outline.intersection(sbox(-L, -W, xr, yl)), zc_top - b0, b0),
          ext_xy(outline.intersection(sbox(-L, yh, xr, W)), zc_top - b0, b0))
    P.add("steel", ext_xy(rrect(L - 1.6, W - 1.6, cfg["r"] + 0.5), c1 - b1, b1))
    # top-cover Torx screws
    for x, y in cfg["screws"]:
        P.add("steel_dark", cyl(cfg["screw_r"], zt - c1, c=(x, y, (c1 + zt) / 2), sec=32))
        P.add("black", ext_xy(star(cfg["screw_r"] * 0.42, cfg["screw_r"] * 0.25, 6), 0.02, zt))
        P.groups["black"][-1] = tf(P.groups["black"][-1], (x, y, 0))
    # label
    lw, lh, lx = cfg["label"]
    img = hdd_label(1200, int(1200 * lh / lw), cfg["cap"], cfg["form"], cfg["rpm"], cfg["model"], cfg["seed"])
    P.tex("label", img, quad((lx, 0, c1 + 0.03), (1, 0, 0), (0, 1, 0), lw, lh), (0, 0, 1))
    # side mounting holes
    for x in cfg["side_holes_x"]:
        for s in (-1, 1):
            P.add("black", cyl(cfg["hole_r"], 0.6, "y", (x, s * (W / 2 - 0.2), cfg["hole_z"]), sec=32))
    # PCB with components on the underside
    px0, px1 = cfg["pcb_x"]
    p_top, p_th = b0, cfg["pcb_th"]
    P.add("pcb", ext_xy(rrect(px1 - px0, W - 6, 1.5, (px0 + px1) / 2, 0), p_th, p_top - p_th))
    z_chip = p_top - p_th
    for (x, y, sx, sy) in cfg["chips"]:
        th = (z_chip - zb) * 0.9
        P.add("chip", box((sx, sy, th), (x, y, z_chip - th / 2)))
    rng = np.random.default_rng(cfg["seed"])
    for _ in range(cfg["n_smd"]):
        x, y = rng.uniform(px0 + 4, px1 - 4), rng.uniform(-W / 2 + 6, W / 2 - 6)
        sx, sy = (2.0, 1.2) if rng.random() < .5 else (1.2, 2.0)
        P.add("smd" if rng.random() < .6 else "chip", box((sx * cfg["smd_s"], sy * cfg["smd_s"], 0.5 * cfg["smd_s"]),
                                                          (x, y, z_chip - 0.25 * cfg["smd_s"])))
    for x, y in cfg["pcb_screws"]:
        P.add("steel", cyl(1.8 * cfg["smd_s"], 0.4, c=(x, y, z_chip - 0.2), sec=24))
    if "motor" in cfg:
        x, y, r = cfg["motor"]
        P.add("steel_dark", cyl(r, 0.5, c=(x, y, b0 - 0.25)), ring(r + 1.5, r + 3, 0.3, c=(x, y, b0 - 0.15)))
    # SATA connectors (shell, blade, gold contacts) + jumper pins
    cz0, cz1 = cfg["conn_z"]
    depth = 7.0
    xb = -L / 2 - 0.4
    for yc, width, n_pins in cfg["connectors"]:
        wall = 0.7
        xc = xb + depth / 2
        P.add("plastic_black",
              box((depth, width, wall), (xc, yc, cz1 - wall / 2)),
              box((depth, width, wall), (xc, yc, cz0 + wall / 2)),
              box((depth, wall, cz1 - cz0), (xc, yc - width / 2 + wall / 2, (cz0 + cz1) / 2)),
              box((depth, wall, cz1 - cz0), (xc, yc + width / 2 - wall / 2, (cz0 + cz1) / 2)),
              box((1.0, width, cz1 - cz0), (xb + depth - 0.5, yc, (cz0 + cz1) / 2)))
        bz = (cz0 + cz1) / 2 - 0.3
        P.add("dark_grey", box((depth - 1.2, width - 2.6, 1.2), (xc + 0.6, yc, bz)))
        pitch = 1.27
        for i in range(n_pins):
            y = yc + (i - (n_pins - 1) / 2) * pitch
            P.add("gold", box((depth - 2.0, 0.6, 0.1), (xc + 1.0, y, bz + 0.65)))
    if cfg.get("jumper"):
        jy, jz = cfg["jumper"]
        P.add("plastic_black", box((3, 9, 4), (xb + 5.5, jy, jz)))
        for i in range(4):
            for k in (-1, 1):
                P.add("gold", box((4.5, 0.64, 0.64), (xb + 2.3, jy + (i - 1.5) * 2.0, jz + k * 1.0)))
    return P


HDD35 = dict(
    L=147, W=101.6, H=26.1, r=3, base_z=(-10.5, 12.3), cover_top=12.9,
    rear_cut_x=-64, rear_cut_z=-5.0, conn_y=(-30, 40), conn_z=(-12.2, -5.8),
    screws=[(sx * 67.5, sy * 45.5) for sx in (-1, 1) for sy in (-1, 1)] + [(-2, 46.0), (-2, -46.0)],
    screw_r=2.3, label=(118, 84, -3), cap="2TB", form='3.5"', rpm=7200, model="HD2000S-7K", seed=3,
    side_holes_x=(45.0, 13.5, -28.1), hole_r=1.7, hole_z=-13.05 + 6.35,
    pcb_x=(-70, 48), pcb_th=1.6,
    chips=[(-20, 10, 14, 14), (5, -18, 10, 8), (28, 22, 9, 9), (-42, -22, 6, 5), (-48, 26, 5, 4)],
    n_smd=60, smd_s=1.0, pcb_screws=[(-66, 44), (-66, -44), (44, 44), (44, -44)],
    connectors=[(-22, 12.0, 7), (6, 22.9, 15)], jumper=(32, -9.0),
)

HDD25 = dict(
    L=100, W=69.85, H=9.5, r=2.5, base_z=(-3.85, 4.15), cover_top=4.55,
    rear_cut_x=-43.5, rear_cut_z=-0.6, conn_y=(-27.5, 14.5), conn_z=(-4.6, -0.8),
    screws=[(sx * 47, sy * 31.6) for sx in (-1, 1) for sy in (-1, 1)] + [(-12, 31.8), (-12, -31.8)],
    screw_r=1.8, label=(76, 56, 4), cap="1TB", form='2.5"', rpm=5400, model="HM1000L-5K", seed=7,
    side_holes_x=(36.0, -40.6), hole_r=1.4, hole_z=-1.75,
    pcb_x=(-49, 12), pcb_th=0.6,
    chips=[(-25, 8, 12, 12), (-5, -20, 8, 10), (0, 20, 6, 6), (-38, -20, 5, 5)],
    n_smd=35, smd_s=0.8, pcb_screws=[(-46, 30), (-46, -30), (9, 30), (9, -30)],
    connectors=[(-21, 11.6, 7), (-2.35, 22.5, 15)], jumper=None, motor=(25, 0, 11),
)


def drill():
    P = Parts()
    zc = 75.0  # motor / chuck axis height
    # motor housing (teal), gearbox (dark grey), clutch collar, chuck
    P.add("teal", rev([(0, -95), (14, -95), (22, -93.5), (27, -91), (30, -87), (31, -82),
                       (31, -40), (30.6, 0), (30.2, 30), (0, 30)], "x", (0, 0, zc)))
    P.add("dark_grey", rev([(0, 28), (29.7, 28), (29.5, 32), (28.6, 80), (0, 80)], "x", (0, 0, zc)))
    P.add("dark_grey", tf(ext_xy(star(27.6, 26.3, 30), 14, -7), (0, 0, 0), (0, np.pi / 2, 0)))
    P.groups["dark_grey"][-1] = tf(P.groups["dark_grey"][-1], (88, 0, zc))
    P.add("white", box((3, 2, 0.6), (82, 0, zc + 28.9)))
    P.add("dark_grey", rbox((14, 9, 6), 2, (50, 0, zc + 28.2)))
    P.add("plastic_black", rev([(0, 95), (21, 95), (21, 101), (20.6, 122), (17, 134), (12, 141), (6, 144), (0, 144)],
                               "x", (0, 0, zc)))
    P.add("plastic_black", tf(ext_xy(star(21.9, 20.7, 40), 18, -9), (0, 0, 0), (0, np.pi / 2, 0)))
    P.groups["plastic_black"][-1] = tf(P.groups["plastic_black"][-1], (112, 0, zc))
    P.add("chrome", rev([(5.5, 140), (12.6, 140), (9.2, 145.5), (5.5, 145.5), (5.5, 140)], "x", (0, 0, zc)))
    # screwdriver bit: 1/4" hex shank, shaft, Phillips tip
    hexa = Polygon([(3.67 * np.cos(a), 3.67 * np.sin(a)) for a in np.arange(6) * np.pi / 3])
    P.add("steel", tf(ext_xy(hexa, 12, -6), (144, 0, zc), (0, np.pi / 2, 0)),
          cyl(2.3, 9, "x", (154.5, 0, zc), 32),
          rev([(0, 158), (2.3, 158), (2.3, 159), (0.7, 165), (0, 165.4)], "x", (0, 0, zc), 32))
    P.add("black", box((5, 0.5, 4.4), (163, 0, zc)), box((5, 4.4, 0.5), (163, 0, zc)))
    # handle (slanted pistol grip) with rubber over-mould on the back and sides
    cx = lambda z: -18 - 10 * (50 - z) / 125  # noqa: E731
    P.add("teal", loft_rrect([(cx(50), 0, 50, 46, 38, 13), (cx(-72), 0, -72, 48, 38, 13)]))
    P.add("rubber", loft_rrect([(cx(22) - 10, 0, 22, 30, 40.5, 12), (cx(-62) - 10, 0, -62, 32, 40.5, 12)]))
    trig = soften(Polygon([(1, 38), (12, 38), (16, 33), (13.5, 24), (15, 14), (11, 8), (1, 8)]), 2)
    P.add("dark_grey", ext_xz(trig, 15))
    P.add("dark_grey", cyl(4.2, 46, "y", (-4, 0, 40.5)))
    # foot + battery pack
    P.add("teal", rbox((108, 76, 16), 5, (-21, 0, -76)))
    P.add("white", cyl(4, 1, "x", (33.3, 0, -76), 32))
    P.add("plastic_black", rbox((112, 80, 46), 6, (-21, 0, -107)))
    P.add("teal", rbox((112.6, 80.6, 9), 4, (-21, 0, -88.5)))
    P.add("teal", rbox((4, 22, 8), 1.5, (35.4, 0, -98)))
    for i, y in enumerate((-8, -3, 2)):
        P.add("green_led", box((0.8, 3.5, 2), (-77.2, y, -101)))
    P.add("grey", rbox((2.2, 7, 4), 1, (-77.3, 10, -101)))
    for z in (-112, -118, -124):
        P.add("black", box((70, 0.8, 1.2), (-21, 40.2, z)), box((70, 0.8, 1.2), (-21, -40.2, z)))
    # motor vents and clam-shell screws
    for x in (-80, -75, -70, -65, -60):
        for s in (-1, 1):
            P.add("black", box((2.5, 1.2, 16), (x, s * 30.6, zc)))
    for s in (-1, 1):
        P.add("black", cyl(2.2, 0.8, "y", (-40, s * 30.9, zc), 24),
              cyl(2.2, 0.8, "y", (10, s * 30.5, zc), 24),
              cyl(2.2, 0.8, "y", (cx(-5) + 14, s * 19.2, -5), 24),
              cyl(2.2, 0.8, "y", (cx(-45) + 14, s * 19.2, -45), 24),
              cyl(2.2, 0.8, "y", (5, s * 38.2, -76), 24),
              cyl(2.2, 0.8, "y", (-50, s * 38.2, -76), 24))
    return P


def tv_remote():
    P = Parts()
    P.add("plastic_black", loft_rrect([
        (0, 0, -11, 172, 42, 10), (0, 0, -8.5, 178, 48, 13), (0, 0, -5, 180, 50, 14),
        (0, 0, 6, 180, 50, 14), (0, 0, 8.2, 177.5, 47.5, 12.8), (0, 0, 9, 174, 44, 11)]))
    atlas, uv = remote_atlas()
    patches = []

    def glyph(key, x, y, su, sv, ztop):
        patches.append(quad((x, y, ztop + 0.03), (0, -1, 0), (1, 0, 0), su, sv, uv[key]))

    # power + input
    P.add("red_bright", cyl(4, 2, c=(78, 14, 9.9), sec=48))
    glyph("pwr", 78, 14, 5.2, 5.2, 10.9)
    P.add("grey", rbox((6, 9, 2.6), 1, (78, -14, 9.6)))
    # number pad
    keys = [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"], [None, "0", None]]
    for r, x in enumerate((60, 49, 38, 27)):
        for c, y in enumerate((13, 0, -13)):
            if keys[r][c] is None:
                P.add("grey", rbox((6, 8, 2.4), 1, (x, y, 9.5)))
                continue
            P.add("grey", rbox((7.5, 10, 2.6), 1.2, (x, y, 9.6)))
            glyph(keys[r][c], x, y, 7.6, 5.1, 10.9)
    # navigation ring + OK + surrounding keys
    P.add("grey", ring(9.6, 17, 1.8, c=(-2, 0, 9.8)))
    for k in range(4):
        a = k * np.pi / 2
        tri = Polygon([(0, 2.2), (-1.8, -1), (1.8, -1)])
        tri = affinity.rotate(tri, np.degrees(a), origin=(0, 0))
        P.add("white", tf(ext_xy(tri, 0.08, 10.7), (-2 + 13.3 * np.cos(a + np.pi / 2), 13.3 * np.sin(a + np.pi / 2), 0)))
        P.groups["white"][-1] = tf(ext_xy(affinity.rotate(Polygon([(0, 2.2), (-1.8, -1), (1.8, -1)]),
                                                         np.degrees(a) - 90, origin=(0, 0)), 0.08, 10.7),
                                   (-2 + 13.3 * np.cos(a), 13.3 * np.sin(a), 0))
    P.add("light_grey", cyl(8, 2.2, c=(-2, 0, 9.9), sec=64))
    glyph("OK", -2, 0, 8, 5, 11.0)
    for x, y in ((12, 17), (12, -17), (-16, 17), (-16, -17)):
        P.add("grey", cyl(3.4, 2, c=(x, y, 9.8), sec=32))
    # volume / channel rockers + mute
    for y in (14, -14):
        P.add("grey", rbox((22, 9, 2.6), 2, (-40, y, 9.6)))
        glyph("+", -33.5, y, 5, 5, 10.9)
        glyph("−", -46.5, y, 5, 5, 10.9)
    P.add("grey", cyl(3.5, 2, c=(-40, 0, 9.8), sec=32))
    # colour keys and media keys
    for y, col in zip((16.5, 5.5, -5.5, -16.5), ("red_bright", "green", "yellow", "blue")):
        P.add(col, rbox((5, 8, 2.2), 1, (-60, y, 9.5)))
    for y, key in zip((16.5, 5.5, -5.5, -16.5), ("rew", "play", "pause", "ff")):
        P.add("grey", rbox((6, 8, 2.4), 1.2, (-71, y, 9.6)))
        glyph(key, -71, y, 5.6, 3.6, 10.8)
    # IR window, battery door seam
    P.add("ir", rbox((4, 22, 8), 1.5, (88.4, 0, 0.5)))
    for (sx, sy, x, y) in ((54, 0.6, -51, 16), (54, 0.6, -51, -16), (0.6, 32, -78, 0), (0.6, 32, -24, 0)):
        P.add("black", box((sx, sy, 0.15), (x, y, -11.05)))
    P.add("dark_grey", rbox((4, 10, 1.2), 0.5, (-28, 0, -11.2)))
    v, u, f = [], [], []
    for pv, pu, pf in patches:
        f += [(a + len(v), b + len(v), c + len(v)) for a, b, c in pf]
        v += list(pv)
        u += list(pu)
    P.tex("keys", atlas, (v, u, f), (0, 0, 1))
    return P


def seven_seg_display(w_px=1200, h_px=420, text="7:30"):
    """Red LED 7-segment clock display with dim unlit segments."""
    img = Image.new("RGB", (w_px, h_px), (18, 6, 6))
    d = ImageDraw.Draw(img)
    on, off = (255, 45, 30), (48, 14, 12)
    segs = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
            "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcfgd", " ": ""}

    def digit(ch, x0, y0, w, h, t):
        sl = 0.10 * w  # italic slant
        def P(x, y):  # (x, y) in digit coords, y down
            return (x0 + x + sl * (1 - y / h), y0 + y)
        hs = {"a": (0, 0), "g": (0, h / 2 - t / 2), "d": (0, h - t)}
        vs = {"f": (0, 0), "b": (w - t, 0), "e": (0, h / 2), "c": (w - t, h / 2)}
        for name in "abcdefg":
            col = on if name in segs[ch] else off
            if name in hs:
                x, y = hs[name]
                pts = [(x + t * .6, y + t / 2), (x + t, y), (x + w - t, y), (x + w - t * .6, y + t / 2),
                       (x + w - t, y + t), (x + t, y + t)]
            else:
                x, y = vs[name]
                hh = h / 2
                pts = [(x + t / 2, y + t * .6), (x + t, y + t), (x + t, y + hh - t), (x + t / 2, y + hh - t * .6),
                       (x, y + hh - t), (x, y + t)]
            d.polygon([P(px, py) for px, py in pts], fill=col)

    hh, mm = text.split(":")
    chars = hh.rjust(2) + mm
    w, h, t = 200, 300, 34
    xs = [90, 330, 650, 890]
    for ch, x in zip(chars, xs):
        digit(ch, x, 60, w, h, t)
    for y in (150, 270):
        d.ellipse([575, y, 610, y + 35], fill=on)
    # indicators: PM dot and alarm-on dot with printed labels
    d.ellipse([30, 70, 58, 98], fill=off)
    d.text((44, 120), "PM", font=font(30), fill=(110, 40, 35), anchor="mm")
    d.ellipse([30, 290, 58, 318], fill=on)
    d.text((44, 340), "AL", font=font(30), fill=(110, 40, 35), anchor="mm")
    return img


def text_strip(w_px, h_px, items, bg, ink=(200, 200, 200), size=None):
    """A strip of evenly spaced labels, items = [(u in 0..1, text)]."""
    img = Image.new("RGB", (w_px, h_px), tuple(int(255 * v) for v in bg[:3]))
    d = ImageDraw.Draw(img)
    f = font(size or int(h_px * 0.6))
    for u, t in items:
        d.text((u * w_px, h_px / 2), t, font=f, fill=ink, anchor="mm")
    return img


def rating_label(title="DIGITAL ALARM CLOCK", lines=("MODEL: AC-1207", "230V~ 50Hz  3W", "BACKUP: 9V BATTERY",
                                                    "MADE IN CHINA"), w_px=700, h_px=400):
    img = Image.new("RGB", (w_px, h_px), (225, 225, 220))
    d = ImageDraw.Draw(img)
    ink = (25, 25, 25)
    d.text((30, 30), title, font=font(44), fill=ink)
    for i, t in enumerate(lines):
        d.text((30, 110 + 55 * i), t, font=font(36, False), fill=ink)
    weee_bin_icon(d, 560, 120, 100, ink)
    d.text((470, 330), "CE", font=font(60), fill=ink)
    return img


def alarm_clock():
    """Bedside digital alarm clock: wedge body, display on the sloped front (+x)."""
    P = Parts()
    r = 6.0
    # corner-sphere centres of the wedge; outer surface sits r further out
    xb, xbf, xtf, zb, zt, yw = -31.5, 30.0, 2.0, -24.0, 24.0, 64.0
    centres = [(x, y, z) for y in (-yw, yw) for (x, z) in ((xb, zb), (xb, zt), (xbf, zb), (xtf, zt))]
    P.add("plastic_black", hull(*[sphere(r, c, 2) for c in centres]))
    # sloped front: frame along the face
    d = np.array([xtf - xbf, 0, zt - zb]); d /= np.linalg.norm(d)  # up the face
    n = np.array([-d[2], 0, -d[0]]) * -1  # outward normal
    n = np.array([abs(n[0]), 0, abs(n[2])])
    phi = np.arctan2(n[2], n[0])
    mid = (np.array([xbf, 0, zb]) + np.array([xtf, 0, zt])) / 2 + r * n
    P.add("black", tf(box((0.6, 116, 42)), mid + 0.2 * n + np.array([0, 0, 0]), (0, -phi, 0)))
    P.tex("display", seven_seg_display(),
          quad(mid + 0.55 * n, (0, 1, 0), d, 108, 38), tuple(n))
    # top: snooze bar, four setting buttons and their printed labels
    z_top = zt + r
    P.add("light_grey", rbox((13, 92, 6), 2.5, (-12, 0, z_top + 0.8)))
    P.tex("snooze", text_strip(800, 100, [(0.5, "SNOOZE · LIGHT")], COLORS["light_grey"], (40, 40, 40)),
          quad((-12, 0, z_top + 3.83), (0, -1, 0), (1, 0, 0), 80, 10), (0, 0, 1))
    ys = (42, 14, -14, -42)
    for y in ys:
        P.add("dark_grey", rbox((8, 16, 4), 1.5, (-29, y, z_top + 0.6)))
    P.tex("top_labels", text_strip(1400, 70, [(0.5 + (-y) / 140, t) for y, t in zip(ys, ("ALARM", "TIME", "HOUR", "MIN"))],
                                   COLORS["plastic_black"], (190, 190, 190)),
          quad((-21.5, 0, z_top + 0.03), (0, -1, 0), (1, 0, 0), 140, 7), (0, 0, 1))
    # side: alarm on/off slide switch
    P.add("black", box((22, 0.4, 5), (-8, yw + r + 0.1, 0)))
    P.add("light_grey", rbox((7, 3, 6), 1.2, (-14, yw + r + 0.8, 0)))
    P.tex("switch_label", text_strip(600, 100, [(0.17, "OFF"), (0.5, "ALARM"), (0.83, "ON")],
                                     COLORS["plastic_black"], (190, 190, 190)),
          quad((-8, yw + r + 0.03, -7.5), (1, 0, 0), (0, 0, 1), 30, 5), (0, 1, 0))
    # back: speaker grille, battery door, cut-off mains cord with strain relief
    xr = xb - r
    for ring_r, cnt in ((0, 1), (5, 6), (10, 12), (15, 18)):
        for k in range(cnt):
            a = 2 * np.pi * k / cnt
            P.add("black", cyl(1.1, 0.5, "x", (xr - 0.05, 30 + ring_r * np.cos(a), 2 + ring_r * np.sin(a)), 16))
    P.add("dark_grey", cyl(4.5, 9, "x", (xr - 3.5, -40, -16), 32),
          rev([(0, 0), (4.5, 0), (3.0, 10), (0, 10)], "-x", (xr - 8, -40, -16), 32))
    cord = [(xr - 14, -40, -16), (xr - 19, -40, -17), (xr - 23, -41.5, -19), (xr - 26, -43, -21)]
    P.add("plastic_black", tube(cord, 2.6, 24, caps=False))
    end = np.array(cord[-1])
    P.add("plastic_black", sphere(2.6, end, 2))
    for dy in (-1.1, 1.1):
        P.add("gold", tube([end + (0, dy, 0), end + (-3.5, dy * 1.8, -1.0)], 0.7, 12))
    # bottom: rating label, battery door seam, rubber feet
    z_bot = zb - r
    P.tex("rating", rating_label(), quad((-14, 25, z_bot - 0.03), (0, 1, 0), (1, 0, 0), 35, 20), (0, 0, -1))
    for (sx, sy, x, y) in ((40, 0.6, 12, -25), (40, 0.6, 12, -55), (0.6, 30, -8, -40), (0.6, 30, 32, -40)):
        P.add("black", box((sx, sy, 0.15), (x, y, z_bot - 0.05)))
    for x in (-26, 26):
        for y in (-56, 56):
            P.add("rubber", cyl(4, 1, c=(x, y, z_bot - 0.4), sec=32))
    return P


def camera():
    P = Parts()
    zc = -3.0  # lens axis height, lens points +x, grip on -y
    body = Polygon([(-64, -45), (64, -45), (64, 32), (58, 40), (24, 40), (18, 57), (-18, 57), (-24, 40),
                    (-58, 40), (-64, 32)])
    body = soften(body, 5, 3)
    P.add("body_cam", ext_yz(body, 46, -50), ext_yz(body.buffer(-2), 50, -50))
    P.add("rubber", rbox((52, 30, 80), 10, (-29, -50, -5)))
    P.add("chrome", box((0.4, 22, 5), (-24.8, 0, 48)))
    P.add("chrome", ring(30, 34, 4, "x", (-23, 0, zc)))
    P.add("dark_grey", cyl(4.5, 2, "x", (-24, 40, -8), 32))
    P.add("ir", cyl(2.5, 1, "x", (-24.6, -30, 26), 24))
    # 18-55 kit lens: mount, zoom ring, focus ring, front element
    P.add("plastic_black", rev([(0, -21), (32, -21), (32.5, -19), (32.5, 0), (0, 0)], "x", (0, 0, zc)),
          rev([(0, 27), (32.2, 27), (32.2, 40.5), (0, 40.5)], "x", (0, 0, zc)),
          rev([(0, 51.5), (32, 51.5), (33, 53), (33, 61), (30, 62), (0, 62)], "x", (0, 0, zc)))
    P.add("red", ring(32.4, 32.9, 1.2, "x", (-6, 0, zc)))
    P.add("rubber", tf(ext_xy(star(34.5, 33.5, 72), 27, -13.5), (14, 0, zc), (0, np.pi / 2, 0)),
          tf(ext_xy(star(31.6, 30.9, 60), 11, -5.5), (46, 0, zc), (0, np.pi / 2, 0)))
    for i, ang in enumerate((-12, -4, 4, 12)):
        a = np.radians(ang)
        P.add("white", box((3.5, 0.6, 0.3), (33.5, 32.25 * np.sin(a), zc + 32.25 * np.cos(a))))
    P.add("black", ring(24, 30.2, 0.4, "x", (62.1, 0, zc)))
    P.add("glass", rev([(0, 61), (24, 61), (24, 61.2), (16, 62.1), (8, 62.5), (0, 62.6)], "x", (0, 0, zc)))
    # top controls
    P.add("dark_grey", ext_xy(star(11.5, 10.8, 36), 8, 40))
    P.groups["dark_grey"][-1] = tf(P.groups["dark_grey"][-1], (-47, 38, 0))
    P.add("grey", cyl(10, 0.6, c=(-47, 38, 48.3)))
    P.add("white", box((4, 1, 0.2), (-41, 38, 48.65)))
    P.add("chrome", cyl(5.5, 2, c=(-20, -50, 35.6), sec=48))
    P.add("plastic_black", cyl(4.2, 2, c=(-20, -50, 37.2), sec=48))
    P.add("dark_grey", tf(ext_xy(star(6, 5.4, 24), 4, 0), (-8, -46, 30)))
    P.add("chrome", box((18, 20, 1.5), (-50, 0, 57.6)))
    P.add("black", box((16, 14, 1.0), (-50, 0, 58.3)))
    # rear: screen, buttons, eyecup
    P.add("black", box((0.4, 64, 49), (-75.05, 20, -14)))
    P.add("screen", box((0.6, 60, 45), (-75.2, 20, -14)))
    P.add("dark_grey", ring(6, 10, 1.2, "x", (-75.6, -42, -16)))
    P.add("grey", cyl(4.5, 1.4, "x", (-75.7, -42, -16), 32))
    for z in (0, 10, -32):
        P.add("grey", cyl(3, 1.2, "x", (-75.6, -42, z), 24))
    for y in (40, 52):
        P.add("grey", cyl(3, 1.2, "x", (-75.6, y, 30), 24))
    P.add("rubber", rbox((8, 36, 24), 4, (-79, 0, 44)))
    P.add("glass", box((0.4, 16, 11), (-83.05, 0, 44)))
    # strap lugs, tripod socket, port cover
    for s in (-1, 1):
        P.add("chrome", torus(4, 1.2, "y", (-50, s * 64.6, 32), 48, 16))
    P.add("chrome", cyl(6, 0.4, c=(-48, 0, -45.2)))
    P.add("black", cyl(3, 0.4, c=(-48, 0, -45.4)))
    P.add("rubber", rbox((30, 1.5, 40), 0.7, (-50, 64.2, -10)))
    return P


# (name, description, mass [kg], builder, collision shapes: boxes and cylinders, see is_cyl below)
# ------------------------------------------------------------ shared helpers
def make_atlas(entries, cell=128, cols=8):
    """Key-label atlas. entries: [(key, main text, sub text, bg rgba, ink rgb)].
    Returns image and {key: uv box}. Special main texts draw icons."""
    rows = int(np.ceil(len(entries) / cols))
    img = Image.new("RGB", (cell * cols, cell * rows))
    d = ImageDraw.Draw(img)
    W, H = img.size
    uv = {}
    for i, (key, main, sub, bg, ink) in enumerate(entries):
        x0, y0 = (i % cols) * cell, (i // cols) * cell
        d.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=tuple(int(255 * v) for v in bg[:3]))
        cx, cy = x0 + cell / 2, y0 + cell / 2 - (12 if sub else 0)
        if main == "<handset>":
            d.rounded_rectangle([cx - 30, cy - 10, cx + 30, cy + 2], 6, fill=ink)
            d.rounded_rectangle([cx - 34, cy - 4, cx - 18, cy + 16], 5, fill=ink)
            d.rounded_rectangle([cx + 18, cy - 4, cx + 34, cy + 16], 5, fill=ink)
        else:
            n = len(main)
            size = 74 if n == 1 else (56 if n == 2 else (44 if n == 3 else 36))
            d.text((cx, cy), main, font=font(size), fill=ink, anchor="mm")
        if sub:
            d.text((cx, y0 + cell - 26), sub, font=font(24), fill=ink, anchor="mm")
        inset = 4
        uv[key] = ((x0 + inset) / W, 1 - (y0 + cell - inset) / H, (x0 + cell - inset) / W, 1 - (y0 + inset) / H)
    return img, uv


def draw_7seg(d, ch, x0, y0, w, h, t, on, off, slant=0.08):
    segs = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
            "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcfgd", "-": "g", " ": ""}
    sl = slant * w

    def P(x, y):
        return (x0 + x + sl * (1 - y / h), y0 + y)
    hs = {"a": (0, 0), "g": (0, h / 2 - t / 2), "d": (0, h - t)}
    vs = {"f": (0, 0), "b": (w - t, 0), "e": (0, h / 2), "c": (w - t, h / 2)}
    for name in "abcdefg":
        col = on if name in segs[ch] else off
        if name in hs:
            x, y = hs[name]
            pts = [(x + t * .6, y + t / 2), (x + t, y), (x + w - t, y), (x + w - t * .6, y + t / 2),
                   (x + w - t, y + t), (x + t, y + t)]
        else:
            x, y = vs[name]
            hh = h / 2
            pts = [(x + t / 2, y + t * .6), (x + t, y + t), (x + t, y + hh - t), (x + t / 2, y + hh - t * .6),
                   (x, y + hh - t), (x, y + t)]
        if col is not None:
            d.polygon([P(px, py) for px, py in pts], fill=col)


def lcd_number(text="3.1415926", w_px=1400, h_px=300, n_digits=8):
    """Grey-green reflective LCD with dark segments and decimal points."""
    img = Image.new("RGB", (w_px, h_px), (168, 178, 152))
    d = ImageDraw.Draw(img)
    on, off = (30, 34, 30), (158, 168, 143)
    digits, dots = [], []
    for ch in text:
        if ch == "." and digits:
            dots[-1] = True
        else:
            digits.append(ch)
            dots.append(False)
    digits = [" "] * (n_digits - len(digits)) + digits
    dots = [False] * (n_digits - len(dots)) + dots
    w, h, t, pitch = 120, 210, 22, 160
    x_start = w_px - 40 - n_digits * pitch
    for i, (ch, dot) in enumerate(zip(digits, dots)):
        x = x_start + i * pitch
        draw_7seg(d, ch, x, 45, w, h, t, on, off)
        d.ellipse([x + w + 8, 45 + h - 22, x + w + 30, 45 + h], fill=on if dot else off)
    d.text((40, 70), "M", font=font(40), fill=off, anchor="mm")
    d.text((40, 150), "E", font=font(40), fill=off, anchor="mm")
    d.text((40, 230), "−", font=font(40), fill=off, anchor="mm")
    return img


def solar_cells(w_px=600, h_px=150, n=4):
    img = Image.new("RGB", (w_px, h_px), (40, 28, 34))
    d = ImageDraw.Draw(img)
    cw = w_px / n
    for i in range(n):
        d.rectangle([i * cw + 4, 4, (i + 1) * cw - 4, h_px - 4], fill=(62, 38, 52))
        for k in range(1, 6):
            y = k * h_px / 6
            d.line([i * cw + 6, y, (i + 1) * cw - 6, y], fill=(85, 60, 72), width=2)
    return img


def tilted_box(size, center, pitch):
    return tf(box(size), center, (0, pitch, 0))


# ------------------------------------------------------------ calculator
def calculator():
    """Solar desk calculator, 145 x 80 x 14 mm, display end towards +x."""
    P = Parts()
    P.add("plastic_black", loft_rrect([
        (0, 0, -7, 141, 76, 7), (0, 0, -5.5, 145, 80, 8), (0, 0, 3.5, 145, 80, 8), (0, 0, 5, 142, 77, 6.5)]))
    z_top = 5.0
    P.add("calc_plate", ext_xy(rrect(136, 71, 5), 0.3, z_top))
    zp = z_top + 0.3
    # solar panel and display window
    P.add("black", box((10, 34, 0.3), (63.5, -14, zp + 0.15)))
    P.tex("solar", solar_cells(), quad((63.5, -14, zp + 0.33), (0, -1, 0), (1, 0, 0), 32, 8), (0, 0, 1))
    P.add("black", box((24, 66, 0.4), (45, 0, zp + 0.2)))
    P.tex("lcd", lcd_number(), quad((45, 0, zp + 0.43), (0, -1, 0), (1, 0, 0), 62, 15), (0, 0, 1))
    P.tex("brand", text_strip(900, 90, [(0.2, "SOLAR"), (0.72, "8 DIGITS · 2-WAY POWER")],
                              COLORS["calc_plate"], (35, 35, 40)),
          quad((63.5, 18, zp + 0.03), (0, -1, 0), (1, 0, 0), 30, 4), (0, 0, 1))
    # keys
    grey, dark = COLORS["light_grey"], COLORS["dark_grey"]
    white, black = (245, 245, 245), (25, 25, 25)
    layout = [
        (25, 6, [("MC", "MC", dark), ("MR", "MR", dark), ("M-", "M−", dark), ("M+", "M+", dark)]),
        (12, 10, [("ONC", "ON/C", COLORS["red_bright"]), ("sqrt", "√", dark), ("pct", "%", dark), ("div", "÷", dark)]),
        (-2, 10, [("7", "7", grey), ("8", "8", grey), ("9", "9", grey), ("mul", "×", dark)]),
        (-16, 10, [("4", "4", grey), ("5", "5", grey), ("6", "6", grey), ("sub", "−", dark)]),
        (-30, 10, [("1", "1", grey), ("2", "2", grey), ("3", "3", grey), ("add", "+", dark)]),
        (-44, 10, [("0", "0", grey), ("00", "00", grey), ("dot", ".", grey), ("eq", "=", COLORS["orange"])]),
    ]
    entries, placements = [], []
    for x, kh, row in layout:
        for (key, label, col), y in zip(row, (25.5, 8.5, -8.5, -25.5)):
            ink = black if col is grey else white
            entries.append((key, label, None, col, ink))
            placements.append((key, col, x, y, kh))
    atlas, uv = make_atlas(entries)
    color_name = {id(COLORS[k]): k for k in COLORS}
    v, u, f = [], [], []
    for key, col, x, y, kh in placements:
        P.add(color_name[id(col)], rbox((kh, 14, 3), 1.3, (x, y, zp + 0.9)))
        pv, pu, pf = quad((x, y, zp + 2.43), (0, -1, 0), (1, 0, 0), 14 - 2.6, kh - 2.6, uv[key])
        f += [(a + len(v), b + len(v), c + len(v)) for a, b, c in pf]
        v += list(pv)
        u += list(pu)
    P.tex("keys", atlas, (v, u, f), (0, 0, 1))
    # underside: rubber feet, battery hatch, label
    for x in (-60, 60):
        for y in (-30, 30):
            P.add("rubber", cyl(3.5, 1, c=(x, y, -7.4), sec=32))
    for (sx, sy, x, y) in ((30, 0.6, 30, 10), (30, 0.6, 30, -10), (0.6, 20, 15, 0), (0.6, 20, 45, 0)):
        P.add("black", box((sx, sy, 0.15), (x, y, -7.05)))
    P.tex("rating", rating_label("SOLAR CALCULATOR", ("MODEL: SC-810", "SOLAR + LR1130 1.5V", "8 DIGITS",
                                                      "MADE IN CHINA")), quad((-25, 0, -7.03), (0, 1, 0), (1, 0, 0), 35, 20), (0, 0, -1))
    return P


# ------------------------------------------------------------ DECT handset
PHONE_SECTIONS = [  # (x, z centre, width y, height z, corner radius): slightly banana-shaped
    (-79, 2.0, 43, 21, 9), (-60, 0.2, 46, 24, 10), (-20, -1.2, 47, 26, 10),
    (25, -0.6, 49, 26, 10), (62, 1.6, 50, 24.5, 10), (78, 3.0, 46, 20, 9),
]


def phone_surface(x, side=1):
    """z of the flat front (+1) or back (-1) face and the local pitch angle."""
    xs = np.array([s[0] for s in PHONE_SECTIONS], float)
    zs = np.array([s[1] + side * s[3] / 2 for s in PHONE_SECTIONS], float)
    z = np.interp(x, xs, zs)
    slope = (np.interp(x + 1, xs, zs) - np.interp(x - 1, xs, zs)) / 2
    return z, -np.arctan(slope)


def phone_handset():
    """Cordless DECT landline handset (no charging base); keypad on +z, earpiece at +x."""
    import trimesh
    P = Parts()
    rings = []
    S = np.array(PHONE_SECTIONS, float)
    xs = np.linspace(S[0, 0], S[-1, 0], 32)  # resample densely so the bend looks smooth
    dense = [(x, *[np.interp(x, S[:, 0], S[:, k]) for k in range(1, 5)]) for x in xs]
    for x, zc, w, h, r in dense:
        yz = np.asarray(rrect(w, h, r, 0, zc).exterior.coords)
        rings.append(np.c_[np.full(len(yz), x), yz])
    P.add("phone_body", *[trimesh.convex.convex_hull(np.vstack([a, b])) for a, b in zip(rings[:-1], rings[1:])])

    def on_front(x, y, dz=0.0):
        z, pitch = phone_surface(x)
        return np.array([x, y, z + dz]), pitch

    def front_axes(pitch):
        v = np.array([np.cos(pitch), 0, -np.sin(pitch)])
        return (0, -1, 0), v, tuple(np.cross((0, -1, 0), v))

    # display
    c, pitch = on_front(46, 0, 0.2)
    P.add("black", tilted_box((32, 32, 0.6), c, pitch))
    u, v, n = front_axes(pitch)
    P.tex("lcd", phone_lcd(), quad(c + 0.33 * np.array(n), u, v, 28, 27), n)
    # earpiece holes
    for x in (68, 71.5, 75):
        for y in (-6, -2, 2, 6):
            cc, p = on_front(x, y, -0.05)
            P.add("black", tf(cyl(0.9, 0.4, c=(0, 0, 0), sec=16), cc, (0, p, 0)))
    # keys
    keycol, keyink = COLORS["light_grey"], (25, 25, 28)
    letters = {"2": "ABC", "3": "DEF", "4": "GHI", "5": "JKL", "6": "MNO", "7": "PQRS", "8": "TUV", "9": "WXYZ",
               "0": "+", "1": "○○"}
    entries, placements = [], []
    rows = [("1", "2", "3"), ("4", "5", "6"), ("7", "8", "9"), ("*", "0", "#")]
    for xr, row in zip((-17, -30, -43, -56), rows):
        for key, y in zip(row, (12.5, 0, -12.5)):
            entries.append((key, key, letters.get(key), keycol, keyink))
            placements.append((key, "light_grey", xr, y, (9, 10.5)))
    entries += [("call", "<handset>", None, COLORS["green"], (240, 240, 240)),
                ("end", "<handset>", None, COLORS["red_bright"], (240, 240, 240)),
                ("menu", "Menu", None, keycol, keyink), ("back", "Back", None, keycol, keyink),
                ("ok", "OK", None, COLORS["dark_grey"], (230, 230, 230))]
    placements += [("call", "green", 2, 14.5, (7, 7)), ("end", "red_bright", 2, -14.5, (7, 7)),
                   ("menu", "light_grey", 20, 13, (5, 9)), ("back", "light_grey", 20, -13, (5, 9))]
    atlas, uv = make_atlas(entries)
    vv, uu, ff = [], [], []

    def add_glyph(key, x, y, su, sv, top):
        cc, p = on_front(x, y, top)
        u_, v_, n_ = front_axes(p)
        pv, pu, pf = quad(cc, u_, v_, su, sv, uv[key])
        ff.extend((a + len(vv), b + len(vv), c_ + len(vv)) for a, b, c_ in pf)
        vv.extend(pv)
        uu.extend(pu)

    for key, col, x, y, (kx, ky) in placements:
        cc, p = on_front(x, y, 0.4)
        P.add(col, tf(rbox((kx, ky, 2.6), 1.2), cc, (0, p, 0)))
        add_glyph(key, x, y, ky - 2.4, kx - 2.4, 1.73)
    # navigation ring + OK
    cc, p = on_front(6, 0, 0.3)
    P.add("light_grey", tf(ring(5, 8.5, 2.2), cc, (0, p, 0)))
    P.add("dark_grey", tf(cyl(4.6, 2.6, sec=48), cc, (0, p, 0)))
    add_glyph("ok", 6, 0, 6, 6, 1.63)
    P.tex("keys", atlas, (vv, uu, ff), front_axes(0)[2])
    # microphone hole and printed brand strip
    cc, p = on_front(-70, 0, -0.05)
    P.add("black", tf(cyl(1.0, 0.4, sec=16), cc, (0, p, 0)))
    cc, p = on_front(30, 0, 0.03)
    u, v, n = front_axes(p)
    P.tex("brand", text_strip(600, 80, [(0.5, "DECT · GAP")], COLORS["phone_body"], (170, 170, 175)),
          quad(cc, u, v, 18, 2.6), n)
    # back: speaker grille, battery cover, charging contacts
    def on_back(x, y, dz=0.0):
        z, pitch = phone_surface(x, -1)
        return np.array([x, y, z - dz]), pitch
    for x in (45, 49, 53):
        for y in (-8, -4, 0, 4, 8):
            cc, p = on_back(x, y, -0.05)
            P.add("black", tf(cyl(0.9, 0.4, sec=16), cc, (0, p, 0)))
    for (x0, x1, y) in ((-62, 10, 15), (-62, 10, -15)):
        cc, p = on_back((x0 + x1) / 2, y, 0.02)
        P.add("black", tf(box((x1 - x0, 0.6, 0.15)), cc, (0, p, 0)))
    for x in (-62, 10):
        cc, p = on_back(x, 0, 0.02)
        P.add("black", tf(box((0.6, 30, 0.15)), cc, (0, p, 0)))
    for y in (-5, 5):
        cc, p = on_back(-74, y, 0.05)
        P.add("gold", tf(box((5, 3, 0.3)), cc, (0, p, 0)))
    return P


def phone_lcd(px=560):
    img = Image.new("RGB", (px, int(px * 27 / 28)), (150, 170, 175))
    d = ImageDraw.Draw(img)
    ink = (25, 30, 35)
    for i in range(4):
        d.rectangle([20 + i * 22, 70 - 14 * i, 36 + i * 22, 80], fill=ink)
    d.rectangle([440, 30, 520, 72], outline=ink, width=5)
    d.rectangle([520, 42, 530, 60], fill=ink)
    d.rectangle([450, 40, 495, 62], fill=ink)
    d.text((px / 2, 200), "12:45", font=font(130), fill=ink, anchor="mm")
    d.text((px / 2, 320), "HANDSET 1", font=font(44, False), fill=ink, anchor="mm")
    d.line([10, 410, px - 10, 410], fill=ink, width=3)
    d.text((80, 470), "Menu", font=font(40), fill=ink, anchor="mm")
    d.text((px - 90, 470), "Redial", font=font(40), fill=ink, anchor="mm")
    return img


# ------------------------------------------------------------ laptop
def laptop():
    """Closed 14" laptop, 323 x 224 x 18 mm. Hinge towards +y, lid up (+z)."""
    P = Parts()
    W, D = 323.0, 224.0
    z0, zs, zl, z1 = -9.0, 2.0, 2.6, 9.0  # bottom, top of base, bottom of lid, top
    # base (slightly tapered towards the bottom) and lid (soft top edge)
    P.add("laptop_base", loft_rrect([
        (0, 0, z0, W - 7, D - 7, 7), (0, 0, z0 + 1.8, W, D, 9), (0, 0, zs, W, D, 9)]))
    P.add("black", ext_xy(rrect(W - 2.5, D - 2.5, 8.5), zl - zs, zs))  # screen bezel seen in the seam
    P.add("alu", loft_rrect([(0, 0, zl, W, D, 9), (0, 0, z1 - 0.9, W, D, 9), (0, 0, z1, W - 3, D - 3, 7.5)]))
    # hinge barrel at the back
    P.add("dark_grey", cyl(5.0, 250, "x", (0, D / 2 - 4.5, zs + 0.3), sec=48))
    # lid: logo ring + model name
    P.add("chrome", ring(9, 12, 0.3, c=(0, 8, z1 + 0.1)), cyl(4, 0.3, c=(0, 8, z1 + 0.1), sec=48))
    P.tex("lid_text", text_strip(900, 90, [(0.5, "NOTEBOOK 14")], COLORS["alu"], (205, 207, 212)),
          quad((0, -18, z1 + 0.03), (1, 0, 0), (0, 1, 0), 45, 4.5), (0, 0, 1))
    # front: finger notch to open the lid, status LEDs
    P.add("black", box((40, 2.0, 1.6), (0, -D / 2 + 0.9, zl + 0.3)))
    for x, col in ((60, "green_led"), (66, "white")):
        P.add(col, box((2.5, 0.6, 1.0), (x, -D / 2 - 0.1, -3.5)))
    # ports, left side (-x): power USB-C x2, HDMI, USB-A; right side (+x): USB-A, audio, SD
    xl, xr, zp = -W / 2 - 0.1, W / 2 + 0.1, -3.5

    def usb_a(x, y):
        P.add("black", box((1.2, 13.0, 5.0), (x, y, zp)))
        P.add("blue", box((1.4, 11.0, 1.6), (x, y, zp + 0.8)))

    for y in (-70, -58):
        P.add("black", rbox((1.2, 8.6, 2.8), 0.5, (xl, y, zp)))
    P.add("black", ext_yz(Polygon([(-8, 2.4), (8, 2.4), (8, -0.6), (6, -2.4), (-6, -2.4), (-8, -0.6)]), 1.2, xl))
    P.groups["black"][-1] = tf(P.groups["black"][-1], (0, -40, zp))
    usb_a(xl, -18)
    usb_a(xr, -60)
    P.add("black", cyl(1.8, 1.2, "x", (xr, -38, zp), sec=32))
    P.add("black", box((1.2, 24.0, 1.8), (xr, -10, zp)))
    # side vents on the back of the base
    for i in range(14):
        P.add("black", box((5.0, 1.2, 3.0), (-65 + i * 10, D / 2 + 0.05, -4.5)))
    # underside: rubber feet, intake grille, screws, rating label
    zb = z0 - 0.05
    P.add("rubber", box((240, 8, 1.2), (0, 85, z0 - 0.3)), box((240, 8, 1.2), (0, -90, z0 - 0.3)))
    for ix in range(18):
        for iy in range(5):
            P.add("black", box((2.0, 9.0, 0.1), (20 + ix * 4.5, 20 + iy * 12, zb)))
    for x in (-150, -75, 0, 75, 150):
        for y in (-104, 104):
            P.add("steel_dark", cyl(2.0, 0.4, c=(x, y, z0 + 0.05), sec=24))
    P.tex("rating", rating_label("NOTEBOOK PC", ("MODEL: NB-14A3  P/N: 7G1K20", "INPUT: 20V ⎓ 3.25A (USB-C)",
                                                "BATT: Li-ion 11.55V 4800mAh 56Wh", "MADE IN CHINA")),
          quad((-70, -10, zb - 0.03), (0, 1, 0), (1, 0, 0), 70, 40), (0, 0, -1))
    return P


# ------------------------------------------------------------ e-bike battery
def battery_label(title, lines, w_px=1400, h_px=240):
    img = Image.new("RGB", (w_px, h_px), (232, 232, 228))
    d = ImageDraw.Draw(img)
    ink, red = (25, 25, 25), (200, 30, 25)
    d.rectangle([0, 0, w_px, 48], fill=(20, 20, 22))
    d.text((24, 6), title, font=font(32), fill=(235, 235, 235))
    for i, t in enumerate(lines):
        d.text((24, 64 + 54 * i), t, font=font(40 if i == 0 else 28, i == 0), fill=ink)
    # warning triangle, fire, crossed-out bin, Li-ion recycling mark
    x = 1000
    d.polygon([(x, 200), (x + 46, 120), (x + 92, 200)], outline=red, width=7)
    d.text((x + 46, 172), "!", font=font(56), fill=ink, anchor="mm")
    weee_bin_icon(d, 1120, 90, 90, ink)
    d.regular_polygon((1290, 150, 52), 6, outline=ink, width=5)
    d.text((1290, 150), "Li-ion", font=font(26), fill=ink, anchor="mm")
    return img


def ebike_battery_tube():
    """Slim down-tube e-bike battery, 36 V 482 Wh, 360 x 82 x 70 mm (incl. the 2 mm rail
    underneath). Discharge/charge connector at +x, lock at -x."""
    P = Parts()
    L, W, H, zc = 360.0, 82.0, 68.0, 1.0  # shell, centred at z = zc
    sec, cap = rrect(W, H, 15), 14.0
    sec_cap = rrect(W - 8, H - 8, 11)
    P.add("plastic_black", ext_yz(sec, L - 2 * cap))
    P.groups["plastic_black"][-1] = tf(P.groups["plastic_black"][-1], (0, 0, zc))
    for s in (-1, 1):  # tapered end caps
        a = s * (L / 2 - cap)
        P.add("dark_grey", tf(hull(ext_yz(sec, 0.5, a + s * 0.25), ext_yz(sec_cap, 0.5, s * (L / 2 - 0.25))),
                              (0, 0, zc)))
        P.add("black", tf(ext_yz(rrect(W + 0.4, H + 0.4, 15.2).difference(rrect(W - 1, H - 1, 14.5)), 1.2,
                                 a - s * 0.6), (0, 0, zc)))  # seam between cap and shell
    # guide rail underneath, accent stripes on the sides
    P.add("rubber", box((300, 30, 2.2), (0, 0, zc - H / 2 - 0.9)))
    for s in (-1, 1):
        P.add("blue", box((250, 0.3, 3.5), (0, s * (W / 2 + 0.05), zc + 14)))
    # top: charge indicator with 5 LEDs and a button
    zt = zc + H / 2
    P.add("dark_grey", rbox((44, 16, 2.0), 0.8, (L / 2 - 50, 0, zt - 0.3)))
    for i in range(5):
        P.add("green_led" if i < 3 else "grey", box((4.0, 2.5, 0.6), (L / 2 - 66 + i * 6, 2, zt + 0.8)))
    P.add("light_grey", cyl(3.2, 1.2, c=(L / 2 - 32, -3, zt + 0.5), sec=32))
    # +x end: discharge connector (gold blades in a recess) and the charging port cap
    xe = L / 2
    P.add("plastic_black", box((1.5, 34, 14), (xe - 0.6, 0, zc - 14)))
    for y in (-11, -4, 4, 11):
        P.add("gold", box((1.0, 2.2, 9), (xe + 0.1, y, zc - 14)))
    P.add("rubber", cyl(9, 1.6, "x", (xe - 0.4, 0, zc + 14), sec=48))
    # -x end: lock cylinder with key slot, release handle
    P.add("chrome", cyl(7.5, 1.5, "x", (-xe + 0.3, 0, zc + 12), sec=48))
    P.add("black", box((1.0, 1.4, 7), (-xe - 0.3, 0, zc + 12)))
    P.add("dark_grey", rbox((1.5, 40, 9), 0.6, (-xe + 0.1, 0, zc - 14)))
    # side labels
    P.tex("label", battery_label("Li-ion BATTERY PACK  ·  E-BIKE BATTERY 36V",
                                ("36V ⎓ 13.4Ah  482Wh", "MODEL: PT-500H   CELLS: 10S4P 18650",
                                 "CHARGE ONLY WITH THE ORIGINAL CHARGER  ·  0°C – 40°C")),
          quad((0, -W / 2 - 0.08, zc + 0), (1, 0, 0), (0, 0, 1), 210, 36), (0, -1, 0))
    P.tex("brand", text_strip(1200, 120, [(0.5, "36 V  ·  482 Wh")], COLORS["plastic_black"], (200, 202, 206)),
          quad((-20, W / 2 + 0.08, zc + 2), (-1, 0, 0), (0, 0, 1), 120, 12), (0, 1, 0))
    return P


EB_L, EB_W, EB_H = 325.0, 92.0, 90.0
# side outline (x, z): square end at -x (discharge contacts), handle at +x: the
# top cover slopes down into a hooked lip, with the body cut away underneath
EB_SIDE = soften(Polygon([
    (-EB_L / 2, -EB_H / 2), (92, -45), (100, -43), (108, -36), (115, -27.5), (122, -23), (130, -25), (138, -32),
    (145, -41), (150, -45), (157, -45), (161, -42), (162.5, -37), (158, -25), (150, -9), (140, 7), (125, 24),
    (105, 37), (80, 44), (50, 45), (-EB_L / 2, EB_H / 2)]), 6, 8)
EB_SEAM = Polygon([(-200, -8), (55, -8), (80, -11), (100, -17), (122, -23), (122, -60), (200, -60), (200, 100),
                   (-200, 100)])  # cover = outline inside this (incl. the whole lip)


def ebike_battery_frame():
    """Frame-mounted (down-tube) e-bike battery, 36 V 500 Wh, 325 x 92 x 90 mm.
    Flat base on the frame (-z). Square end at -x with the discharge contacts,
    handle at +x: the top cover runs down into a hooked lip with a finger
    opening on top. Charge LEDs and the on/off button on the +y side."""
    P = Parts()
    hz, xe, ys = EB_H / 2, EB_L / 2, EB_W / 2
    # lower body (hidden where the cover overlaps it) and the cover rolling over its edge
    P.add("batt_body", pillow_xz(soften(EB_SIDE.difference(affinity.translate(EB_SEAM, 0, 12)), 3, 8), EB_W, 6))
    P.add("batt_cover", pillow_xz(soften(EB_SIDE.intersection(EB_SEAM), 3, 14).buffer(0.3), EB_W + 0.6, 10))
    # darker cap over the top of the square end, and a slightly recessed panel on top
    P.add("black", pillow_xz(soften(EB_SIDE.intersection(sbox(-200, 14, -150, 60)), 2, 0).buffer(0.45), 66, 8))
    P.add("batt_panel", rbox((150, 54, 0.6), 0.25, (-58, 0, hz + 0.1)))
    # finger opening in the handle, on its sloping top
    a = np.arctan2(16, -10)  # direction of the slope, going up and back
    n = np.array([np.sin(a), 0, -np.cos(a)])  # outward normal of the slope
    P.add("black", tf(rbox((20, 54, 3), 1.5), np.array([145, 0, -1]) - 1.0 * n, (0, -a, 0)))
    # +y side, by the square end: slanted LED panel, 5 charge LEDs and the on/off button
    pnl = soften(Polygon([(-152, -40), (-118, -40), (-128, -2), (-152, -2)]), 2.5)
    P.add("batt_panel", ext_xz(pnl, 1.0, ys - 0.3))
    for i in range(5):
        P.add("green_led" if i < 3 else "grey", box((6, 0.6, 2.0), (-136 + 1.4 * i, ys + 0.35, -7 - 4.4 * i)))
    P.add("dark_grey", cyl(4.6, 1.2, "y", (-130, ys + 0.4, -31), sec=40))
    P.add("light_grey", cyl(3.6, 1.4, "y", (-130, ys + 0.5, -31), sec=40))
    # -x end: recessed contact block (4 slots with contacts) and two guide holes; charging socket above it
    P.add("black", rbox((2.4, 52, 22), 0.8, (-xe + 0.4, 0, -24)))
    for y in (-15, -5, 5, 15):
        P.add("plastic_black", box((0.6, 5.5, 13), (-xe - 0.95, y, -24)))
        P.add("gold", box((0.4, 1.4, 9), (-xe - 1.2, y, -24)))
    for y in (-34, 34):
        P.add("black", cyl(3.0, 0.8, "x", (-xe - 0.2, y, -24), sec=32))
    P.add("rubber", cyl(9, 1.6, "x", (-xe - 0.6, 0, 2), sec=48))
    P.add("rubber", rbox((2.2, 6, 4), 1.0, (-xe - 1.0, 0, -9)))
    # base: two rubber strips that sit on the frame
    for y in (-28, 28):
        P.add("rubber", box((200, 6, 0.8), (-30, y, -hz - 0.3)))
    # markings (no branding): rating label on -y, capacity on top by the square end
    P.tex("label", battery_label("Li-ion BATTERY PACK  ·  E-BIKE FRAME BATTERY",
                                 ("36V ⎓ 13.9Ah  500Wh", "MODEL: EB-500F   CELLS: 10S5P 18650",
                                  "CHARGE ONLY WITH THE ORIGINAL CHARGER  ·  0°C – 40°C")),
          quad((-20, -ys - 0.08, -24), (1, 0, 0), (0, 0, 1), 140, 24), (0, -1, 0))
    P.tex("brand", text_strip(1200, 160, [(0.5, "36 V  ·  500 Wh")], COLORS["batt_cover"], (205, 207, 210)),
          quad((-138, 0, hz + 0.32), (0, 1, 0), (-1, 0, 0), 48, 6.4), (0, 0, 1))
    return P


def ebike_battery_rack():
    """Rear-rack (carrier) e-bike battery, 36 V 418 Wh, 364 x 112 x 74 mm
    (estimated from photos). Flat slab with rail feet underneath; rounded end
    at +x, square end cap at -x with the plug block on top, the contacts in
    the end face and the key lock. Charge LEDs and button on the +y side."""
    P = Parts()
    W, zb, zt = 108.0, -31.0, 31.0  # body width, bottom and top of the body
    side = soften(unary_union([sbox(-170, zb, 150, zt), sbox(-170, zb, 180, zt - 30),
                               Point(150, zt - 30).buffer(30, resolution=32)]), 6)  # rounded +x end
    P.add("rack_dark", pillow_xz(side, W, 8))
    # gunmetal band along the sides and around the rounded end, with a bright upper edge
    band = side.intersection(sbox(-170, -4, 200, 25))
    P.add("gunmetal", pillow_xz(band.buffer(0.3), W + 0.6, 2.5))
    P.add("steel", pillow_xz(side.intersection(sbox(-170, 25, 200, 27)).buffer(0.4), W + 0.8, 1.0))
    # -x end cap, slightly proud of the body, with the plug block on top
    P.add("black", rbox((12, 110, 64), 3, (-176, 0, 0)))
    P.add("black", rbox((16, 84, 10), 2.5, (-174, 0, 32)))
    P.add("dark_grey", rbox((2, 78, 7), 0.8, (-182.4, 0, 32)))
    # contacts in the end face, key lock on the -y side of the cap, charging port cap on +y
    P.add("plastic_black", rbox((1.2, 40, 14), 0.5, (-182.2, 0, -12)))
    for y in (-12, -4, 4, 12):
        P.add("gold", box((0.6, 2.0, 9), (-182.7, y, -12)))
    P.add("chrome", cyl(7.0, 1.2, "y", (-176, -55.3, 8), sec=48))
    P.add("black", box((1.4, 1.2, 7), (-176, -55.9, 8)))
    P.add("rubber", cyl(8.5, 1.4, "y", (-176, 55.3, -6), sec=48))
    # +y side: pill-shaped inset with the on/off button and 5 charge LEDs
    ys = W / 2 + 0.3
    P.add("black", ext_xz(rrect(52, 15, 7.3), 1.0, ys))
    P.groups["black"][-1] = tf(P.groups["black"][-1], (-132, 0, 10))
    P.add("dark_grey", cyl(3.2, 1.2, "y", (-150, ys + 0.3, 10), sec=32))
    for i in range(5):
        P.add("white", cyl(1.3, 0.8, "y", (-138 + 6 * i, ys + 0.3, 10), sec=20))
    # underneath: two rail feet
    for x in (-105, 95):
        P.add("black", rbox((100, 84, 6.5), 1.5, (x, 0, zb - 2.75)))
    # markings (no branding): capacity on +y, rating label on the underside between the feet
    P.tex("brand", text_strip(1200, 160, [(0.5, "36 V  ·  418 Wh")], COLORS["gunmetal"], (225, 227, 230)),
          quad((110, ys + 0.02, 6), (-1, 0, 0), (0, 0, 1), 54, 7.2), (0, 1, 0))
    P.tex("label", battery_label("Li-ion BATTERY PACK  ·  E-BIKE REAR CARRIER",
                                 ("36V ⎓ 11.6Ah  418Wh", "MODEL: RC-418   CELLS: 10S4P 18650",
                                  "CHARGE ONLY WITH THE ORIGINAL CHARGER  ·  0°C – 40°C")),
          quad((-5, 0, zb - 0.05), (1, 0, 0), (0, -1, 0), 84, 15), (0, 0, -1))
    return P


# ------------------------------------------------------------ hand mixer
def hand_mixer():
    """Kitchen hand mixer without its beaters, 190 x 84 x 131 mm (+ cord
    stub). Nose (beater sockets) towards +x, loop handle on top."""
    P = Parts()
    body = soften(Polygon([(-95, -40), (-95, 15), (-70, 22), (40, 22), (80, 10), (95, -15), (92, -38),
                           (80, -45), (-85, -45)]), 9)
    P.add("white", hull(ext_xz(body, 70), ext_xz(body.buffer(-6), 84)))
    handle = soften(Polygon([(-95, 12), (-70, 12), (-66, 58), (25, 60), (28, 15), (56, 15), (52, 70),
                             (45, 86), (-80, 86), (-93, 76)]), 9, 6)
    P.add("white", ext_xz(handle, 30), ext_xz(handle.buffer(-2.5), 36))
    # side vents
    for s_ in (-1, 1):  # grey accent stripe along each side of the housing
        P.add("light_grey", box((150, 0.4, 5), (-12, s_ * 42.05, 8)))
    for s_ in (-1, 1):
        for i in range(7):
            P.add("dark_grey", box((3.0, 0.6, 26), (-80 + i * 7, s_ * 42.1, -10)))
    # speed slider + eject button on top of the handle
    P.add("dark_grey", box((44, 7, 0.6), (-25, 0, 86.1)))
    P.add("red", rbox((9, 12, 6), 1.5, (-38, 0, 88)))
    P.tex("speeds", text_strip(800, 100, [(0.08 + 0.17 * i, str(i)) for i in range(6)], COLORS["white"],
                               (60, 60, 60)), quad((-25, 9, 86.05), (1, 0, 0), (0, 1, 0), 44, 5.5), (0, 0, 1))
    P.add("light_grey", rbox((16, 22, 5), 2, (30, 0, 86.5)))
    P.tex("eject", text_strip(300, 80, [(0.5, "EJECT")], COLORS["light_grey"], (50, 50, 50)),
          quad((30, 0, 89.05), (0, -1, 0), (1, 0, 0), 14, 3.7), (0, 0, 1))
    # underside: the two beater sockets
    for y in (-17, 17):
        P.add("chrome", ring(5.5, 8.5, 2, c=(52, y, -44.2)))
        P.add("black", cyl(5.5, 1, c=(52, y, -44.6), sec=48))
    P.tex("rating", rating_label("HAND MIXER", ("MODEL: HM-350", "220-240V~ 50/60Hz", "350W  ·  5 SPEEDS",
                                               "MADE IN CHINA")), quad((-30, 0, -45.03), (0, 1, 0), (1, 0, 0), 35, 20),
          (0, 0, -1))
    # cord stub with strain relief at the back
    P.add("dark_grey", rev([(0, 0), (7, 0), (6, 10), (4.5, 22), (0, 22)], "x", (-95, 0, -25)))
    P.groups["dark_grey"][-1] = tf(P.groups["dark_grey"][-1], rpy=(0, np.pi, 0))
    P.groups["dark_grey"][-1] = tf(P.groups["dark_grey"][-1], (-190, 0, -50))
    P.add("black", tube([(-115, 0, -25), (-125, 0, -27), (-132, 0, -33)], 3.2))
    return P


# ------------------------------------------------------------ Wi-Fi router
def router():
    """Wi-Fi router, 220 x 140 x 35 mm, two antennas folded flat on top
    (hinges at the back, +y). Ports at the back, LEDs at the front."""
    P = Parts()
    W, D, H = 220.0, 140.0, 35.0
    zt, zb = H / 2, -H / 2
    P.add("plastic_black", loft_rrect([
        (0, 0, zb, W - 6, D - 6, 8), (0, 0, zb + 3, W, D, 11), (0, 0, zt - 4, W, D, 11), (0, 0, zt, W - 8, D - 8, 7)]))
    # top: ventilation slots, glossy front strip with LEDs
    for i in range(13):
        for j in range(4):
            P.add("black", box((9, 2.0, 0.1), (-60 + i * 10, 10 + j * 8, zt + 0.02)))
    P.add("glass", box((150, 18, 0.3), (0, -D / 2 + 16, zt + 0.1)))
    for i, col in enumerate(("green_led", "green_led", "green_led", "grey", "green_led", "green_led", "grey")):
        P.add(col, cyl(1.3, 0.4, c=(-54 + i * 18, -D / 2 + 16, zt + 0.35), sec=24))
    P.tex("icons", text_strip(1500, 90, [((i + 0.5) / 7, t) for i, t in enumerate(
        ("PWR", "INT", "2.4G", "5G", "LAN", "WPS", "USB"))], COLORS["glass"], (150, 150, 155)),
        quad((9, -D / 2 + 9, zt + 0.28), (1, 0, 0), (0, 1, 0), 126, 4.5), (0, 0, 1))
    P.tex("logo", text_strip(1000, 110, [(0.5, "AC1200  DUAL BAND")], COLORS["plastic_black"], (170, 170, 175)),
          quad((0, -20, zt + 0.03), (1, 0, 0), (0, 1, 0), 60, 6.6), (0, 0, 1))
    # antennas: hinge blocks at the back corners, folded forward over the top
    for x in (-88, 88):
        P.add("dark_grey", rbox((16, 14, 12), 3, (x, D / 2 - 7, zt + 3)))
        P.add("chrome", cyl(3, 18, "x", (x, D / 2 - 7, zt + 4.5), sec=32))
        P.add("plastic_black", loft_rrect([(x, -5, zt + 0.5, 12, 128, 4), (x, -5, zt + 7.5, 10, 126, 3.5)]))
    # back panel: WAN (blue), 4 x LAN (yellow), USB, power, reset
    yb = D / 2 + 0.1
    for i, col in enumerate(("blue", "yellow", "yellow", "yellow", "yellow")):
        x = -70 + i * 18
        P.add(col, box((16, 1.2, 13.5), (x, yb, -2)))
        P.add("black", box((12, 1.4, 9), (x, yb + 0.1, -2.5)))
        P.add("gold", box((10, 1.5, 0.8), (x, yb + 0.15, 1.2)))
    P.add("black", box((13, 1.2, 5.5), (30, yb, -2)))
    P.add("black", cyl(4.5, 1.2, "y", (52, yb, -2), sec=32))
    P.add("chrome", cyl(1.0, 1.4, "y", (52, yb + 0.1, -2), sec=16))
    P.add("black", cyl(1.2, 1.2, "y", (68, yb, -2), sec=16))
    P.tex("ports", text_strip(1600, 70, [((x + 82) / 164, t) for x, t in (
        (-70, "WAN"), (-52, "1"), (-34, "2"), (-16, "3"), (2, "4"), (30, "USB"), (52, "12V⎓1A"), (68, "RST"))],
        COLORS["plastic_black"], (175, 175, 180)), quad((-4, yb + 0.05, 9.5), (-1, 0, 0), (0, 0, 1), 164, 3.6), (0, 1, 0))
    # underside: feet, wall-mount keyholes, label
    for x in (-90, 90):
        for y in (-52, 52):
            P.add("rubber", cyl(5, 1, c=(x, y, zb - 0.2), sec=32))
    for x in (-50, 50):
        P.add("black", cyl(4, 0.1, c=(x, 45, zb - 0.02), sec=24), box((3, 8, 0.1), (x, 40, zb - 0.02)))
    P.tex("rating", rating_label("WIRELESS ROUTER", ("MODEL: AC1200-R4  ·  802.11ac", "INPUT: 12V ⎓ 1A",
                                                    "Default Wi-Fi password on sticker", "MADE IN CHINA")),
          quad((0, -10, zb - 0.03), (0, 1, 0), (1, 0, 0), 70, 40), (0, 0, -1))
    return P


# ------------------------------------------------------------ 64-key keyboard
KB_ROWS = [  # (label, width in units) per row, top row (+y) first; 64 keys, 15 u wide
    [("Esc", 1)] + [(c, 1) for c in "1234567890-="] + [("Bksp", 2)],
    [("Tab", 1.5)] + [(c, 1) for c in "QWERTYUIOP[]"] + [("\\", 1.5)],
    [("Caps", 1.75)] + [(c, 1) for c in "ASDFGHJKL;'"] + [("Enter", 2.25)],
    [("Shift", 2.25)] + [(c, 1) for c in "ZXCVBNM,./"] + [("Shift", 1.75), ("↑", 1)],
    [("Ctrl", 1.25), ("Win", 1.25), ("Alt", 1.25), ("", 5.25), ("Alt", 1), ("Fn", 1), ("Ctrl", 1),
     ("←", 1), ("↓", 1), ("→", 1)],
]


def keyboard():
    """64-key (65 %) mechanical keyboard, 296 x 104 x 30 mm. Rows along x,
    top row (Esc) towards +y."""
    P = Parts()
    U = 19.05
    W, D = 15 * U + 10, 5 * U + 9
    z0, z_plate, z_rim = -15.0, -3.0, 3.0
    well = rrect(15 * U + 1, 5 * U + 1, 1.5)
    P.add("dark_grey", ext_xy(rrect(W, D, 5).difference(well), z_rim - z0, z0), ext_xy(well, z_plate - z0, z0))
    P.add("black", ext_xy(well, 0.3, z_plate))
    labels = sorted({l for row in KB_ROWS for l, _ in row if l})
    mods = {"Esc", "Bksp", "Tab", "\\", "Caps", "Enter", "Shift", "Ctrl", "Win", "Alt", "Fn", "↑", "←", "↓", "→"}
    colour = {l: ("red_bright" if l == "Esc" else "dark_grey" if l in mods else "kb_key") for l in labels}
    atlas, uv = make_atlas([(l, l, None, COLORS[colour[l]], (235, 235, 235)) for l in labels])
    v, u, f = [], [], []
    zk0, zk1 = z_plate + 3.5, z_plate + 12.5  # keycap bottom / top
    for r, row in enumerate(KB_ROWS):
        y = (2 - r) * U
        x = -7.5 * U
        for label, w in row:
            cx = x + w * U / 2
            P.add(colour.get(label, "kb_key"), loft_rrect([(cx, y, zk0, w * U - 1.0, U - 1.0, 1.5),
                                                          (cx, y, zk1 - 0.8, w * U - 5.0, U - 5.0, 2.5),
                                                          (cx, y, zk1, w * U - 6.0, U - 6.0, 2.0)]))
            if label:
                lx = cx if w == 1 else x + 0.5 * U + 0.5  # wide keys: legend at their left
                pv, pu, pf = quad((lx, y, zk1 + 0.03), (1, 0, 0), (0, 1, 0), 11, 11, uv[label])
                f += [(a + len(v), b + len(v), c + len(v)) for a, b, c in pf]
                v += list(pv)
                u += list(pu)
            x += w * U
    P.tex("legends", atlas, (v, u, f), (0, 0, 1))
    # back: USB-C port; underside: feet and label
    P.add("black", rbox((9, 1.4, 3.4), 0.6, (-110, D / 2 + 0.1, -9)))
    for x in (-130, 130):
        P.add("rubber", box((24, 8, 1.0), (x, D / 2 - 10, z0 - 0.4)), box((24, 8, 1.0), (x, -D / 2 + 10, z0 - 0.4)))
    P.tex("rating", rating_label("MECHANICAL KEYBOARD", ("MODEL: KB-64  ·  64 KEYS", "5V ⎓ 500mA (USB-C)",
                                                        "HOT-SWAP SWITCHES", "MADE IN CHINA")),
          quad((0, 0, z0 - 0.03), (0, 1, 0), (1, 0, 0), 35, 20), (0, 0, -1))
    return P


def top_z(mesh, x, y):
    """Height of the top surface of a convex mesh above (x, y)."""
    n, p0 = mesh.face_normals, mesh.triangles[:, 0]
    up = n[:, 2] > 1e-6
    n, p0 = n[up], p0[up]
    return float(np.min((np.sum(n * p0, axis=1) - n[:, 0] * x - n[:, 1] * y) / n[:, 2]))


# ------------------------------------------------------------ hedge trimmer
def hedge_trimmer():
    """Handheld cordless hedge/shrub shear with its short blade (no pole or
    extension), 348 x 64 x 80 mm. Blade towards +x."""
    P = Parts()
    body = soften(Polygon([(-170, -20), (-170, 25), (-150, 40), (-40, 45), (0, 30), (15, 10), (15, -20),
                           (0, -35), (-150, -35)]), 12)
    P.add("green", hull(ext_xz(body, 52), ext_xz(body.buffer(-6), 64)))
    # rubber grip panels on both sides, trigger underneath, lock button on top
    for s_ in (-1, 1):
        P.add("rubber", ext_xz(soften(sbox(-150, -18, -70, 22), 6), 1.0, s_ * 32.2))
    P.add("plastic_black", rbox((34, 16, 12), 3, (-55, 0, -36)))
    P.add("red", rbox((16, 12, 6), 2, (-35, 0, 45)))
    for i in range(3):
        P.add("green_led" if i < 2 else "grey", box((4, 2.5, 0.6), (-110 + i * 7, 0, 44.6)))
    P.tex("brand", text_strip(900, 110, [(0.5, "CORDLESS SHRUB SHEAR 3.6V")], COLORS["green"], (235, 240, 235)),
          quad((-80, -32.08, 28), (1, 0, 0), (0, 0, 1), 80, 9.8), (0, -1, 0))
    # USB-C charge port with rubber flap at the back
    P.add("rubber", rbox((1.6, 16, 10), 1, (-170.3, 0, 0)))
    # gear head cover and the two comb blades
    P.add("plastic_black", rbox((44, 46, 16), 4, (22, 0, -1)))
    comb = Point(170, 0).buffer(7).union(sbox(15, -7, 170, 7))
    comb_lo = unary_union([comb] + [sbox(x - 3, -20, x + 3, 20) for x in range(30, 166, 10)])
    comb_hi = unary_union([comb] + [sbox(x - 3, -19, x + 3, 19) for x in range(35, 166, 10)])
    P.add("steel_dark", ext_xy(soften(comb_lo, 1.5), 3.0, -9))
    P.add("steel", ext_xy(soften(comb_hi, 1.5), 3.0, -6))
    for x in (60, 120):
        P.add("chrome", cyl(4, 1.5, c=(x, 0, -2.25), sec=24))
    return P


# ------------------------------------------------------------ wireless headset
def headset():
    """Over-ear wireless headset, 96 x 204 x 201 mm. Ear cups facing each
    other along y, headband up (+z), controls on the +y cup."""
    P = Parts()
    for s_ in (-1, 1):
        y = s_ * 88
        P.add("plastic_black", rev([(0, -13), (46, -13), (48, -9), (48, 9), (45, 13), (0, 13)], "y", (0, y, 0)))
        P.add("dark_grey", cyl(40, 1.2, "y", (0, s_ * 101.4, 0)))
        P.add("red", ring(40, 42, 1.2, "y", (0, s_ * 101.4, 0)))
        P.add("black", torus(35, 11, "y", (0, s_ * 70, 0)))
        P.add("rubber", cyl(28, 1.0, "y", (0, s_ * 64, 0)))
        P.add("dark_grey", tube([(0, s_ * 90, 46), (0, s_ * 90, 64)], 6))  # yoke
    # headband: outer band and inner padding
    a = np.linspace(0, np.pi, 41)
    P.add("dark_grey", tube(np.column_stack([0 * a, 90 * np.cos(a), 62 + 90 * np.sin(a)]), 7))
    a = np.linspace(np.radians(25), np.radians(155), 31)
    P.add("black", tube(np.column_stack([0 * a, 81 * np.cos(a), 62 + 81 * np.sin(a)]), 7.5))
    # controls on the +y cup
    P.add("light_grey", cyl(4, 3, "y", (-30, 102, -25), sec=24))
    P.add("green_led", cyl(1.2, 1, "y", (-38, 101.6, -14), sec=16))
    P.add("rubber", cyl(7, 5, "x", (-46, 90, 10), sec=32))  # volume wheel
    P.tex("logo", text_strip(500, 140, [(0.5, "HS-7")], COLORS["dark_grey"], (200, 200, 205)),
          quad((0, -102.05, 0), (1, 0, 0), (0, 0, 1), 30, 8.4), (0, -1, 0))
    return P


# ------------------------------------------------------------ hair dryer
def hair_dryer():
    """Hair dryer, 2000 W, 210 x 72 x 215 mm (+ cord stub). Nozzle towards
    +x, handle down."""
    P = Parts()
    P.add("dryer", rev([(0, -100), (30, -100), (35, -92), (36, 40), (33, 62), (24, 92), (21, 104), (0, 104)],
                       "x"))
    # rear air intake grille, front nozzle
    P.add("black", cyl(29, 1, "x", (-100.3, 0, 0)))
    for r in (8, 15, 22):
        P.add("light_grey", ring(r, r + 2.5, 1.4, "x", (-100.4, 0, 0)))
    P.add("plastic_black", rev([(0, 0), (21.5, 0), (21.5, 6), (19, 8), (0, 8)], "x", (103, 0, 0)))
    P.add("black", cyl(17, 1, "x", (111, 0, 0)))
    for z in (-8, -3, 2, 7):
        P.add("plastic_black", box((1.5, 30, 1.5), (111.6, 0, z)))
    # handle, switches on its front, hanging loop and cord at the bottom
    P.add("dryer", rev([(0, -150), (17, -150), (19.5, -145), (21, -40), (21, -25), (0, -25)], "z", (-30, 0, 0)))
    P.add("light_grey", rbox((5, 12, 22), 2, (-10, 0, -60)), rbox((5, 12, 16), 2, (-11, 0, -92)))
    P.add("white", cyl(4.5, 3, "x", (-12, 0, -38), sec=24))
    P.add("plastic_black", torus(9, 2.5, "y", (-46, 0, -150)))
    P.add("plastic_black", rev([(0, 0), (7, 0), (6, 10), (4.5, 20), (0, 20)], "-z", (-30, 0, -150)))
    P.add("black", tube([(-30, 0, -168), (-31, 0, -176), (-35, 0, -182)], 3.2))
    P.tex("brand", text_strip(800, 120, [(0.5, "IONIC 2000W")], COLORS["dryer"], (235, 225, 228)),
          quad((-25, -36.05, 8), (1, 0, 0), (0, 0, 1), 46, 6.9), (0, -1, 0))
    return P


# ------------------------------------------------------------ robot vacuum
def robot_vacuum():
    """Robot vacuum cleaner, Ø 340 x 95 mm with its lidar turret. Front
    (bumper, caster) towards +x."""
    P = Parts()
    P.add("white", rev([(0, -45), (163, -45), (170, -38), (170, 30), (166, 38), (158, 40), (0, 40)]))
    P.add("plastic_black", cyl(150, 0.4, c=(0, 0, 40.2)))
    # front bumper (half ring) with its seams
    wedge = Polygon([(0, 0), (300 * np.cos(np.radians(-80)), 300 * np.sin(np.radians(-80))), (300, -300),
                     (300, 300), (300 * np.cos(np.radians(80)), 300 * np.sin(np.radians(80)))])
    P.add("dark_grey", ext_xy(Point(0, 0).buffer(171, 64).difference(Point(0, 0).buffer(166, 64))
                              .intersection(wedge), 66, -38))
    # lidar turret and buttons
    P.add("white", cyl(40, 10, c=(-60, 0, 45.4)))
    P.add("black", ring(39.5, 40.8, 5, c=(-60, 0, 45)))
    P.add("light_grey", cyl(7, 1.2, c=(80, 0, 41), sec=32), cyl(5, 1.2, c=(80, -22, 41), sec=32),
          cyl(5, 1.2, c=(80, 22, 41), sec=32))
    P.add("green_led", ring(7, 8.5, 0.8, c=(80, 0, 41)))
    P.tex("brand", text_strip(900, 110, [(0.5, "ROBOCLEAN S7")], COLORS["plastic_black"], (175, 175, 180)),
          quad((25, 0, 40.45), (0, -1, 0), (1, 0, 0), 60, 7.3), (0, 0, 1))
    # underside: drive wheels, caster, side brush, main brush, charge contacts
    zb = -45.05
    for y in (-115, 115):
        P.add("black", box((80, 32, 0.3), (0, y, zb)))
        P.add("rubber", cyl(30, 22, "y", (0, y, -16)))
    P.add("dark_grey", cyl(11, 12, "y", (135, 0, -38)))
    P.add("black", box((40, 180, 0.3), (-30, 0, zb)))
    P.add("light_grey", cyl(12, 170, "y", (-30, 0, -36)))
    for k in range(3):
        a_ = np.radians(120 * k + 20)
        P.add("black", tube([(105, 80, -46), (105 + 42 * np.cos(a_), 80 + 42 * np.sin(a_), -46.3)], 1.2))
    P.add("grey", cyl(8, 3, c=(105, 80, -45)))
    for y in (-25, 25):
        P.add("chrome", box((18, 8, 0.3), (150, y, zb)))
    P.tex("rating", rating_label("ROBOT VACUUM CLEANER", ("MODEL: RC-S7", "14.4V ⎓ 2600mAh Li-ion",
                                                         "CHARGE: 20V ⎓ 0.6A", "MADE IN CHINA")),
          quad((-90, 0, zb - 0.2), (0, 1, 0), (1, 0, 0), 56, 32), (0, 0, -1))
    return P


# ------------------------------------------------------------ Bluetooth speaker
def speaker():
    """Portable cylindrical Bluetooth speaker, 182 x 73 x 73 mm, lying on its
    side with the axis along x."""
    P = Parts()
    P.add("fabric_blue", cyl(35, 152, "x", sec=96))
    for s_ in (-1, 1):  # rubber end caps with passive radiators
        P.add("rubber", tf(rev([(0, 0), (36.5, 0), (36.5, 12), (34, 15), (0, 15)], "x"),
                           (s_ * 76, 0, 0), (0, 0, 0 if s_ > 0 else np.pi)))
        P.add("dark_grey", cyl(25, 1, "x", (s_ * 91, 0, 0)))
        P.add("chrome", ring(25, 27, 1.2, "x", (s_ * 91, 0, 0)))
        P.add("light_grey", cyl(8, 1.2, "x", (s_ * 91.2, 0, 0)))
    # control strip on top, rubber foot underneath, charge flap
    P.add("rubber", box((112, 14, 3), (0, 0, 34.3)))
    P.tex("buttons", text_strip(1600, 200, [(0.1, "PWR"), (0.3, "−"), (0.5, "▶"), (0.7, "+"), (0.9, "BT")],
                                COLORS["rubber"], (215, 215, 215), size=110),
          quad((0, 0, 35.85), (1, 0, 0), (0, 1, 0), 108, 13.5), (0, 0, 1))
    P.add("rubber", box((120, 18, 3), (0, 0, -34.2)))
    P.add("dark_grey", rbox((1.5, 14, 9), 0.6, (91.4, 0, -18)))
    P.add("chrome", rbox((34, 1.2, 8), 0.5, (0, -35.2, 0)))
    P.tex("logo", text_strip(500, 120, [(0.5, "SOUNDROLL")], COLORS["chrome"], (40, 40, 45)),
          quad((0, -35.85, 0), (1, 0, 0), (0, 0, 1), 32, 7.7), (0, -1, 0))
    return P


# ------------------------------------------------------------ wireless mouse
def mouse():
    """Wireless optical mouse, 115 x 62 x 38 mm. Buttons towards +x."""
    P = Parts()
    shell = loft_rrect([(0, 0, -19, 108, 56, 24), (0, 0, -16, 115, 62, 27), (0, 0, -6, 113, 61, 27),
                        (-4, 0, 5, 100, 56, 24), (-10, 0, 12, 76, 48, 21), (-14, 0, 17, 46, 34, 15),
                        (-15, 0, 19, 20, 16, 7)])
    P.add("dark_grey", shell)
    # button seams, scroll wheel, DPI button, side buttons
    xs = np.linspace(56, 6, 12)
    P.add("black", tube([(x, 0, top_z(shell, x, 0) + 0.05) for x in xs], 0.5, sec=8))
    ys = np.linspace(-25, 25, 12)
    P.add("black", tube([(6, y, top_z(shell, 6, y) + 0.05) for y in ys], 0.5, sec=8))
    zw = top_z(shell, 33, 0)
    P.add("black", ext_xy(rrect(20, 9, 3, 33, 0), 1.0, zw - 1.2))  # wheel slot
    P.add("rubber", tf(ext_xz(star(10, 9.3, 24), 7), (33, 0, zw - 6.5)))  # ribbed scroll wheel
    P.add("dark_grey", rbox((7, 5, 3), 1.2, (14, 0, top_z(shell, 14, 0) - 0.6)))
    for x in (-4, 16):
        P.add("dark_grey", rbox((16, 2, 6), 0.8, (x, 30.4, -4)))
    P.add("green_led", cyl(1.0, 1, c=(-2, 0, top_z(shell, -2, 0) - 0.3), sec=16))
    # underside: PTFE feet, sensor, power switch, label
    zb = -19.05
    P.add("white", box((14, 3, 0.4), (45, 0, zb)), box((14, 3, 0.4), (-45, 0, zb)),
          box((3, 10, 0.4), (0, 18, zb)), box((3, 10, 0.4), (0, -18, zb)))
    P.add("chrome", ring(4, 6, 0.3, c=(8, 0, zb)))
    P.add("red_bright", cyl(1.6, 0.3, c=(8, 0, zb - 0.05), sec=16))
    P.add("black", box((10, 5, 0.3), (-15, 0, zb)))
    P.add("light_grey", box((4, 4, 0.5), (-13, 0, zb - 0.1)))
    P.tex("rating", rating_label("WIRELESS MOUSE", ("MODEL: WM-220", "2.4 GHz  ·  1600 DPI", "1.5V AA x 1",
                                                   "MADE IN CHINA")),
          quad((-30, 0, zb - 0.03), (0, 1, 0), (1, 0, 0), 28, 16), (0, 0, -1))
    return P


def arc_cylinders(centre_yz, R, r, a0, a1, n):
    """n cylinders (radius r) along an arc of radius R in the y-z plane, from
    angle a0 to a1 [deg] (0 = +y), e.g. a headband. Each is 2 mm longer than
    its chord so neighbours overlap."""
    a = np.radians(np.linspace(a0, a1, n + 1))
    p = np.column_stack([centre_yz[0] + R * np.cos(a), centre_yz[1] + R * np.sin(a)])
    out = []
    for p0, p1 in zip(p[:-1], p[1:]):
        dy, dz = p1 - p0
        out.append(("cyl", (0, *((p0 + p1) / 2)), r, float(np.hypot(dy, dz)) + 2, (float(np.arctan2(-dy, dz)), 0, 0)))
    return out


OBJECTS = [
    ("hdd_3_5", '3.5" SATA hard disk drive, 147 x 101.6 x 26.1 mm', 0.62, lambda: hdd(HDD35),
     [((0, 0, 0), (147, 101.6, 26.1))]),
    ("hdd_2_5", '2.5" SATA hard disk drive, 100 x 69.85 x 9.5 mm', 0.11, lambda: hdd(HDD25),
     [((0, 0, 0), (100, 69.85, 9.5))]),
    ("drill", "18V cordless drill/driver with 2Ah battery pack", 1.45, drill,
     [("cyl", (0, 0, 75), 31, 190, "x"), ("cyl", (120, 0, 75), 21, 50, "x"), ((-23, 0, -11), (56, 40, 122)),
      ((-21, 0, -103), (112, 80, 54))]),
    ("tv_remote", "TV remote control, 180 x 50 x 22 mm", 0.11, tv_remote,
     [((0, 0, 0), (180, 50, 22))]),
    ("alarm_clock", "Digital bedside alarm clock with LED display, 140 x 75 x 60 mm", 0.32, alarm_clock,
     [((0, 0, -15), (75, 140, 30)), ((-7.25, 0, 7.5), (60.5, 140, 15)), ((-11.75, 0, 22.5), (51.5, 140, 15))]),
    ("camera", "DSLR camera with 18-55 mm kit lens", 0.95, camera,
     [((-44, 0, 6), (78, 130, 102)), ("cyl", (18.5, 0, -3), 33, 87, "x")]),
    ("calculator", "Solar desk calculator, 145 x 80 x 14 mm", 0.10, calculator,
     [((0, 0, 0), (145, 80, 14))]),
    ("phone_handset", "Cordless DECT landline handset without base, 158 x 50 x 28 mm", 0.13, phone_handset,
     [((0, 0, 1), (158, 50, 28))]),
    ("laptop", 'Closed 14" laptop, 323 x 224 x 18 mm', 1.6, laptop,
     [((0, 0, 0), (323, 224, 18))]),
    ("ebike_battery_tube", "Slim down-tube e-bike battery pack 36 V 482 Wh, 360 x 82 x 70 mm", 2.8,
     ebike_battery_tube, [((0, 0, 0), (360, 82, 70))]),
    ("ebike_battery_frame", "Frame-mounted e-bike battery pack with handle, 36 V 500 Wh, 325 x 92 x 90 mm", 2.6,
     ebike_battery_frame, [((0, 0, 0), (325, 92, 90))]),
    ("ebike_battery_rack", "Rear-rack e-bike battery pack 36 V 418 Wh, 364 x 112 x 74 mm", 2.6,
     ebike_battery_rack, [((-2, 0, 0), (364, 112, 74))]),
    ("hand_mixer", "Kitchen hand mixer without beaters, 350 W, 190 x 84 x 131 mm", 0.95, hand_mixer,
     [((0, 0, -11.5), (190, 84, 67)), ((-14, 0, 72), (130, 36, 28)), ((-81, 0, 40), (28, 36, 40)),
      ((42, 0, 40), (26, 36, 40))]),
    ("router", "Wi-Fi router with two folded antennas, 220 x 140 x 43 mm", 0.45, router,
     [((0, 0, 0), (220, 140, 35)), ((-88, -3, 21.5), (14, 140, 8)), ((88, -3, 21.5), (14, 140, 8))]),
    ("keyboard", "64-key (65 %) mechanical keyboard, 296 x 104 x 25 mm", 0.62, keyboard,
     [((0, 0, -6), (296, 104, 18)), ((0, 0, 6.5), (286, 96, 7))]),
    ("hedge_trimmer", "Handheld cordless hedge/shrub shear with short blade, 348 x 64 x 80 mm", 0.75,
     hedge_trimmer, [((-77.5, 0, 5), (185, 64, 80)), ((95, 0, -5), (165, 40, 8))]),
    ("headset", "Over-ear wireless headset, 96 x 204 x 201 mm", 0.28, headset,
     [("cyl", (0, -80.2, 0), 48, 42.4, "y"), ("cyl", (0, 80.2, 0), 48, 42.4, "y")]
     + arc_cylinders((0, 62), 86, 10, 0, 180, 7)),
    ("hair_dryer", "Hair dryer, 2000 W, 211 x 72 x 186 mm", 0.55, hair_dryer,
     [("cyl", (-20, 0, 0), 36, 160, "x"), ("cyl", (85.5, 0, 0), 24, 51, "x"),
      ("cyl", (-30, 0, -87.5), 21, 125, "z")]),
    ("robot_vacuum", "Robot vacuum cleaner, 340 mm diameter x 95 mm", 3.0, robot_vacuum,
     [("cyl", (0, 0, -2.5), 170, 85, "z"), ("cyl", (-60, 0, 45.2), 40, 10.4, "z")]),
    ("speaker", "Portable cylindrical Bluetooth speaker, 182 x 73 x 73 mm", 0.55, speaker,
     [("cyl", (0, 0, 0), 36.5, 182, "x")]),
    ("mouse", "Wireless optical mouse, 115 x 62 x 38 mm", 0.09, mouse,
     [((0, 0, -8), (115, 62, 22)), ((-12, 0, 11), (70, 46, 16))]),
]

# Hydroelastic contact: compliant objects, so a grasp holds them with contact
# patches instead of points. 1e7 Pa: electronics are much stiffer than the
# food boxes of DrakeFsm's example (1e6), where the finger pads sank ~6 mm in
# and objects stuck to the gripper or were squeezed out.
# Friction: hard plastic housings (ABS / PC / PP) on plastic or steel,
# mu_static ~0.4-0.5, mu_dynamic ~0.3-0.4. Drake combines two bodies'
# coefficients as 2 mu1 mu2 / (mu1 + mu2).
PROX = """      <drake:proximity_properties>
        <drake:compliant_hydroelastic/>
        <drake:hydroelastic_modulus value="1e7"/>
        <drake:mesh_resolution_hint value="0.01"/>
        <drake:hunt_crossley_dissipation value="3"/>
        <drake:mu_dynamic value="0.4"/>
        <drake:mu_static value="0.5"/>
      </drake:proximity_properties>
"""


# Collision shapes, in mm in the body frame:
#   box:       ((cx, cy, cz), (sx, sy, sz))
#   cylinder:  ("cyl", (cx, cy, cz), radius, length, axis)
#              axis "x" / "y" / "z", or a roll-pitch-yaw tuple turning +z onto the axis
def is_cyl(shape):
    return shape[0] == "cyl"


def axis_rpy(axis):
    return {"x": (0.0, np.pi / 2, 0.0), "y": (-np.pi / 2, 0.0, 0.0), "z": (0.0, 0.0, 0.0)}.get(axis, axis)


def rpy_matrix(rpy):
    """Fixed-axis xyz roll-pitch-yaw (as in URDF and Drake) -> rotation matrix."""
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def shape_pose(shape):
    """(centre [mm], rotation matrix) of a collision shape."""
    if is_cyl(shape):
        return np.array(shape[1], float), rpy_matrix(axis_rpy(shape[4]))
    return np.array(shape[0], float), np.eye(3)


def shape_points(shape, n=48):
    """Points on the shape's outline (box corners, cylinder rims) [mm]."""
    c, R = shape_pose(shape)
    if is_cyl(shape):
        _, _, r, L, _ = shape
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        local = [(r * np.cos(t), r * np.sin(t), z) for t in a for z in (-L / 2, L / 2)]
    else:
        s = np.array(shape[1], float) / 2
        local = [s * [i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    return c + np.array(local) @ R.T


def shape_mass_props(shape):
    """(volume [mm^3], inertia per unit mass about its centre, body axes [mm^2])."""
    c, R = shape_pose(shape)
    if is_cyl(shape):
        _, _, r, L, _ = shape
        vol = np.pi * r * r * L
        I = np.diag([(3 * r * r + L * L) / 12, (3 * r * r + L * L) / 12, r * r / 2])
    else:
        sx, sy, sz = shape[1]
        vol = sx * sy * sz
        I = np.diag([sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy]) / 12
    return vol, R @ I @ R.T


def inertia_from_shapes(mass, shapes):
    """Uniform-density mass properties of a union of shapes (overlaps ignored), in SI."""
    props = [shape_mass_props(sh) for sh in shapes]
    vol = np.array([v for v, _ in props])
    m = mass * vol / vol.sum()
    c = np.array([shape_pose(sh)[0] for sh in shapes]) / 1000
    com = (m[:, None] * c).sum(0) / mass
    I = np.zeros((3, 3))
    for mi, ci, (_, Ii) in zip(m, c, props):
        d = ci - com
        I += mi * Ii / 1e6 + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return com, I


def bounding_radius(shapes):
    """Largest distance from the body origin to the collision geometry [m]."""
    return max(np.linalg.norm(p) for sh in shapes for p in shape_points(sh, 96)) / 1000


def build(name, desc, mass, builder, shapes):
    """shapes: the collision boxes and cylinders (see is_cyl)."""
    P = builder()
    out = os.path.join(MESH_DIR, name)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    visuals, tris = [], 0
    for color, meshes in P.groups.items():
        tris += write_obj(os.path.join(out, f"{color}.obj"), meshes)
        visuals.append((color, COLORS[color]))
    for stem, img, verts, uvs, faces, normal in P.textured:
        img.save(os.path.join(out, f"{stem}.png"))
        write_textured_obj(os.path.join(out, f"{stem}.obj"), f"{stem}.png", verts, uvs, faces, normal)
        visuals.append((stem, None))
        tris += len(faces)

    com, I = inertia_from_shapes(mass, shapes)
    v_xml = ""
    for stem, rgba in visuals:
        mat = "" if rgba is None else (f'\n      <material name="{name}_{stem}"><color rgba="'
                                       + " ".join(f"{x:g}" for x in rgba) + '"/></material>')
        v_xml += (f'    <visual name="{stem}">\n      <origin xyz="0 0 0" rpy="0 0 0"/>\n'
                  f'      <geometry><mesh filename="../meshes/{name}/{stem}.obj"/></geometry>{mat}\n'
                  f"    </visual>\n")
    c_xml = ""
    for i, sh in enumerate(shapes):
        c, _ = shape_pose(sh)
        if is_cyl(sh):
            rpy = axis_rpy(sh[4])
            geom = f'<cylinder radius="{sh[2] / 1000:g}" length="{sh[3] / 1000:g}"/>'
        else:
            rpy = (0, 0, 0)
            geom = f'<box size="{" ".join(f"{x / 1000:g}" for x in sh[1])}"/>'
        c_xml += (f'    <collision name="{name}_collision_{i}">\n'
                  f'      <origin xyz="{" ".join(f"{x / 1000:g}" for x in c)}" '
                  f'rpy="{" ".join(f"{x:.6g}" for x in rpy)}"/>\n'
                  f'      <geometry>{geom}</geometry>\n'
                  f"{PROX}    </collision>\n")
    urdf = f"""<?xml version="1.0" ?>
<!-- {desc}. Generated by tools/gen_ewaste.py: detailed visual meshes,
     box/cylinder collision geometry (kept simple for simulation speed). -->
<robot xmlns:drake="http://drake.mit.edu" name="{name}">
  <link name="{name}">
    <inertial>
      <origin xyz="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" rpy="0 0 0"/>
      <mass value="{mass}"/>
      <inertia ixx="{I[0, 0]:.6g}" ixy="{I[0, 1]:.6g}" ixz="{I[0, 2]:.6g}" iyy="{I[1, 1]:.6g}" iyz="{I[1, 2]:.6g}" izz="{I[2, 2]:.6g}"/>
    </inertial>
{v_xml}{c_xml}  </link>
</robot>
"""
    with open(os.path.join(URDF_DIR, f"{name}.urdf"), "w") as fh:
        fh.write(urdf)
    radius = bounding_radius(shapes)
    print(f"{name:12s} {tris:7d} triangles, {len(visuals):2d} visuals, bounding radius {radius:.4f} m")
    return radius


if __name__ == "__main__":
    only = sys.argv[1:]
    for obj in OBJECTS:
        if not only or obj[0] in only:
            build(*obj)
