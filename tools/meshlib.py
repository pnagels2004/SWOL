"""Small procedural-mesh toolkit used by gen_ewaste.py.

All builders take/return trimesh.Trimesh in millimetres; the writer converts
to metres. Conventions: primitives are built along +z and re-oriented with
`orient`, profiles in a plane are extruded with the ext_* helpers.
"""

import os

import numpy as np
import trimesh
from shapely.geometry import Polygon, box as sbox

TAU = 2 * np.pi
_T = trimesh.transformations


# ---------------------------------------------------------------- transforms
def tf(m, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    """Apply a Drake-style (fixed-axis xyz) roll-pitch-yaw + translation."""
    M = _T.euler_matrix(*rpy, "sxyz")
    M[:3, 3] = xyz
    m = m.copy()
    m.apply_transform(M)
    return m


def orient(m, axis):
    """Rotate a mesh built along +z so that axis points along x, y or z."""
    if axis == "x":
        return tf(m, rpy=(0, np.pi / 2, 0))
    if axis == "y":
        return tf(m, rpy=(-np.pi / 2, 0, 0))
    if axis == "-x":
        return tf(m, rpy=(0, -np.pi / 2, 0))
    if axis == "-y":
        return tf(m, rpy=(np.pi / 2, 0, 0))
    return m


# ---------------------------------------------------------------- primitives
def box(size, c=(0, 0, 0)):
    return tf(trimesh.creation.box(size), c)


def cyl(r, h, axis="z", c=(0, 0, 0), sec=64):
    return tf(orient(trimesh.creation.cylinder(r, h, sections=sec), axis), c)


def sphere(r, c=(0, 0, 0), sub=3):
    return tf(trimesh.creation.icosphere(sub, r), c)


def rbox(size, r, c=(0, 0, 0), sub=2):
    """Box with all edges rounded (convex hull of 8 corner spheres)."""
    s = np.asarray(size, float) / 2 - r
    sph = trimesh.creation.icosphere(sub, r).vertices
    pts = [sph + s * np.array([i, j, k]) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    return tf(trimesh.convex.convex_hull(np.vstack(pts)), c)


def hull(*meshes):
    return trimesh.convex.convex_hull(np.vstack([m.vertices for m in meshes]))


def rev(profile, axis="z", c=(0, 0, 0), sec=96):
    """Revolve a (radius, height) polyline about +z, then orient/translate."""
    m = trimesh.creation.revolve(np.asarray(profile, float), sections=sec)
    return tf(orient(m, axis), c)


def ring(r_in, r_out, h, axis="z", c=(0, 0, 0), sec=96):
    p = [(r_in, -h / 2), (r_out, -h / 2), (r_out, h / 2), (r_in, h / 2), (r_in, -h / 2)]
    return rev(p, axis, c, sec)


def torus(R, r, axis="z", c=(0, 0, 0), sec=96, tube_sec=24):
    m = trimesh.creation.torus(R, r, major_sections=sec, minor_sections=tube_sec)
    return tf(orient(m, axis), c)


def tube(path, r, sec=24, caps=True):
    """Sweep a circle of radius r along a 3D polyline (parallel-transport frame)."""
    path = np.asarray(path, float)
    n = len(path)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    ref = np.array([0, 0, 1.0]) if abs(t[0][2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(t[0], ref)
    u /= np.linalg.norm(u)
    us = [u]
    for i in range(1, n):
        u = us[-1] - np.dot(us[-1], t[i]) * t[i]
        us.append(u / np.linalg.norm(u))
    a = np.linspace(0, TAU, sec, endpoint=False)
    verts, faces = [], []
    for i in range(n):
        v = np.cross(t[i], us[i])
        verts.append(path[i] + r * (np.outer(np.cos(a), us[i]) + np.outer(np.sin(a), v)))
    verts = np.vstack(verts)
    for i in range(n - 1):
        for j in range(sec):
            a0, a1 = i * sec + j, i * sec + (j + 1) % sec
            b0, b1 = a0 + sec, a1 + sec
            faces += [[a0, a1, b1], [a0, b1, b0]]
    m = trimesh.Trimesh(verts, faces, process=False)
    if caps:
        m = trimesh.util.concatenate([m, sphere(r, path[0], 2), sphere(r, path[-1], 2)])
    m.fix_normals()
    return m


# ---------------------------------------------------------------- 2D -> 3D
def rrect(sx, sy, r, cx=0, cy=0):
    p = sbox(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2)
    return p.buffer(-r, join_style=2).buffer(r, resolution=12) if r > 0 else p


def soften(poly, r_convex, r_concave=0.0):
    """Round the convex (and optionally concave) corners of a polygon."""
    if r_concave > 0:
        poly = poly.buffer(r_concave, resolution=12).buffer(-r_concave, resolution=12)
    return poly.buffer(-r_convex, join_style=2).buffer(r_convex, resolution=12)


def star(r_out, r_in, n):
    """Knurled / ridged disc outline with n rounded teeth."""
    a = np.linspace(0, TAU, 8 * n, endpoint=False)
    rr = r_in + (r_out - r_in) * (0.5 + 0.5 * np.cos(n * a)) ** 0.6
    return Polygon(np.c_[rr * np.cos(a), rr * np.sin(a)])


def ext_xy(poly, h, z0=0.0):
    """Extrude an outline in the x-y plane over z in [z0, z0 + h]."""
    return tf(trimesh.creation.extrude_polygon(poly, h), (0, 0, z0))


def ext_xz(poly, w, yc=0.0):
    """Extrude an outline drawn in (x, z) symmetric about y = yc, width w."""
    m = trimesh.creation.extrude_polygon(poly, w)
    M = np.eye(4)
    M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    m.apply_transform(M)
    return tf(m, (0, yc + w / 2, 0))


def ext_yz(poly, d, xc=0.0):
    """Extrude an outline drawn in (y, z) symmetric about x = xc, depth d."""
    m = trimesh.creation.extrude_polygon(poly, d)
    M = np.eye(4)
    M[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    m.apply_transform(M)
    return tf(m, (xc - d / 2, 0, 0))


def loft_rrect(sections):
    """Convex hull through rounded-rectangle sections [(cx, cy, z, sx, sy, r)]."""
    pts = []
    for cx, cy, z, sx, sy, r in sections:
        xy = np.asarray(rrect(sx, sy, r, cx, cy).exterior.coords)
        pts.append(np.c_[xy, np.full(len(xy), z)])
    return trimesh.convex.convex_hull(np.vstack(pts))


# ---------------------------------------------------------------- shading
def smooth(m, angle_deg=35.0):
    """Split vertices at creases sharper than angle_deg; smooth elsewhere."""
    m = m.copy()
    m.merge_vertices()
    fn = m.face_normals
    area = m.area_faces
    cos_t = np.cos(np.radians(angle_deg))
    vf = m.vertex_faces  # (V, k) padded with -1
    F = m.faces
    verts = m.vertices[F.reshape(-1)]
    normals = np.zeros_like(verts)
    for c in range(3):
        nb = vf[F[:, c]]  # (F, k)
        valid = nb >= 0
        nbn = fn[np.where(valid, nb, 0)]  # (F, k, 3)
        w = area[np.where(valid, nb, 0)] * valid
        w = w * (np.einsum("fkd,fd->fk", nbn, fn) > cos_t)
        n = np.einsum("fk,fkd->fd", w, nbn)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        normals[c::3] = n
    out = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), process=False)
    out._smooth_normals = normals
    return out


# ---------------------------------------------------------------- writers
def write_obj(path, meshes, angle_deg=35.0):
    """Write meshes (mm) as one OBJ (m) with per-vertex normals."""
    vs, ns, fs, off = [], [], [], 0
    for m in meshes:
        s = m if hasattr(m, "_smooth_normals") else smooth(m, angle_deg)
        vs.append(s.vertices / 1000.0)
        ns.append(s._smooth_normals)
        fs.append(s.faces + off + 1)
        off += len(s.vertices)
    v, n, f = np.vstack(vs), np.vstack(ns), np.vstack(fs)
    with open(path, "w") as fh:
        fh.write("# generated by gen_ewaste.py\n")
        fh.write("".join(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v))
        fh.write("".join(f"vn {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in n))
        fh.write("".join(f"f {a}//{a} {b}//{b} {c}//{c}\n" for a, b, c in f))
    return len(f)


def write_textured_obj(path, png_name, verts, uvs, faces, normal):
    """Write a flat textured patch (verts in mm) with its .mtl next to it."""
    base = os.path.splitext(os.path.basename(path))[0]
    mtl = base + ".mtl"
    with open(os.path.join(os.path.dirname(path), mtl), "w") as fh:
        fh.write(f"newmtl {base}\nKa 1 1 1\nKd 1 1 1\nKs 0.1 0.1 0.1\nNs 20\nd 1\nillum 2\nmap_Kd {png_name}\n")
    with open(path, "w") as fh:
        fh.write(f"# generated by gen_ewaste.py\nmtllib {mtl}\n")
        fh.write("".join(f"v {a/1000:.6f} {b/1000:.6f} {c/1000:.6f}\n" for a, b, c in verts))
        fh.write("".join(f"vt {u:.5f} {v:.5f}\n" for u, v in uvs))
        fh.write("vn {:.4f} {:.4f} {:.4f}\n".format(*normal))
        fh.write(f"usemtl {base}\n")
        fh.write("".join(f"f {a+1}/{a+1}/1 {b+1}/{b+1}/1 {c+1}/{c+1}/1\n" for a, b, c in faces))


def quad(center, u_axis, v_axis, su, sv, uv_box=(0, 0, 1, 1)):
    """A rectangle patch: returns verts, uvs, faces (two triangles)."""
    c, u, v = (np.asarray(x, float) for x in (center, u_axis, v_axis))
    u0, v0, u1, v1 = uv_box
    verts = [c - u * su / 2 - v * sv / 2, c + u * su / 2 - v * sv / 2,
             c + u * su / 2 + v * sv / 2, c - u * su / 2 + v * sv / 2]
    uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    return verts, uvs, [(0, 1, 2), (0, 2, 3)]


def disc(center, u_axis, v_axis, r, n=96):
    c, u, v = (np.asarray(x, float) for x in (center, u_axis, v_axis))
    a = np.linspace(0, TAU, n, endpoint=False)
    verts = [c] + [c + r * (np.cos(t) * u + np.sin(t) * v) for t in a]
    uvs = [(0.5, 0.5)] + [(0.5 + 0.5 * np.cos(t), 0.5 + 0.5 * np.sin(t)) for t in a]
    faces = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    return verts, uvs, faces


def pillow_xz(poly, w, r, n=320, steps=6):
    """Extrude an (x, z) outline symmetric about y = 0 over width w, with all
    edges around both faces rounded by r (the outline may be concave, as long
    as its concave radii exceed r). Faces at y = +-w/2."""
    poly = orient_ccw(poly)
    ext = poly.exterior
    pts = np.array([ext.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n, endpoint=False)])
    tng = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    tng /= np.linalg.norm(tng, axis=1)[:, None]
    nrm = np.c_[tng[:, 1], -tng[:, 0]]  # outward for a CCW outline
    rings = []
    for s in (-1, 1):
        for th in np.linspace(0, np.pi / 2, steps):
            th = th if s > 0 else np.pi / 2 - th
            p = pts - r * (1 - np.cos(th)) * nrm
            rings.append(np.c_[p[:, 0], np.full(n, s * (w / 2 - r + r * np.sin(th))), p[:, 1]])
    verts = np.vstack(rings)
    faces = []
    for k in range(len(rings) - 1):
        a, b = k * n, (k + 1) * n
        for j in range(n):
            j1 = (j + 1) % n
            faces += [[a + j, a + j1, b + j1], [a + j, b + j1, b + j]]
    side = trimesh.Trimesh(verts, faces, process=False)
    # orient the side faces outwards
    if np.mean(np.einsum("ij,ij->i", side.face_normals[: 2 * n: 2][:, [0, 2]], nrm[: n])) < 0:
        side.invert()
    caps = []
    for s, ring_ in ((-1, rings[0]), (1, rings[-1])):
        v2, f = trimesh.creation.triangulate_polygon(Polygon(ring_[:, [0, 2]]).buffer(0))
        cap = trimesh.Trimesh(np.c_[v2[:, 0], np.full(len(v2), s * w / 2), v2[:, 1]], f, process=False)
        if np.mean(cap.face_normals[:, 1]) * s < 0:
            cap.invert()
        caps.append(cap)
    return trimesh.util.concatenate([side] + caps)


def orient_ccw(poly):
    from shapely.geometry.polygon import orient
    return orient(poly, 1.0)
