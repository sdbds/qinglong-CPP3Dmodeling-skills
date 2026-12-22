"""Example artist pass on the board-derived draft. Coordinates trace the printed front panels."""
from pathlib import Path
import argparse

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator


def load_parts(path):
    parts = {}
    count = 0
    with path.open("r", encoding="ascii") as file:
        for chunk in file.read().split("o ")[1:]:
            name, data = chunk.split("\n", 1)
            points, faces = data.split("\nf ", 1)
            v = np.fromstring(points.replace("v ", ""), sep=" ").reshape(-1, 3)
            f = np.fromstring(faces.replace("f ", ""), sep=" ", dtype=int).reshape(-1, 4)
            parts[name] = (v, f - count - 1)
            count += len(v)
    return parts


class Traces:
    def __init__(self, parts, x, y, scale):
        self.parts, self.cx, self.top, self.scale = parts, x, y, scale
        self.surfaces = {}

    def front(self, parent, x, y):
        # Sample the sculpted mesh, not a plane through the image. Each trace
        # follows its own layer even where the final projection is occluded.
        if parent not in self.surfaces:
            v = self.parts[parent][0]
            u = np.rint(self.cx + self.scale * v[:, 0]).astype(int)
            w = np.rint(self.top + self.scale * (1.68 - v[:, 1])).astype(int)
            surface = np.full((w.max() + 1, u.max() + 1), -np.inf)
            np.maximum.at(surface, (w, u), v[:, 2])
            surface = ndi.maximum_filter(surface, size=7)
            nearest = ndi.distance_transform_edt(~np.isfinite(surface), return_distances=False, return_indices=True)
            self.surfaces[parent] = ndi.gaussian_filter(surface[tuple(nearest)], 2.2)
        return ndi.map_coordinates(self.surfaces[parent], (y, x), order=1, mode="nearest")

    def sweep(self, parent, name, trace, thickness, lift=0):
        # Each board-space (x,y,half-width) sample controls an editable quad loop.
        data = np.array(trace, dtype=float)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(data[:, :2], axis=0), axis=1))]
        n = max(10, int(arc[-1] / 1.6))
        x, y, radius = PchipInterpolator(arc, data)(np.linspace(0., arc[-1], n)).T
        dx, dy = np.gradient(x), np.gradient(y)
        width = radius / np.maximum(np.hypot(dx, dy), .001)
        angle = np.arange(12) * (np.pi / 6)
        u = x[:, None] - (width * dy)[:, None] * np.cos(angle)
        v = y[:, None] + (width * dx)[:, None] * np.cos(angle)
        z = self.front(parent, u, v) + .001 * (lift + thickness * np.minimum(1, radius[:, None] / 2) * np.sin(angle))
        points = np.stack(((u - self.cx) / self.scale, 1.68 - (v - self.top) / self.scale, z), axis=2)
        self.parts[name] = tube_mesh(points)


def tube_mesh(points):
    n = len(points)
    rings = np.arange(n * 12).reshape(n, 12)
    nexts = np.roll(rings, -1, axis=1)
    quads = np.stack((rings[:-1], rings[1:], nexts[1:], nexts[:-1]), axis=2).reshape(-1, 4)
    tips = [points[0].mean(axis=0), points[-1].mean(axis=0)]
    caps = []
    for i, row in enumerate([rings[0], rings[-1, ::-1]]):
        caps.extend([[row[j], row[j+1], row[(j+2) % 12], n*12 + i] for j in range(0, 12, 2)])
    return np.vstack([points.reshape(-1, 3), tips]), np.vstack([quads, caps])


def profile(parts):
    # Pin the exposed midline to the profile where the smoothed field lost the nose.
    face = parts["Face"][0]
    unit = 354 / .2567
    y = 202 + unit * (1.68 - face[:, 1])
    trace = [(417,802),(440,805),(455,801),(467,792),(474,782),(482,788),
             (497,798),(506,798),(511,805),(516,805),(521,809),(549,816),(555,824)]
    rows, side_x = np.array(trace).T
    measured = np.array([face[np.abs(y-row) < 2.5, 2].max() for row in rows])
    shift = PchipInterpolator(rows, (951-side_x)/unit - measured)(np.clip(y, rows[0], rows[-1]))
    front = np.clip((face[:, 2] - .055) / .035, 0, 1)
    falloff = np.exp(-.5 * (face[:, 0] / .006)**2) * np.exp(-.5 * ((y-472)/22)**2)
    face[:, 2] += .38 * front * falloff * shift
    parts["Ear_L"][0][:, 0] += .006
    lock = parts["Hair_Side_R"][0]
    lock[:, 2] -= .028 * np.clip((1.485 - lock[:, 1]) / .12, 0, 1)
    arm = parts["UpperArm_L"][0]
    arm[:, 2] -= .078 * np.clip((arm[:, 0] - .155) / .116, 0, 1)
    parts["Skirt_Ribbon"][0][:, 2] += .091


def correct_side_envelope(parts, folder):
    # Residual drift is most visible at the legs. Warp the mesh once, in world Z,
    # toward the mean of both side contours; do not change any reference camera.
    factor = 794 / 1.68
    def bounds(y, z):
        low, high = np.full(864, np.inf), np.full(864, -np.inf)
        np.minimum.at(low, y, z)
        np.maximum.at(high, y, z)
        valid = np.flatnonzero(np.isfinite(low))
        return np.array([np.interp(np.arange(864), valid, v[valid]) for v in (low, high)])

    profiles = []
    for name, sign in (("left", -1), ("right", 1)):
        with Image.open(folder / f"body_{name}.png") as image:
            y, x = np.where(np.asarray(image.getchannel("A")) > 0)
        profiles.append(bounds(y, (x - 432) * sign / factor))
    target = np.mean(profiles, axis=0)
    vertices = np.vstack([v for v, _ in parts.values()])
    rows = (1.68 - vertices[:, 1]) * factor + 35
    old = bounds(np.rint(rows).astype(int), vertices[:, 2])
    shift = ndi.gaussian_filter1d((target - old).mean(axis=0), 19)
    ratio = np.ptp(target, axis=0) / np.maximum(.04, np.ptp(old, axis=0))
    stretch = ndi.gaussian_filter1d(np.clip(ratio, .78, 1.21) - 1, 19)
    mid = ndi.gaussian_filter1d(old.mean(axis=0), 19)
    for v, _ in parts.values():
        y = (1.68 - v[:, 1]) * factor + 35
        d, k, center = [np.interp(y, np.arange(864), x) for x in (shift, stretch, mid)]
        v[:, 2] += np.clip((y-155)/26, 0, 1) * (d + (v[:, 2] - center)*k)


def fingers(parts, side, sign):
    # Fingers behind the palm are unresolved in the four projections. This fan
    # is an explicit artist correction, not part of the normal-fitting score.
    palm = parts["Hand_" + side][0]
    u = sign * palm[:, 0]
    t = np.clip((u - .575) / .11, 0, 1)
    palm[:, 0] -= sign * .058 * np.clip((u - .6) / .12, 0, 1)
    palm[:, 1] += t * (.005 - .50 * (palm[:, 1] - 1.318))
    palm[:, 2] += t * .42 * (palm[:, 2] + .052)
    angle = np.arange(12) * (np.pi/6)
    s = np.linspace(0, 1, 12)
    r = np.interp(s, [0, .15, .54, .90, 1], [.36, 1, .87, .63, .12]) * .009
    for i, (length, start, spread, drop) in enumerate([
            (.080, -.021,-.014,.005), (.094,-.007,-.005,.003), (.098,.008,.007,.006),
            (.090,.022,.019,.009), (.062,.023,.045,-.021)]):
        x = sign * ((.603 if i == 4 else .625) + s * length)
        y = 1.32 + s*drop - .004*np.sin(s*np.pi)
        z = -.052 + start + s*spread
        points = np.stack([np.broadcast_to(x[:,None], (12,12)), y[:,None] - sign*r[:,None]*np.cos(angle),
                           z[:,None] + r[:,None]*np.sin(angle)], axis=-1)
        parts[f"Finger_{i}_{side}"] = tube_mesh(points)


def refine(parts):
    profile(parts)
    face = Traces(parts, 401, 202, 354 / .2567)
    for side, sign in (("L", 1), ("R", -1)):
        def line(name, trace, depth, offset=0):
            face.sweep("Face", name + "_" + side, [(401 + sign*x, y, r) for x, y, r in trace], depth, offset)
        line("Eye", [(20,444,1),(29,442,7),(46,441,13),(57,439,13),(68,436,8),(76,432,1)], 3.4, -.6)
        line("Eye_Iris", [(49,428,.5),(49,432,9),(49,440,12),(49,449,9),(49,453,.5)], 1.35, 2.35)
        line("Eye_Pupil", [(49,433,.4),(49,436,3.7),(49,440,4.6),(49,446,.5)], .85, 3.4)
        line("Lash_Upper", [(18,445,.4),(28,435,1.9),(42,428,3.1),(58,426,4.3),(72,428,3.5),(86,422,.5)], 1.65, 1.1)
        line("Lash_Tip", [(66,427,1.8),(75,424,1.4),(80,418,.35)], 1.2, .6)
        line("Lash_Lower", [(36,453,.3),(51,455,.65),(64,451,1.05),(73,442,.45)], 1, .3)
        line("Brow", [(19,416,.55),(39,408,1.8),(56,405,2),(72,406,.35)], 1.25, .25)
    face.sweep("Face", "Mouth", [(378,516,.2),(394,514,1.3),(406,514,1.2),(422,516,.25)], .9, .25)
    face.sweep("Ear_L", "Ear_Rim", [(490,447,.8),(504,428,3.7),(513,430,3.4),(511,454,3.1),(498,468,.4)], 1.7)

    torso = Traces(parts, 501, 798, 794 / 1.68)
    for side, sign in (("L", 1), ("R", -1)):
        fingers(parts, side, sign)
        def line(parent, name, trace, depth, lift=0):
            torso.sweep(parent, name + "_" + side, [(501 + sign*x, y, r) for x, y, r in trace], depth, lift)
        line("Top", "Chest_Strap", [(0,963,2.4),(27,953,3),(63,963,3),(75,968,2)], 3)
        line("Top", "Top_Trim", [(21,932,2),(31,960,4),(39,982,3.5),(22,1013,3),(5,1030,2)], 3.6)
        line("Top", "Chest_Band", [(0,1031,5),(18,1028,5),(47,1023,4)], 4)
        line("Outerwear", "Coat_Piping", [(100,941,2),(62,1020,4),(59,1056,4),(86,1131,4),(112,1201,1)], 3.7)
        line("Sleeve_" + side, "Cuff", [(251,942,3),(259,965,6),(258,990,4)], 4)
        line("Shoe_" + side, "Sole", [(10,1579,3),(31,1582,4),(57,1578,3)], 4)
        for i in range(3):
            line("Shoe_" + side, "Lace" + str(i), [(21,1518+i*11,1),(33,1527+i*11,2.7),(45,1518+i*11,1)], 3)
    torso.sweep("Body", "Choker", [(484,922,3),(501,925,4),(517,922,3)], 3)
    torso.sweep("Belt", "Buckle", [(485,1092,2),(489,1101,7),(488,1110,3)], 5, 2)
    torso.sweep("Leg_L", "Leg_Strap", [(512,1203,3),(535,1207,5),(559,1205,4)], 3.2)
    torso.sweep("Leg_L", "Leg_Strap_Lower", [(514,1228,2),(538,1214,3.4),(558,1207,2)], 3)
    for i, x in enumerate((428,452,477,522,546,573)):
        torso.sweep("Skirt", "Skirt_Fold_" + str(i), [(500+.72*(x-500),1111,2),(x,1165,5),(x+2,1184,2)], 4)
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    folder = parser.parse_args().workspace / "build/normal_draft"
    parts = refine(load_parts(folder / "sculpt.obj"))
    correct_side_envelope(parts, folder.parents[1] / "views")
    with (folder / "refined.obj").open("w", encoding="ascii") as file:
        offset = 1
        for name, (v, f) in parts.items():
            file.write(f"o {name}\n")
            np.savetxt(file, v, fmt="v %.8f %.8f %.8f")
            np.savetxt(file, f + offset, fmt="f %d %d %d %d")
            offset += len(v)


if __name__ == "__main__":
    main()
