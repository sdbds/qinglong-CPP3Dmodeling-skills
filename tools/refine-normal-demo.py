"""Example artist pass on the head-only board-derived draft. Coordinates trace the printed head front panel."""
from pathlib import Path
import argparse

import numpy as np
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
            if not len(v):
                raise ValueError(f"Empty parent mesh: {parent}")
            u = np.rint(self.cx + self.scale * v[:, 0]).astype(int)
            w = np.rint(self.top + self.scale * (1.68 - v[:, 1])).astype(int)
            w0, u0 = min(0, int(w.min())), min(0, int(u.min()))
            surface = np.full((int(w.max()) - w0 + 1, int(u.max()) - u0 + 1), -np.inf)
            np.maximum.at(surface, (w - w0, u - u0), v[:, 2])
            surface = ndi.maximum_filter(surface, size=7)
            nearest = ndi.distance_transform_edt(~np.isfinite(surface), return_distances=False, return_indices=True)
            self.surfaces[parent] = (ndi.gaussian_filter(surface[tuple(nearest)], 2.2), w0, u0)
        grid_z, w0, u0 = self.surfaces[parent]
        return ndi.map_coordinates(grid_z, (np.asarray(y) - w0, np.asarray(x) - u0), order=1, mode="nearest")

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


def _resolve_face_name(parts):
    if "Face" in parts:
        return "Face"
    if "Head" in parts:
        return "Head"
    raise KeyError("Expected 'Face' or 'Head' mesh in draft OBJ")


def profile(parts, face_name=None):
    # Pin the exposed midline to the profile where the smoothed field lost the nose.
    face_name = face_name or _resolve_face_name(parts)
    face = parts[face_name][0]
    if len(face):
        unit = 354 / .2567
        y = 202 + unit * (1.68 - face[:, 1])
        trace = [(417,802),(440,805),(455,801),(467,792),(474,782),(482,788),
                 (497,798),(506,798),(511,805),(516,805),(521,809),(549,816),(555,824)]
        valid_rows, valid_deltas = [], []
        y_min, y_max = float(y.min()), float(y.max())
        for row, sx in trace:
            band = np.abs(y - row) < 2.5
            if band.any():
                z_max = float(face[band, 2].max())
            elif y_min <= row <= y_max:
                z_max = float(face[int(np.argmin(np.abs(y - row))), 2])
            else:
                continue
            valid_rows.append(float(row))
            valid_deltas.append((951 - sx) / unit - z_max)
        if len(valid_rows) >= 2:
            rows_arr = np.asarray(valid_rows)
            shift = PchipInterpolator(rows_arr, np.asarray(valid_deltas))(np.clip(y, rows_arr[0], rows_arr[-1]))
        elif len(valid_rows) == 1:
            shift = valid_deltas[0]
        else:
            shift = 0.0
        front = np.clip((face[:, 2] - .055) / .035, 0, 1)
        falloff = np.exp(-.5 * (face[:, 0] / .006)**2) * np.exp(-.5 * ((y-472)/22)**2)
        face[:, 2] += .38 * front * falloff * shift
    if "Ear_L" in parts:
        parts["Ear_L"][0][:, 0] += .006
    if "Hair_Side_R" in parts:
        lock = parts["Hair_Side_R"][0]
        lock[:, 2] -= .028 * np.clip((1.485 - lock[:, 1]) / .12, 0, 1)


def refine(parts):
    face_name = _resolve_face_name(parts)
    profile(parts, face_name)
    face = Traces(parts, 401, 202, 354 / .2567)
    for side, sign in (("L", 1), ("R", -1)):
        def line(name, trace, depth, offset=0):
            face.sweep(face_name, name + "_" + side, [(401 + sign*x, y, r) for x, y, r in trace], depth, offset)
        line("Eye", [(20,444,1),(29,442,7),(46,441,13),(57,439,13),(68,436,8),(76,432,1)], 3.4, -.6)
        line("Eye_Iris", [(49,428,.5),(49,432,9),(49,440,12),(49,449,9),(49,453,.5)], 1.35, 2.35)
        line("Eye_Pupil", [(49,433,.4),(49,436,3.7),(49,440,4.6),(49,446,.5)], .85, 3.4)
        line("Lash_Upper", [(18,445,.4),(28,435,1.9),(42,428,3.1),(58,426,4.3),(72,428,3.5),(86,422,.5)], 1.65, 1.1)
        line("Lash_Tip", [(66,427,1.8),(75,424,1.4),(80,418,.35)], 1.2, .6)
        line("Lash_Lower", [(36,453,.3),(51,455,.65),(64,451,1.05),(73,442,.45)], 1, .3)
        line("Brow", [(19,416,.55),(39,408,1.8),(56,405,2),(72,406,.35)], 1.25, .25)
    face.sweep(face_name, "Mouth", [(378,516,.2),(394,514,1.3),(406,514,1.2),(422,516,.25)], .9, .25)
    if "Ear_L" in parts:
        face.sweep("Ear_L", "Ear_Rim", [(490,447,.8),(504,428,3.7),(513,430,3.4),(511,454,3.1),(498,468,.4)], 1.7)
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    folder = parser.parse_args().workspace / "build/normal_draft"
    parts = refine(load_parts(folder / "sculpt.obj"))
    with (folder / "refined.obj").open("w", encoding="ascii") as file:
        offset = 1
        for name, (v, f) in parts.items():
            file.write(f"o {name}\n")
            v_arr = np.ascontiguousarray(v, dtype=np.float64)
            for i in range(0, len(v_arr), 4096):
                chunk = v_arr[i:i + 4096]
                file.write(("v %.8f %.8f %.8f\n" * len(chunk)) % tuple(chunk.reshape(-1).tolist()))
            f_arr = np.ascontiguousarray(f + offset, dtype=np.int64)
            for i in range(0, len(f_arr), 4096):
                chunk = f_arr[i:i + 4096]
                file.write(("f %d %d %d %d\n" * len(chunk)) % tuple(chunk.reshape(-1).tolist()))
            offset += len(v)


if __name__ == "__main__":
    main()
