"""Fit an editable head reference shell to the Stage 2.5 orthographic normals, before Stage 3."""
import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi, sparse
from scipy.sparse.linalg import cg, spsolve

import prepare_reference_normals as priors
from qa_lib.cv.ortho import ortho_depth
from qa_lib.reports import diagnostic, report_outputs

_CG_PARAMS = inspect.signature(cg).parameters
_CG_TOL_KW = "rtol" if "rtol" in _CG_PARAMS else "tol"
_CG_KWARGS = {_CG_TOL_KW: 1e-6, **({"atol": 1e-9} if "atol" in _CG_PARAMS else {})}


OUT = Path("build/normal_draft")
# Image-right and camera-facing axes, in the engine's +Y up, +Z forward coordinates.
CAMERAS = {
    "front": ((1, 0, 0), (0, 0, 1)), "back": ((-1, 0, 0), (0, 0, -1)),
    "left": ((0, 0, -1), (1, 0, 0)), "right": ((0, 0, 1), (-1, 0, 0)),
}


def unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def runs(row):
    transitions = np.flatnonzero(np.diff(row.astype(np.int8), prepend=0, append=0))
    return transitions.reshape(-1, 2)


def sections(horizontal, profile):
    """Round the intersection of registered silhouettes."""
    nx, ny, nz = horizontal.shape[1], len(horizontal), profile.shape[1]
    volume = np.zeros((nx, ny, nz), dtype=bool)
    x, z = np.arange(nx), np.arange(nz)
    if not horizontal.any() or not profile.any():
        raise ValueError("Empty silhouette support")
    for j in np.flatnonzero(horizontal.any(axis=1) & profile.any(axis=1)):
        depth = runs(profile[j])
        lo, hi = max(depth, key=lambda span: span[1] - span[0])
        center = (lo + hi - 1) / 2
        radius = (hi - lo) / 2
        for start, end in runs(horizontal[j]):
            if end - start < 2:
                continue
            xx = x[start:end]
            half = (end - start) / 2
            u = (xx - (start + half - .5)) / half
            rz = radius * np.sqrt(1 - u*u)
            volume[start:end, j, :] = np.abs(z - center) < rz[:, None]
    # Broad support prevents narrow changes in the side silhouette becoming a shelf
    # across an entire cheek when only a single outer shell is available.
    return ndi.gaussian_filter(volume.astype(np.float32), (1, 2.5, 1)) > .5


def region(image, polygon):
    if len(polygon) < 3:
        raise ValueError("A layer contour needs at least three points")
    mask = Image.new("L", image.shape[1::-1])
    ImageDraw.Draw(mask).polygon([tuple(xy) for xy in polygon], fill=1)
    return np.asarray(mask).astype(bool)


def limits(mask):
    start = mask.argmax(axis=1) - .5
    end = mask.shape[1] - mask[:, ::-1].argmax(axis=1) - .5
    valid = np.flatnonzero(mask.any(axis=1))
    if not len(valid):
        raise ValueError("Empty layer projection")
    def smooth(x):
        return ndi.gaussian_filter1d(np.interp(np.arange(len(mask)), valid, x[valid]), .95)
    return smooth((start + end) * .5), smooth((end - start) * .5)


def layer_sections(front, side, layer, opening):
    """Two artist-traced silhouette constraints per layer, not guessed anatomy behind occluders."""
    cx, rx = limits(front)
    cz, rz = limits(side)
    x = np.arange(front.shape[1])
    z = np.arange(side.shape[1])
    if layer.get("axis", "y") == "x":
        cy, ry = limits(front.T)
        u = (np.arange(len(front))[None, :] - cy[:, None]) / ry[:, None]
        center = np.median(cz)
        depth = np.minimum(ry, rz.max())[:, None]
    else:
        u = (x[:, None] - cx) / rx
        center, depth = cz, rz
        if layer["name"] == "Face":
            # A side outline measures the nose and lips on the midline only. Do
            # not revolve their protrusions into horizontal ridges on the cheeks.
            anterior = cz + rz
            broad = ndi.gaussian_filter1d(anterior, max(1, rx.max() * .19))
            offset = (broad - anterior) * (1 - np.exp(-.5 * (u / .125)**2))
            center, depth = cz + .5 * offset, np.maximum(.2, rz + .5 * offset)
    v = (z[None, :] - center[..., None]) / depth[..., None]
    shape = u[:, :, None]**2 + v**2 < 1
    shape &= front.T[:, :, None]
    if layer["name"] != "Face":
        shape &= side[None, :, :]
    if opening is not None:
        cut = cz + layer.get("cut", 0.) * rz
        shape &= ~(opening.T[:, :, None] & (z > cut[:, None]))
    return shape


def quad_shell(volume):
    """One vertex per mixed cell, one outward quad per sign-changing lattice edge."""
    solid = ndi.gaussian_filter(volume.astype(np.float32), .85) > .5
    # Remove ambiguous diagonal contacts before building the dual surface.
    for _ in range(6):
        changed = False
        for axis in range(3):
            plane = np.moveaxis(solid, axis, 0)
            a, b = plane[:, :-1, :-1], plane[:, 1:, :-1]
            c, d = plane[:, :-1, 1:], plane[:, 1:, 1:]
            ambiguous = (a == d) & (b == c) & (a != b)
            if ambiguous.any():
                a[ambiguous] = b[ambiguous] = False
                changed = True
        if not changed:
            break
    labels, count = ndi.label(solid)
    if not count:
        raise ValueError("No connected volume; check the registered silhouettes")
    solid = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    solid = np.pad(solid, 1)
    strides = np.array(solid.strides) // solid.itemsize
    faces = []
    for axis in range(3):
        idx = np.nonzero(np.diff(solid, axis=axis))
        b, c = strides[(axis + 1) % 3], strides[(axis + 2) % 3]
        cells = (strides @ np.array(idx))[:, None] + [0, -b, -b-c, -c]
        inward = ~solid[idx]
        cells[inward] = cells[inward, ::-1]
        faces.append(cells)
    indices, inverse = np.unique(np.concatenate(faces), return_inverse=True)
    points = np.column_stack(np.unravel_index(indices, solid.shape)) - .5
    return points, inverse.reshape(-1, 4)


def adjacency(quads, n):
    a, b = quads.ravel(), np.roll(quads, -1, axis=1).ravel()
    graph = sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    if graph.max() != 1 or (graph != graph.T).nnz:
        raise ValueError("Ambiguous shell connectivity; change sampling resolution")
    return graph


def vertex_normals(points, faces):
    a, b, c, d = points[faces].transpose(1, 0, 2)
    area = np.cross(c - a, d - b)
    normals = np.zeros_like(points)
    for corner in faces.T:
        np.add.at(normals, corner, area)
    return unit(normals)


def visibility(uv, depth, faces=None):
    # One z-buffer for all layers; covered surfaces must not inherit the occluder's normals.
    if faces is None or not len(faces):
        ij = np.rint(uv - uv.min(axis=0)).astype(int)
        buffer = np.full(ij.max(axis=0) + 1, -np.inf)
        np.maximum.at(buffer, tuple(ij.T), depth)
        return depth >= ndi.maximum_filter(buffer, size=3)[tuple(ij.T)] - 1.15
    origin = uv.min(axis=0)
    xy = (uv - origin) * 2 + 1
    ij = np.rint(xy).astype(int)
    shape = tuple((ij.max(axis=0) + 2)[::-1])
    pts = np.column_stack([xy, depth])
    tris = pts[faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)]
    buffer = ortho_depth(tris, shape)
    quads_uv = uv[faces]
    quads_z = depth[faces]
    samples_uv = np.vstack([
        uv,
        quads_uv.mean(axis=1),
        *(0.5 * (quads_uv[:, k] + quads_uv[:, (k + 1) % 4]) for k in range(4)),
    ])
    samples_z = np.concatenate([
        depth,
        quads_z.mean(axis=1),
        *(0.5 * (quads_z[:, k] + quads_z[:, (k + 1) % 4]) for k in range(4)),
    ])
    sij = np.rint((samples_uv - origin) * 2 + 1).astype(int)
    np.maximum.at(buffer, (sij[:, 1], sij[:, 0]), samples_z)
    return depth >= buffer[ij[:, 1], ij[:, 0]] - 1.15


def integrate(points, faces, graph, target, strength):
    """Screened least squares: move real vertices so neighboring edges lie in measured tangent planes."""
    normals = vertex_normals(points, faces)
    a, b = sparse.triu(graph, k=1).nonzero()
    direction = unit(normals[a] + normals[b])
    plane = unit(target[a] + target[b])
    edge = points[b] - points[a]
    slope = -np.sum(plane * edge, axis=1) / np.maximum(.4, np.sum(plane * direction, axis=1))
    delta = direction * np.clip(slope[:, None], -1.1, 1.1)
    rhs = np.zeros_like(points)
    np.add.at(rhs, b, delta)
    np.add.at(rhs, a, -delta)
    # A position term fixes the otherwise unknown integration constant and limits drift.
    diagonal = np.asarray(graph.sum(axis=1)).ravel() + .003 + (1 - strength) * .16
    mat = (sparse.diags(diagonal) - graph).tocsr()
    precond = sparse.diags(1.0 / diagonal)
    cols = []
    fallback = None
    for col in range(rhs.shape[1]):
        sol, info = cg(mat, rhs[:, col], M=precond, **_CG_KWARGS)
        sol = np.atleast_1d(sol)
        if info != 0 or not np.isfinite(sol).all():
            if fallback is None:
                fallback = mat.tocsc()
            sol = np.atleast_1d(spsolve(fallback, rhs[:, col]))
        if not np.isfinite(sol).all():
            raise ValueError("Non-finite fit")
        cols.append(sol)
    return points + np.column_stack(cols)


def sculpt(points, faces, maps, step, top, scale):
    graph = adjacency(faces, len(points))
    degree = np.asarray(graph.sum(axis=1))
    for _ in range(22):
        points = .45 * points + .55 * (graph @ points) / degree
    normals = vertex_normals(points, faces)
    world = points * step
    fused = np.zeros_like(normals)
    weight = np.zeros(len(points))
    hits = {}
    for side, (right, eye) in CAMERAS.items():
        image = maps[side]
        rotation = np.array([right, (0, 1, 0), eye])
        camera = world @ rotation.T
        visible = visibility(camera[:, :2] / step, camera[:, 2] / step, faces)
        coords = [top - camera[:, 1] * scale, image.shape[1] / 2 + camera[:, 0] * scale]
        sample = np.column_stack([ndi.map_coordinates(ch, coords, order=1)
                                  for ch in image.transpose(2, 0, 1)])
        facing = np.maximum(0, normals @ eye)
        confident = visible & (np.linalg.norm(sample, axis=1) > .6) & (sample[:, 2] > .08)
        w = confident * facing ** 3
        hits[side] = int(np.count_nonzero(w > .05))
        fused += w[:, None] * (unit(sample) @ rotation)
        weight += w
    if not all(hits.values()):
        raise ValueError("Every camera needs visible normals; check registration")
    strength = np.clip(weight / .4, 0, 1)
    target = unit(strength[:, None] * unit(fused) + (1 - strength[:, None]) * normals)
    fitted = integrate(points, faces, graph, target, strength)
    fitted = .7 * fitted + .3 * (graph @ fitted) / degree
    if not np.isfinite(fitted).all():
        raise ValueError("Normal integration did not converge")
    stats = {"vertices": len(points), "quads": len(faces), "observations": hits,
             "rms_displacement_mm": float(np.sqrt(np.mean(np.sum((fitted - points)**2, axis=1))) * step * 1000)}
    return world, fitted * step, stats


def registration(config, part="head", image_height=0):
    """Return height, head span (meters), floor ordinate (pixels) and pixels per meter."""
    if part != "head":
        raise ValueError(f"Unsupported part: {part}")
    hh = config["head_height_crown_to_chin_m"]
    if not (np.isfinite(hh) and hh > 0):
        raise ValueError("Invalid heights or reference registration")
    raw_height = config.get("standing_height_m")
    height = max(hh * 4.0, 1.5) if raw_height is None else raw_height
    top = config["head_top_px"]
    bottom = config["head_chin_px"]
    if not (0 < hh < height and np.isfinite(height) and 0 <= top < bottom <= image_height):
        raise ValueError("Invalid heights or reference registration")
    scale = (bottom - top) / hh
    return height, hh, top + height * scale, scale


def build_part(maps, part, config, resolution):
    h_img = maps["front"].shape[0]
    _, hh, pixel_zero, scale = registration(config, part, h_img)
    step = hh / resolution
    masks = {view: image.any(axis=2) for view, image in maps.items()}
    if len({m.shape for m in masks.values()}) != 1 or not all(m.any() for m in masks.values()):
        raise ValueError(f"{part}: expected four registered, same-size foregrounds")

    def extent(sides):
        radius = max(np.abs(np.where(masks[s])[1] - masks[s].shape[1] / 2).max() for s in sides)
        return int(np.ceil(radius / (step * scale))) + 3

    nx, nz = extent(("front", "back")), extent(("left", "right"))
    layers = (config.get("layers") or {}).get("head")
    row_min = float(min(int(np.flatnonzero(m.any(axis=1))[0]) for m in masks.values()))
    row_max = float(max(int(np.flatnonzero(m.any(axis=1))[-1]) + 1 for m in masks.values()))
    if layers:
        poly_ys = [float(pt[1]) for layer in layers for key in ("front", "left", "opening")
                   for pt in (layer.get(key) or ()) if len(pt) >= 2]
        if not all(np.isfinite(poly_ys)):
            raise ValueError("Non-finite layer contour coordinates")
        if poly_ys:
            row_min = min(row_min, min(poly_ys))
            row_max = max(row_max, max(poly_ys) + 1.0)
    margin_px = 3.0 * step * scale
    top_px = float(np.clip(row_min - margin_px, 0.0, float(h_img)))
    bot_px = float(np.clip(row_max + margin_px, top_px, float(h_img)))
    low = (pixel_zero - bot_px) / scale
    high = (pixel_zero - top_px) / scale
    ny = int(np.ceil((high - low) / step)) + 1
    if ny < 3 or (2*nx + 1) * ny * (2*nz + 1) > 64000000:
        raise ValueError("Unreasonable grid; check reference scale or reduce resolution")
    y = low + np.arange(ny) * step

    def support(side, radius):
        sign = sum(CAMERAS[side][0])
        mask = masks[side]
        u = mask.shape[1] / 2 + sign * np.arange(-radius, radius+1) * step * scale
        uv = np.broadcast_arrays((pixel_zero - y * scale)[:, None], u)
        return ndi.map_coordinates(mask.astype(float), uv, order=1)

    groups, points, faces = [], [], []
    offset = 0
    for layer in layers or [{"name": part.title()}]:
        if layers:
            masks["front"] = region(maps["front"], layer["front"])
            masks["left"] = region(maps["left"], layer["left"])
            front = support("front", nx) > .5
            side = support("left", nz) > .5
            opening = None
            if "opening" in layer:
                masks["front"] = region(maps["front"], layer["opening"])
                opening = support("front", nx) > .5
            volume = layer_sections(front, side, layer, opening)
        else:
            front = ndi.gaussian_filter(.65 * support("front", nx) + .35 * support("back", nx), .8) > .5
            side = ndi.gaussian_filter(.5 * support("left", nz) + .5 * support("right", nz), .8) > .45
            volume = sections(front, side)
        boxes = ndi.find_objects(volume.astype(np.uint8), max_label=1)
        if not boxes or not boxes[0]:
            raise ValueError(f"Empty projection for {layer['name']}")
        box = boxes[0]
        begin = np.array([s.start for s in box])
        try:
            p, q = quad_shell(np.pad(volume[box], 2))
        except ValueError as exc:
            raise ValueError(f"{layer['name']}: {exc}") from exc
        points.append(p + begin - 2 + [-nx, low / step, -nz])
        faces.append(q + offset)
        groups.append((layer["name"], len(p), q))
        offset += len(p)
    seed, fitted, stats = sculpt(np.vstack(points), np.vstack(faces), maps, step, pixel_zero, scale)
    stats.update(resolution=resolution, layers=[name for name, _, _ in groups])
    return seed, fitted, groups, stats


def _write_obj_group(file, name, vertices, quads):
    file.write(f"o {name}\n")
    v_arr = np.ascontiguousarray(vertices, dtype=np.float64)
    for i in range(0, len(v_arr), 4096):
        chunk = v_arr[i:i + 4096]
        file.write(("v %.8f %.8f %.8f\n" * len(chunk)) % tuple(chunk.reshape(-1).tolist()))
    f_arr = np.ascontiguousarray(quads, dtype=np.int64)
    for i in range(0, len(f_arr), 4096):
        chunk = f_arr[i:i + 4096]
        file.write(("f %d %d %d %d\n" * len(chunk)) % tuple(chunk.reshape(-1).tolist()))


def run(args, temp):
    inputs = priors.reference_inputs(args.source, args.views_dir)
    evidence = priors.check(args, inputs)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    paths = priors.artifacts(priors.OUT)
    maps = {s: priors.read_normals(paths[f"head_{s}"]) for s in CAMERAS}
    p0, p1, groups, head_stats = build_part(maps, "head", config, args.head_res)
    stats = {"head": head_stats}
    seen = set()
    offset = 1
    with (temp / "seed.obj").open("w", encoding="ascii") as seed, (temp / "sculpt.obj").open("w", encoding="ascii") as fitted:
        start = 0
        for name, count, faces in groups:
            if not name.isascii() or not name.isidentifier() or name in seen:
                raise ValueError("Use unique ASCII mesh names")
            seen.add(name)
            quads = faces + offset
            _write_obj_group(seed, name, p0[start:start + count], quads)
            _write_obj_group(fitted, name, p1[start:start + count], quads)
            start += count
            offset += count
        print("head", stats["head"])
    if priors.check(args, inputs) != evidence or config != json.loads(args.config.read_text(encoding="utf-8-sig")):
        raise ValueError("Reference changed while fitting")
    for name in ("seed.obj", "sculpt.obj"):
        priors.replace_file(temp / name, OUT / name)
    return {"status": "REVIEW", "parts": stats, "registration": config,
            "reference_sha256": evidence["output_sha256"],
            "obj_sha256": {name: priors.sha(OUT / name) for name in ("seed.obj", "sculpt.obj")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--crop", type=int, nargs=4)
    parser.add_argument("--views-dir", type=Path, default=Path("views"))
    parser.add_argument("--config", type=Path, default=Path("config/normal_draft.json"))
    parser.add_argument("--head-res", type=int, default=160)
    parser.add_argument("--body-res", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (32 <= args.head_res <= 320):
        parser.error("Expected --head-res 32..320")
    inputs = priors.reference_inputs(args.source, args.views_dir)
    files = [*inputs.values(), args.config]
    root = OUT.resolve()
    if root != Path.cwd().resolve() / OUT or any(p.resolve().is_relative_to(root) for p in files):
        parser.error("Use a local draft directory, not a linked output")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        with report_outputs(OUT / "draft_report.json", inputs=files) as publish:
            with TemporaryDirectory(dir=OUT) as temp:
                publish(run(args, Path(temp)))
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError) as exc:
        parser.error(diagnostic(exc))


if __name__ == "__main__":
    main()
