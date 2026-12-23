"""Visibility-aware, screened normal integration on an existing quad cage in millimeters."""
import inspect

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg, spsolve
from scipy.spatial import cKDTree

from .cv.ortho import ortho_depth

_CG_PARAMS = inspect.signature(cg).parameters
_CG_TOL_KW = "rtol" if "rtol" in _CG_PARAMS else "tol"
_CG_KWARGS = {_CG_TOL_KW: 1e-6, **({"atol": 1e-9} if "atol" in _CG_PARAMS else {})}


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def dot(a, b):
    return np.sum(a * b, axis=-1)


def areas(points, triangles):
    a, b, c = points[triangles].transpose(1, 0, 2)
    return np.cross(b-a, c-a)


class Cage:
    def __init__(self, data):
        if data["format"] != "avatar-normal-cage-v1" or not data["meshes"]:
            raise ValueError("Expected a cage written by normal_fit.hpp")
        self.parts = []
        points, faces, triangles, limits, owners = [], [], [], [], []
        names = set()
        start = 0
        for index, mesh in enumerate(data["meshes"]):
            p = np.asarray(mesh["xyz_mm"], dtype=float)
            q, t, pins = (np.asarray(mesh[k]) for k in ("quads", "triangles", "pins"))
            name, region, cap = mesh["name"], mesh["region"], mesh["max_mm"]
            if (not name or name in names or not np.isfinite(cap) or cap < 0 or bool(region) != (cap > 0)
                    or p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all()
                    or not len(q) or q.shape != (len(q), 4) or t.shape != (2 * len(q), 3)
                    or pins.ndim != 1 or not isinstance(mesh["symmetric_x"], bool)):
                raise ValueError(f"{name}: invalid cage")
            for idx in (q, t, pins):
                if idx.size and (idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= len(p)):
                    raise ValueError(f"{name}: invalid vertex index")
            ac = q[:, [0, 1, 2, 0, 2, 3]]
            bd = q[:, [0, 1, 3, 1, 2, 3]]
            flat = t.reshape(-1, 6)
            if not np.all((flat == ac).all(axis=1) | (flat == bd).all(axis=1)):
                raise ValueError(f"{name}: triangles do not match quads")
            names.add(name)
            self.parts.append((mesh, slice(start, start + len(p))))
            owners.append(np.full(len(p), index))
            points.append(p)
            faces.append(q + start)
            triangles.append(t + start)
            limit = np.full(len(p), cap, dtype=float)
            limit[pins.astype(int)] = 0
            limits.append(limit)
            start += len(p)
        self.p = np.vstack(points)
        self.tri = np.vstack(triangles)
        self.owner = np.concatenate(owners)
        self.limit = np.concatenate(limits)
        self.quads = quads = np.vstack(faces)
        edges = np.stack([quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1)
        pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        if np.any(counts > 2):
            raise ValueError("Non-manifold edge")
        self.a, self.b = pairs.T
        # Also fix the first interior ring next to an open seam.
        boundary = np.zeros(len(self.p), dtype=bool)
        boundary[pairs[counts == 1]] = True
        self.limit[pairs[boundary[pairs].any(axis=1)]] = 0
        self.area = areas(self.p, self.tri)
        area_sq = dot(self.area, self.area)
        degenerate = area_sq <= 1e-18
        if np.any((self.limit[self.tri] > 0).any(axis=1) & degenerate):
            raise ValueError("Degenerate source triangles; repair the base before fitting")
        self.n = self.normals(self.p)
        # Freeze folds and silhouettes in both orthographic axes using non-degenerate base triangles.
        # A vertex incident to triangles facing opposite ways lies on a projected contour.
        valid_tri = self.tri[~degenerate]
        valid_area = self.area[~degenerate]
        for axis in (0, 2):
            component = unit(valid_area)[:, axis]
            signs = np.where(np.abs(component) < 1e-6, 0, np.sign(component))
            lo, hi = np.ones(len(self.p)), -np.ones(len(self.p))
            for i in valid_tri.T:
                np.minimum.at(lo, i, signs)
                np.maximum.at(hi, i, signs)
            fold = (lo <= 0) & (hi >= 0) & (lo != hi)
            self.limit[quads[fold[quads].any(axis=1)]] = 0
        mirror = np.array([-1., 1., 1.])
        self.symmetry = []
        for mesh, section in self.parts:
            if not mesh["symmetric_x"] or not mesh["region"]:
                continue
            p = self.p[section]
            distance, pair = cKDTree(p).query(p * mirror)
            matched = (distance < .01) & (pair[pair] == np.arange(len(p)))
            self.symmetry.append((section, pair, matched))

    def _variables(self, votes, weight):
        """Share one unknown across each symmetric pair, pooling mirrored observations."""
        indices = np.arange(len(self.p))
        basis = self.n.copy()
        cap = self.limit.copy()
        unpinned = self.limit > 0
        active = weight > .03
        eff_votes = votes.copy()
        eff_weight = weight.copy()
        mirror = np.array([-1., 1., 1.])
        for section, pair, matched in self.symmetry:
            n = basis[section]
            v = votes[section]
            w = weight[section]
            unpinned[section] &= matched & unpinned[section][pair]
            self_paired = pair == np.arange(len(pair))
            weight_pair_sum = np.where(self_paired, w, w + w[pair])
            active[section] = weight_pair_sum > .03
            eff_votes[section] = np.where(self_paired[:, None], .5 * (v + v * mirror), v + v[pair] * mirror)
            eff_weight[section] = np.where(self_paired, w, .5 * weight_pair_sum)
            indices[section] = section.start + np.minimum(np.arange(len(pair)), pair)
            cap[section] = np.minimum(cap[section], cap[section][pair])
            n[:] = unit(n + n[pair] * mirror)
        free = unpinned & active
        reduced, inv = np.unique(indices[free], return_inverse=True)
        transform = sparse.csr_matrix((np.ones(len(inv)), (np.flatnonzero(free), inv)),
                                      shape=(len(free), len(reduced)))
        return free, eff_votes, eff_weight, basis, transform, cap[reduced]

    def normals(self, p):
        n = np.zeros_like(p)
        area = areas(p, self.tri)
        for i in self.tri.T:
            np.add.at(n, i, area)
        return unit(n)

    def solve(self, votes, weight):
        """One scalar per supported vertex. No free translation, remeshing or global shrink step."""
        n, a, b = self.n, self.a, self.b
        free, eff_votes, eff_weight, basis, transform, cap = self._variables(votes, weight)
        if not len(cap):
            return np.zeros_like(self.p)
        # Fit changes to the observed slope, not curvature already present on the base.
        has_vote = free & (np.linalg.norm(eff_votes, axis=1) > 1e-9)
        target = np.where(has_vote[:, None], unit(eff_votes), n)
        mid = unit(n[a] + n[b])
        plane = unit(target[a] + target[b])
        edge = self.p[b] - self.p[a]
        tilt = plane - mid * dot(mid, plane)[:, None]
        slope = -dot(tilt, edge) / np.maximum(.5, dot(plane, mid))
        conf = np.minimum(1, eff_weight / .5) * free
        strength = .5 * (conf[a] + conf[b])
        # Screened Poisson solve. Penalize changes in slope near pinned borders, not just
        # absolute offsets; hard clipping an unconstrained solution creates flat shelves.
        incidence = sparse.csr_matrix((np.tile([-1., 1.], len(a)),
                                       (np.arange(len(a)).repeat(2), np.column_stack([a, b]).ravel())),
                                      shape=(len(a), len(n)))
        grad = incidence @ transform
        lap = (incidence.T @ grad).tocsr()
        mass = np.asarray(transform.sum(axis=0)).ravel()
        base_sys = (grad.T @ sparse.diags(strength + .04) @ grad + sparse.diags(.008 * mass)).tocsr()
        diag = base_sys.diagonal() + .12 * np.asarray(lap.multiply(lap).sum(axis=0)).ravel()

        def matvec(x):
            return base_sys @ x + .12 * (lap.T @ (lap @ x))

        m = len(cap)
        op = LinearOperator((m, m), matvec=matvec, dtype=float)
        precond = sparse.diags(1.0 / np.maximum(diag, 1e-12))
        rhs = grad.T @ (strength * slope)
        scalar, info = cg(op, rhs, M=precond, **_CG_KWARGS)
        scalar = np.atleast_1d(scalar)
        if info != 0 or not np.isfinite(scalar).all():
            full_sys = (base_sys + .12 * (lap.T @ lap)).tocsc()
            scalar = np.atleast_1d(spsolve(full_sys, rhs))
        if not np.isfinite(scalar).all():
            raise ValueError("Non-finite fit")
        if np.any(np.abs(scalar) > cap):
            def objective(x):
                y = matvec(x)
                return float(np.sum(x * (.5 * y - rhs))), y - rhs
            result = minimize(objective, np.clip(scalar, -cap, cap), jac=True, method="L-BFGS-B",
                              bounds=np.column_stack([-cap, cap]), options={"maxiter": 250})
            if not result.success:
                raise ValueError("Bounded normal solve failed: " + result.message)
            scalar = np.atleast_1d(result.x)
        delta = basis * (transform @ scalar)[:, None]
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite fit")
        # A short edge at a strand tip must not scale back an unrelated cheek or garment.
        # Reduce just the offending variables (including their symmetric partners).
        movable = (self.limit[self.tri] > 0).any(axis=1)
        base_area = dot(self.area, self.area)
        safe_base = np.where(movable, np.maximum(base_area, 1e-30), 1.0)
        axes = self.area[:, (0, 2)]
        reliable = movable[:, None] & (axes**2 > 1e-12 * safe_base[:, None])
        q_movable = (self.limit[self.quads] > 0).any(axis=1)
        orig_bd = (self.tri.reshape(-1, 6) == self.quads[:, [0, 1, 3, 1, 2, 3]]).all(axis=1)
        u0, v0, w0, x0 = self.p[self.quads].transpose(1, 0, 2)
        orig_shorter_bd = dot(v0 - x0, v0 - x0) < dot(w0 - u0, w0 - u0)
        quad_n = np.cross(w0 - u0, x0 - v0)
        for iteration in range(20):
            pts = self.p + delta
            area = areas(pts, self.tri)
            ratio = dot(area, self.area) / safe_base
            # Do not create new folds in a previously non-tangent cardinal projection.
            flipped = ((area[:, (0, 2)] * axes <= 0) & reliable).any(axis=1)
            bad = movable & ((ratio < .65) | (dot(area, area) > 2.25 * safe_base) | flipped)
            qu, qv, qw, qx = pts[self.quads].transpose(1, 0, 2)
            shorter_bd = dot(qv - qx, qv - qx) < dot(qw - qu, qw - qu)
            n_bd0 = np.cross(qv - qu, qx - qu)
            n_bd1 = np.cross(qw - qv, qx - qv)
            n_ac0 = np.cross(qv - qu, qw - qu)
            n_ac1 = np.cross(qw - qu, qx - qu)
            dot_bd = dot(n_bd0, n_bd1)
            dot_ac = dot(n_ac0, n_ac1)
            min_bd = np.minimum(dot(n_bd0, n_bd0), dot(n_bd1, n_bd1))
            min_ac = np.minimum(dot(n_ac0, n_ac0), dot(n_ac1, n_ac1))
            raw_scale2 = np.maximum.reduce([
                dot(qv - qu, qv - qu), dot(qw - qv, qw - qv),
                dot(qx - qw, qx - qw), dot(qu - qx, qu - qx),
            ])
            e_scale2 = np.where(np.isfinite(raw_scale2) & (raw_scale2 > 1e-30), raw_scale2, 1e-30)
            deg_thresh = np.where(e_scale2 < 1e75, e_scale2 * e_scale2 * 1e-18, 1e-18)
            flip_to_ac = shorter_bd & (
                ((dot_bd < 0) & (dot_ac >= 0)) | ((min_bd < deg_thresh) & (min_ac >= deg_thresh) & (dot_ac >= 0))
            )
            flip_to_bd = (~shorter_bd) & (
                ((dot_ac < 0) & (dot_bd >= 0)) | ((min_ac < deg_thresh) & (min_bd >= deg_thresh) & (dot_bd >= 0))
            )
            exported_bd = np.where(flip_to_ac, False, np.where(flip_to_bd, True, shorter_bd))
            bd_ok = (min_bd > deg_thresh) & (dot(quad_n, n_bd0) > 0) & (dot(quad_n, n_bd1) > 0)
            ac_ok = (min_ac > deg_thresh) & (dot(quad_n, n_ac0) > 0) & (dot(quad_n, n_ac1) > 0)
            bad_shorter = (shorter_bd != orig_shorter_bd) & ~np.where(shorter_bd, bd_ok, ac_ok)
            bad_export = (exported_bd != orig_bd) & ~np.where(exported_bd, bd_ok, ac_ok)
            bad_quad = q_movable & (bad_shorter | bad_export)
            if not bad.any() and not bad_quad.any():
                return delta
            bad_vertices = np.unique(np.concatenate([self.tri[bad].ravel(), self.quads[bad_quad].ravel()]))
            variables = np.unique(transform[bad_vertices].indices)
            scalar[variables] *= .5 if iteration < 12 else 0.
            delta = basis * (transform @ scalar)[:, None]
        raise ValueError("No bounded step preserves the source triangle orientations")


class Projection:
    def __init__(self, cage, points, normals, shape, rotation, floor_px, px_mm):
        self.cage = cage
        self.rot = rotation
        self.px_mm = px_mm
        self.screen = points @ rotation.T
        self.screen[:, 0] = shape[1] / 2 + self.screen[:, 0] * px_mm
        self.screen[:, 1] = floor_px - self.screen[:, 1] * px_mm
        self.normals = normals @ rotation.T
        self.ids = np.empty(shape, dtype=np.int32)
        self.depth = ortho_depth(self.screen[cage.tri], shape, self.ids)

    def observe(self, ref, masks):
        """Accept only a near-facing vertex of the visible triangle on the right material."""
        h, w = self.ids.shape
        u, v = np.rint(self.screen[:, :2]).astype(int).T
        valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v = np.clip(u, 0, w-1), np.clip(v, 0, h-1)
        owner = self.ids[v, u]
        valid &= (owner >= 0) & (self.cage.tri[owner] == np.arange(len(u))[:, None]).any(axis=1)
        facing = self.normals[:, 2]
        valid &= np.abs(self.depth[v, u] - self.screen[:, 2]) <= .8 / (self.px_mm * np.maximum(.25, facing))
        for part, section in self.cage.parts:
            label = part["region"]
            if label in masks:
                valid[section] &= masks[label][v[section], u[section]]
            else:
                valid[section] = False
        observed = ref[v, u]
        agreement = dot(observed, self.normals)
        valid &= (observed[:, 2] > .18) & (facing > .28) & (agreement > .45)
        # Damp grazing rays and irreconcilable targets rather than chasing a mislabeled boundary.
        weight = valid * np.maximum(0, facing)**2 * np.clip((agreement-.45) / .4, 0, 1)
        return weight[:, None] * (observed @ self.rot), weight

    def pixels(self):
        """Smooth geometry normals at every covered pixel; use the same triangles as the seed."""
        y, x = np.nonzero(self.ids >= 0)
        tri = self.cage.tri[self.ids[y, x]]
        a, b, c = self.screen[tri, :2].transpose(1, 0, 2)
        b, c = b - a, c - a
        dx, dy = x-a[:, 0], y-a[:, 1]
        det = b[:, 0]*c[:, 1] - b[:, 1]*c[:, 0]
        u = (dx*c[:, 1] - dy*c[:, 0]) / det
        v = (dy*b[:, 0] - dx*b[:, 1]) / det
        xyz = np.zeros((*self.ids.shape, 3), dtype=np.float32)
        xyz[y, x] = unit(np.einsum("ij,ijk->ik", np.stack([1-u-v, u, v], axis=1), self.normals[tri]))
        owner = np.full(self.ids.shape, -1, dtype=np.int32)
        owner[y, x] = self.cage.owner[tri[:, 0]]
        return xyz, owner
