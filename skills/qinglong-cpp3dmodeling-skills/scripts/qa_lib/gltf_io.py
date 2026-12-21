"""Unified glTF 2.0 / GLB / VRM binary parsing, accessor decoding, scene transforms, and LBS math."""

import json
import math
import struct

import numpy as np


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


_is_int = is_int


def sanitize_json_obj(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_obj(x) for x in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


_sanitize_json_obj = sanitize_json_obj


def safe_float_list(val, n_exp):
    if not isinstance(val, list) or len(val) != n_exp:
        return None
    out = []
    for x in val:
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            return None
        try:
            fx = float(x)
        except OverflowError:
            return None
        if not math.isfinite(fx):
            return None
        out.append(fx)
    return out


_safe_float_list = safe_float_list


def load_glb(path):
    with open(path, "rb") as f:
        header = f.read(12)
        if len(header) < 12:
            raise ValueError("File too short to be glTF binary")
        magic, version, _ = struct.unpack("<4sII", header)
        if magic != b"glTF" or version != 2:
            raise ValueError(f"Not a glTF 2.0 binary (magic={magic!r}, version={version})")
        ch_hdr = f.read(8)
        if len(ch_hdr) < 8:
            raise ValueError("Truncated glTF JSON chunk header")
        json_len, json_type = struct.unpack("<I4s", ch_hdr)
        if json_type != b"JSON":
            raise ValueError(f"Expected JSON chunk, got {json_type!r}")
        json_bytes = f.read(json_len)
        if len(json_bytes) < json_len:
            raise ValueError("Truncated glTF JSON chunk")
        gltf = json.loads(json_bytes.decode("utf-8"))
        if not isinstance(gltf, dict):
            raise ValueError("glTF root JSON must be an object")
        bin_data = b""
        while True:
            rem = f.read(8)
            if not rem:
                break
            if len(rem) < 8:
                raise ValueError("Truncated glTF chunk header")
            clen, ctype = struct.unpack("<I4s", rem)
            cdata = f.read(clen)
            if len(cdata) < clen:
                raise ValueError(f"Truncated glTF chunk {ctype!r}")
            if ctype == b"BIN\x00":
                bin_data = cdata
                break
    return gltf, bin_data


def _read_buffer_slice(bin_data, bv, extra_offset, dt, c, count, acc_type=None):
    if not isinstance(bv, dict):
        raise ValueError("Invalid bufferView entry (expected object)")
    if count == 0:
        shape = (0, c) if c > 1 else (0,)
        return np.zeros(shape, dtype=dt)
    bv_off = bv.get("byteOffset", 0)
    bv_len = bv.get("byteLength")
    if not is_int(bv_off) or bv_off < 0:
        raise ValueError(f"Invalid bufferView byteOffset={bv_off!r}")
    if not is_int(bv_len) or bv_len < 0:
        raise ValueError(f"Invalid bufferView byteLength={bv_len!r}")
    if not is_int(extra_offset) or extra_offset < 0:
        raise ValueError(f"Invalid accessor byteOffset={extra_offset!r}")
    if bv_off + bv_len > len(bin_data):
        raise ValueError(
            f"bufferView exceeds binary buffer (offset={bv_off}, len={bv_len}, bin={len(bin_data)})"
        )
    offset = bv_off + extra_offset
    stride = bv.get("byteStride", 0)
    if stride is None:
        stride = 0

    # glTF 2.0 sec 3.6.2.4: matrix columns must be 4-byte aligned (affects BYTE/SHORT MAT2 & MAT3)
    mat_dim = 2 if acc_type == "MAT2" else (3 if acc_type == "MAT3" else 0)
    raw_col_bytes = mat_dim * dt.itemsize if mat_dim else 0
    padded_col_bytes = ((raw_col_bytes + 3) & ~3) if mat_dim else 0
    has_mat_pad = mat_dim > 0 and padded_col_bytes != raw_col_bytes

    elem_bytes = (mat_dim * padded_col_bytes) if has_mat_pad else (dt.itemsize * c)
    if stride:
        if not is_int(stride) or stride < elem_bytes:
            raise ValueError(f"Invalid bufferView byteStride={stride} < element size {elem_bytes}")
    if has_mat_pad:
        stride_eff = stride if stride else elem_bytes
        need_bytes = (count - 1) * stride_eff + elem_bytes
        if extra_offset + need_bytes > bv_len or offset + need_bytes > len(bin_data):
            raise ValueError(
                f"Accessor buffer out of range (offset={offset}, need={need_bytes}, "
                f"bv_len={bv_len}, bin={len(bin_data)})"
            )
        buf = np.frombuffer(bin_data, dtype=np.uint8, count=need_bytes, offset=offset)
        mat_strided = np.lib.stride_tricks.as_strided(
            buf, shape=(count, mat_dim, raw_col_bytes), strides=(stride_eff, padded_col_bytes, 1)
        )
        return np.ascontiguousarray(mat_strided).view(dt).reshape(count, c).copy()
    if stride and stride != elem_bytes:
        need_bytes = (count - 1) * stride + elem_bytes
        if extra_offset + need_bytes > bv_len or offset + need_bytes > len(bin_data):
            raise ValueError(
                f"Accessor buffer out of range (offset={offset}, need={need_bytes}, "
                f"bv_len={bv_len}, bin={len(bin_data)})"
            )
        buf = np.frombuffer(bin_data, dtype=np.uint8, count=need_bytes, offset=offset)
        strided = np.lib.stride_tricks.as_strided(
            buf, shape=(count, elem_bytes), strides=(stride, 1)
        )
        arr = np.ascontiguousarray(strided).view(dt).reshape(count * c).copy()
    else:
        need_bytes = count * elem_bytes
        if extra_offset + need_bytes > bv_len or offset + need_bytes > len(bin_data):
            raise ValueError(
                f"Accessor buffer out of range (offset={offset}, need={need_bytes}, "
                f"bv_len={bv_len}, bin={len(bin_data)})"
            )
        arr = np.frombuffer(bin_data, dtype=dt, count=count * c, offset=offset).copy()
    return arr.reshape(-1, c) if c > 1 else arr


_COMP_MAP = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

_DT_MAP = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}


_SPARSE_INDEX_DTS = {
    5121: np.uint8,
    5123: np.uint16,
    5125: np.uint32,
}


def _checked_byte_offset(obj, label):
    if "byteOffset" not in obj or obj["byteOffset"] is None:
        return 0
    off = obj["byteOffset"]
    if not is_int(off) or off < 0:
        raise ValueError(f"{label} has invalid byteOffset: {off!r}")
    return int(off)


def read_accessor(gltf, bin_data, acc_idx, acc_cache=None):
    if not is_int(acc_idx):
        raise ValueError(f"Invalid accessor index: {acc_idx!r}")
    if acc_cache is not None and acc_idx in acc_cache:
        return acc_cache[acc_idx]
    accs = gltf.get("accessors")
    if not isinstance(accs, list) or acc_idx < 0 or acc_idx >= len(accs) or not isinstance(accs[acc_idx], dict):
        raise ValueError(f"Accessor {acc_idx} out of range or malformed")
    acc = accs[acc_idx]
    ct_raw = acc.get("componentType")
    if ct_raw not in _DT_MAP:
        raise ValueError(f"Accessor {acc_idx} has unsupported componentType: {ct_raw!r}")
    acc_type = acc.get("type")
    if acc_type not in _COMP_MAP:
        raise ValueError(f"Accessor {acc_idx} has unsupported type: {acc_type!r}")
    dt = np.dtype(_DT_MAP[ct_raw]).newbyteorder("<")
    c = _COMP_MAP[acc_type]
    count_raw = acc.get("count")
    if not is_int(count_raw) or count_raw < 0:
        raise ValueError(f"Accessor {acc_idx} has invalid count: {count_raw!r}")
    count = int(count_raw)
    shape = (count, c) if c > 1 else (count,)
    norm = bool(acc.get("normalized", False))

    if count == 0:
        arr = np.zeros(shape, dtype=np.float32 if norm else dt)
        if acc_cache is not None:
            acc_cache[acc_idx] = arr
        return arr

    bvs = gltf.get("bufferViews")
    if not isinstance(bvs, list):
        bvs = []
    if "bufferView" in acc and acc["bufferView"] is not None:
        bv_i = acc["bufferView"]
        if not is_int(bv_i) or bv_i < 0 or bv_i >= len(bvs) or not isinstance(bvs[bv_i], dict):
            raise ValueError(f"Accessor {acc_idx} bufferView {bv_i!r} out of range")
        bv = bvs[bv_i]
        acc_off = _checked_byte_offset(acc, f"Accessor {acc_idx}")
        arr = _read_buffer_slice(bin_data, bv, acc_off, dt, c, count, acc_type=acc_type)
    else:
        if "byteOffset" in acc and acc["byteOffset"] is not None:
            _checked_byte_offset(acc, f"Accessor {acc_idx}")
        arr = np.zeros(shape, dtype=dt)

    if "sparse" in acc and acc["sparse"] is not None:
        sparse = acc["sparse"]
        if not isinstance(sparse, dict):
            raise ValueError(f"Accessor {acc_idx} sparse must be an object, got {type(sparse).__name__}")
        sp_c_raw = sparse.get("count")
        if not is_int(sp_c_raw) or sp_c_raw < 0 or sp_c_raw > count:
            raise ValueError(f"Accessor {acc_idx} sparse.count={sp_c_raw!r} invalid (accessor count={count})")
        sp_count = int(sp_c_raw)
        if sp_count > 0:
            sp_idx_info = sparse.get("indices")
            if not isinstance(sp_idx_info, dict):
                raise ValueError(f"Accessor {acc_idx} sparse.indices must be an object")
            idx_bv_i = sp_idx_info.get("bufferView")
            if not is_int(idx_bv_i) or idx_bv_i < 0 or idx_bv_i >= len(bvs) or not isinstance(bvs[idx_bv_i], dict):
                raise ValueError(f"Accessor {acc_idx} sparse.indices.bufferView={idx_bv_i!r} out of range")
            idx_ct = sp_idx_info.get("componentType")
            if idx_ct not in _SPARSE_INDEX_DTS:
                raise ValueError(f"Accessor {acc_idx} sparse.indices.componentType={idx_ct!r} invalid")
            idx_dt = np.dtype(_SPARSE_INDEX_DTS[idx_ct]).newbyteorder("<")
            sp_i_off = _checked_byte_offset(sp_idx_info, f"Accessor {acc_idx} sparse.indices")
            sp_indices = _read_buffer_slice(
                bin_data, bvs[idx_bv_i], sp_i_off, idx_dt, 1, sp_count,
            ).astype(np.int64)
            if np.any((sp_indices < 0) | (sp_indices >= count)):
                raise ValueError(
                    f"Accessor {acc_idx} sparse.indices out of range [0, {count - 1}] "
                    f"(min={int(sp_indices.min())}, max={int(sp_indices.max())})"
                )

            sp_val_info = sparse.get("values")
            if not isinstance(sp_val_info, dict):
                raise ValueError(f"Accessor {acc_idx} sparse.values must be an object")
            val_bv_i = sp_val_info.get("bufferView")
            if not is_int(val_bv_i) or val_bv_i < 0 or val_bv_i >= len(bvs) or not isinstance(bvs[val_bv_i], dict):
                raise ValueError(f"Accessor {acc_idx} sparse.values.bufferView={val_bv_i!r} out of range")
            sp_v_off = _checked_byte_offset(sp_val_info, f"Accessor {acc_idx} sparse.values")
            sp_values = _read_buffer_slice(
                bin_data, bvs[val_bv_i], sp_v_off, dt, c, sp_count, acc_type=acc_type,
            )
            arr = arr.copy()
            arr[sp_indices] = sp_values

    if norm:
        if ct_raw == 5121:
            arr = arr.astype(np.float32) / 255.0
        elif ct_raw == 5120:
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif ct_raw == 5123:
            arr = arr.astype(np.float32) / 65535.0
        elif ct_raw == 5122:
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)

    if acc_cache is not None:
        acc_cache[acc_idx] = arr
    return arr


def extract_primitive_triangles(gltf, bin_data, prim, n_verts, acc_cache=None):
    """Extract (ntris, 3) int64 triangle indices respecting primitive mode (4/5/6).

    Returns `(idx_array, mode)`. Returns `(None, mode)` for non-surface modes (0..3 or unknown).
    """
    m_raw = prim.get("mode", 4)
    mode = int(m_raw) if is_int(m_raw) else 4
    if mode not in (4, 5, 6):
        return None, mode
    if "indices" in prim and prim["indices"] is not None:
        idx_acc_i = prim["indices"]
        if not is_int(idx_acc_i):
            raise ValueError(f"Invalid primitive indices accessor index: {idx_acc_i!r}")
        accs = gltf.get("accessors")
        if not isinstance(accs, list) or idx_acc_i < 0 or idx_acc_i >= len(accs) or not isinstance(accs[idx_acc_i], dict):
            raise ValueError(f"Primitive indices accessor {idx_acc_i} out of range or malformed")
        idx_acc = accs[idx_acc_i]
        if idx_acc.get("type") != "SCALAR":
            raise ValueError(f"Primitive indices accessor {idx_acc_i} must have type 'SCALAR', got {idx_acc.get('type')!r}")
        if idx_acc.get("normalized", False):
            raise ValueError(f"Primitive indices accessor {idx_acc_i} must not be normalized")
        if idx_acc.get("componentType") not in (5121, 5123, 5125):
            raise ValueError(
                f"Primitive indices accessor {idx_acc_i} has invalid componentType: {idx_acc.get('componentType')!r}"
            )
        raw = read_accessor(gltf, bin_data, idx_acc_i, acc_cache=acc_cache).astype(np.int64).reshape(-1)
    else:
        raw = np.arange(n_verts, dtype=np.int64)

    if mode == 4:  # TRIANGLES
        n3 = (len(raw) // 3) * 3
        return raw[:n3].reshape(-1, 3), mode
    if mode == 5:  # TRIANGLE_STRIP
        if len(raw) < 3:
            return np.zeros((0, 3), dtype=np.int64), mode
        a = raw[:-2]
        b = raw[1:-1]
        c = raw[2:]
        odd = (np.arange(len(a)) & 1) == 1
        v0 = np.where(odd, b, a)
        v1 = np.where(odd, a, b)
        tris = np.stack([v0, v1, c], axis=1)
        valid = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
        return tris[valid], mode
    if mode == 6:  # TRIANGLE_FAN
        if len(raw) < 3:
            return np.zeros((0, 3), dtype=np.int64), mode
        v0 = np.full(len(raw) - 2, raw[0], dtype=np.int64)
        return np.stack([v0, raw[1:-1], raw[2:]], axis=1), mode
    return None, mode


def extract_triangles(gltf, bin_data, prim, n_verts, acc_cache=None):
    """Extract (ntris, 3) int64 triangle indices, returning an empty (0, 3) array for non-surface modes."""
    idx, _ = extract_primitive_triangles(gltf, bin_data, prim, n_verts, acc_cache=acc_cache)
    if idx is None:
        return np.zeros((0, 3), dtype=np.int64)
    return idx


def quat_to_mat4(q):
    qv = safe_float_list(q, 4) if isinstance(q, list) else None
    if qv is None:
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
    else:
        x, y, z, w = qv
    nrm = math.hypot(x, y, z, w)
    if math.isfinite(nrm) and nrm > 1e-12:
        x /= nrm
        y /= nrm
        z /= nrm
        w /= nrm
    else:
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    m[0, 1] = 2.0 * (x * y - z * w)
    m[0, 2] = 2.0 * (x * z + y * w)
    m[1, 0] = 2.0 * (x * y + z * w)
    m[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    m[1, 2] = 2.0 * (y * z - x * w)
    m[2, 0] = 2.0 * (x * z - y * w)
    m[2, 1] = 2.0 * (y * z + x * w)
    m[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return m


_quat_to_mat4 = quat_to_mat4


def node_local_mat4(nd):
    if not isinstance(nd, dict):
        return np.eye(4, dtype=np.float64)
    if "matrix" in nd:
        mv = safe_float_list(nd["matrix"], 16)
        if mv is not None:
            return np.array(mv, dtype=np.float64).reshape(4, 4).T
        return np.eye(4, dtype=np.float64)
    t = safe_float_list(nd.get("translation", [0.0, 0.0, 0.0]), 3) or [0.0, 0.0, 0.0]
    r = nd.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = safe_float_list(nd.get("scale", [1.0, 1.0, 1.0]), 3) or [1.0, 1.0, 1.0]
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = t
    R = quat_to_mat4(r)
    S = np.diag([s[0], s[1], s[2], 1.0])
    return T @ R @ S


_node_local_mat4 = node_local_mat4


def compute_scene_transforms(gltf, include_skin=False):
    """Traverse active glTF scene node hierarchy iteratively with cycle guard.

    Returns `(local_mats, world_mats, mesh_instances)`:
    - When `include_skin=False` (default, matching `audit_avatar.py`), each element of
      `mesh_instances` is `(node_idx, mesh_idx, world_mat)`.
    - When `include_skin=True` (matching `check_topology.py`), each element of
      `mesh_instances` is `(node_idx, mesh_idx, world_mat, skin_idx)`.
    """
    nodes = gltf.get("nodes")
    nodes = nodes if isinstance(nodes, list) else []
    meshes = gltf.get("meshes")
    meshes = meshes if isinstance(meshes, list) else []
    n = len(nodes)
    local_mats = [node_local_mat4(nd) for nd in nodes]

    parents = [-1] * n
    for i, nd in enumerate(nodes):
        if not isinstance(nd, dict):
            continue
        ch_list = nd.get("children")
        if isinstance(ch_list, list):
            for ch in ch_list:
                if is_int(ch) and 0 <= ch < n and parents[ch] == -1:
                    parents[ch] = i

    scenes = gltf.get("scenes") or []
    if not isinstance(scenes, list):
        scenes = []
    roots = []
    if scenes:
        sc_idx = gltf.get("scene", 0)
        if not is_int(sc_idx) or sc_idx < 0 or sc_idx >= len(scenes):
            sc_idx = 0
        sc_obj = scenes[sc_idx] if isinstance(scenes[sc_idx], dict) else {}
        sc_nodes = sc_obj.get("nodes")
        roots = [r for r in sc_nodes if is_int(r) and 0 <= r < n] if isinstance(sc_nodes, list) else []
    elif n > 0:
        roots = [i for i in range(n) if parents[i] == -1]

    world_mats = [np.eye(4, dtype=np.float64) for _ in range(n)]
    mesh_instances = []
    visited = set()

    for r in roots:
        visiting = set()
        stack = [(r, np.eye(4, dtype=np.float64), True)]
        while stack:
            ni, parent_mat, entering = stack.pop()
            if not entering:
                visiting.discard(ni)
                continue
            if ni in visiting:
                raise ValueError(f"Cyclic glTF node hierarchy at node {ni}")
            visiting.add(ni)
            visited.add(ni)
            wmat = parent_mat @ local_mats[ni]
            world_mats[ni] = wmat
            nd = nodes[ni]
            if not isinstance(nd, dict):
                stack.append((ni, parent_mat, False))
                continue
            m_idx = nd.get("mesh")
            if is_int(m_idx) and 0 <= m_idx < len(meshes):
                if include_skin:
                    s_idx = nd.get("skin")
                    skin_idx = s_idx if is_int(s_idx) else None
                    mesh_instances.append((ni, m_idx, wmat, skin_idx))
                else:
                    mesh_instances.append((ni, m_idx, wmat))
            stack.append((ni, parent_mat, False))
            ch_list = nd.get("children")
            if isinstance(ch_list, list):
                for ch in reversed(ch_list):
                    if is_int(ch) and 0 <= ch < n:
                        stack.append((ch, wmat, True))

    # Resolve & cycle-check disconnected nodes (e.g., skeleton joints outside scene root list)
    for i in range(n):
        if i not in visited:
            chain = []
            cur = i
            seen = set()
            while cur != -1:
                if cur in seen:
                    raise ValueError(f"Cyclic glTF node hierarchy at node {cur}")
                seen.add(cur)
                chain.append(cur)
                cur = parents[cur]
            mat = np.eye(4, dtype=np.float64)
            for node_idx in reversed(chain):
                mat = mat @ local_mats[node_idx]
            world_mats[i] = mat

    if not mesh_instances and meshes and not any(
        isinstance(nd, dict) and is_int(nd.get("mesh")) for nd in nodes
    ):
        if include_skin:
            mesh_instances = [(None, mi, np.eye(4, dtype=np.float64), None) for mi in range(len(meshes))]
        else:
            mesh_instances = [(None, mi, np.eye(4, dtype=np.float64)) for mi in range(len(meshes))]

    return local_mats, world_mats, mesh_instances


def compute_scene_transforms_with_skin(gltf):
    """Convenience wrapper returning 4-tuple `(node_idx, mesh_idx, world_mat, skin_idx)` instances."""
    return compute_scene_transforms(gltf, include_skin=True)


def build_skin_joint_mats(gltf, bin_data, skin_idx, world_mats, acc_cache=None, skins=None):
    """Build J_world @ IBM 4x4 matrices for skin `skin_idx`, handling omitted IBMs and invalid/None joints."""
    if skins is None:
        skins = gltf.get("skins")
    if skin_idx is None or not isinstance(skins, list) or skin_idx < 0 or skin_idx >= len(skins):
        return None
    sk = skins[skin_idx]
    if not isinstance(sk, dict):
        return None
    s_joints = sk.get("joints") or []
    if not isinstance(s_joints, list) or len(s_joints) == 0:
        return None
    J = len(s_joints)
    ibm_mats = None
    ibm_idx = sk.get("inverseBindMatrices")
    accs = gltf.get("accessors", [])
    if isinstance(accs, list) and is_int(ibm_idx) and 0 <= ibm_idx < len(accs):
        raw_ibm = read_accessor(gltf, bin_data, ibm_idx, acc_cache=acc_cache).astype(np.float64)
        if raw_ibm.ndim == 2 and raw_ibm.shape[1] == 16 and len(raw_ibm) > 0:
            ibm_mats = raw_ibm.reshape(-1, 4, 4).transpose(0, 2, 1)
    eye4 = np.eye(4, dtype=np.float64)
    joint_mats = np.empty((J, 4, 4), dtype=np.float64)
    for k, j_node in enumerate(s_joints):
        w_j = world_mats[j_node] if is_int(j_node) and 0 <= j_node < len(world_mats) else eye4
        ibm_k = ibm_mats[k] if (ibm_mats is not None and k < len(ibm_mats)) else eye4
        joint_mats[k] = w_j @ ibm_k
    return joint_mats


def count_oob_joint_indices(n_joints, j0, w0=None, j1=None, w1=None):
    """Count vertices whose active (weight > 1e-6) JOINTS_0/JOINTS_1 indices fall outside [0, n_joints - 1]."""
    if j0 is None or j0.ndim != 2 or j0.shape[1] < 4 or len(j0) == 0:
        return 0
    ji0 = j0[:, :4].astype(np.int64)
    bad0 = (ji0 < 0) | (ji0 >= n_joints)
    if w0 is not None and w0.ndim == 2 and w0.shape[1] >= 4 and len(w0) == len(j0):
        wf0 = w0[:, :4].astype(np.float64)
        bad0 = bad0 & (np.isfinite(wf0) & (wf0 > 1e-6))
    oob = np.any(bad0, axis=1)
    if j1 is not None and j1.ndim == 2 and j1.shape[1] >= 4 and len(j1) == len(j0):
        ji1 = j1[:, :4].astype(np.int64)
        bad1 = (ji1 < 0) | (ji1 >= n_joints)
        if w1 is not None and w1.ndim == 2 and w1.shape[1] >= 4 and len(w1) == len(j1):
            wf1 = w1[:, :4].astype(np.float64)
            bad1 = bad1 & (np.isfinite(wf1) & (wf1 > 1e-6))
        oob |= np.any(bad1, axis=1)
    return int(np.count_nonzero(oob))


def compute_lbs_matrices(joint_mats, j0, w0, j1=None, w1=None, n_verts=0, eye4=None, oob_out=None):
    """Compute normalized per-vertex 4x4 LBS matrices supporting 4-bone or 8-bone skinning (zero-weight -> I_4).

    Safely clamps out-of-range JOINTS_0/JOINTS_1 indices to avoid NumPy indexing crashes while
    optionally reporting out-of-range vertex counts into `oob_out` (dict or list).
    """
    if joint_mats is None or len(joint_mats) == 0:
        return None
    if eye4 is None:
        eye4 = np.eye(4, dtype=np.float64)
    if (
        j0 is None or w0 is None
        or len(j0) != n_verts or len(w0) != n_verts
        or j0.ndim != 2 or w0.ndim != 2 or j0.shape[1] < 4 or w0.shape[1] < 4
    ):
        return None
    pairs = [(j0[:, :4], w0[:, :4])]
    if (
        j1 is not None and w1 is not None
        and len(j1) == n_verts and len(w1) == n_verts
        and j1.ndim == 2 and w1.ndim == 2 and j1.shape[1] >= 4 and w1.shape[1] >= 4
    ):
        pairs.append((j1[:, :4], w1[:, :4]))
    M_acc = np.zeros((n_verts, 4, 4), dtype=np.float64)
    w_sum = np.zeros(n_verts, dtype=np.float64)
    n_j = len(joint_mats)
    oob_vert_mask = np.zeros(n_verts, dtype=bool) if oob_out is not None else None
    for j_part, w_part in pairs:
        j_raw_i = j_part.astype(np.int64)
        wp = np.where(np.isfinite(w_part.astype(np.float64)), np.maximum(w_part.astype(np.float64), 0.0), 0.0)
        if oob_vert_mask is not None:
            oob_vert_mask |= np.any(((j_raw_i < 0) | (j_raw_i >= n_j)) & (wp > 1e-6), axis=1)
        ji = np.clip(j_raw_i, 0, n_j - 1)
        w_sum += wp.sum(axis=1)
        for k in range(4):
            M_acc += wp[:, k, None, None] * joint_mats[ji[:, k]]
    if oob_vert_mask is not None:
        oob_cnt = int(np.count_nonzero(oob_vert_mask))
        if isinstance(oob_out, dict):
            oob_out["oob_joint_verts"] = oob_out.get("oob_joint_verts", 0) + oob_cnt
        elif isinstance(oob_out, list):
            oob_out.append(oob_cnt)
    good_w = w_sum > 1e-8
    return np.where(good_w[:, None, None], M_acc / np.maximum(w_sum[:, None, None], 1e-12), eye4[None, :, :])


_compute_lbs_matrices = compute_lbs_matrices


def batch_inv_transpose_3x3(mats):
    """Compute inv(A)^T for (V, 3, 3) matrices with safe per-vertex pseudoinverse fallback when singular."""
    det = np.linalg.det(mats)
    good = np.isfinite(det) & (np.abs(det) > 1e-12)
    inv_t = np.broadcast_to(np.eye(3, dtype=np.float64), mats.shape).copy()
    if np.all(good):
        try:
            return np.linalg.inv(mats).transpose(0, 2, 1)
        except np.linalg.LinAlgError:
            pass
    if np.any(good):
        try:
            inv_t[good] = np.linalg.inv(mats[good]).transpose(0, 2, 1)
        except np.linalg.LinAlgError:
            for vi in np.flatnonzero(good):
                try:
                    inv_t[vi] = np.linalg.inv(mats[vi]).T
                except np.linalg.LinAlgError:
                    inv_t[vi] = np.linalg.pinv(mats[vi]).T
    for vi in np.flatnonzero(~good):
        if np.all(np.isfinite(mats[vi])):
            try:
                inv_t[vi] = np.linalg.pinv(mats[vi]).T
            except np.linalg.LinAlgError:
                inv_t[vi] = np.eye(3, dtype=np.float64)
    return inv_t


_batch_inv_transpose_3x3 = batch_inv_transpose_3x3
