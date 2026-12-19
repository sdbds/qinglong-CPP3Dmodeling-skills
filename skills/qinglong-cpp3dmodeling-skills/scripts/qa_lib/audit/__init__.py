"""Modular VRM 1.0 / glTF 2.0 avatar audit package."""

from qa_lib.audit.eye_clearance import (
    _audit_eye_gaze_blink_clearance,
    _eye_side_from_name,
    _orbital_sample_pts,
    _ray_tris_max_t,
    _rot_yaw_pitch,
    audit_eye_clearance,
)
from qa_lib.audit.gates import evaluate_gates
from qa_lib.audit.geometry import audit_world_geometry
from qa_lib.audit.hair import audit_hair_geometry
from qa_lib.audit.materials import (
    _canonicalize_material_val,
    _decode_data_uri,
    _decode_pil_rgba,
    _hash_quantized,
    _normalize_json_val,
    _png_has_trns,
    _probe_mat_uv_linear_luminance,
    _probe_tex_linear_luminance,
    _srgb_rgb_to_linear_lum,
    _wrap_uv_coord,
    audit_images,
    audit_materials_and_uvs,
    build_material_keys,
    probe_image_dimensions,
    rasterize_uv_atlas_coverage,
    transform_uv_khr,
)
from qa_lib.audit.primitives import (
    build_mesh_keys,
    extract_world_primitives,
    validate_mesh_weights,
)
from qa_lib.audit.vrm1 import (
    _build_stable_node_keys,
    audit_vrm1_and_fingerprints,
    run_preservation_audit,
)
from qa_lib.mesh_geom import (
    _extract_open_boundary_loops,
    extract_open_boundary_loops,
)

__all__ = [
    "_audit_eye_gaze_blink_clearance",
    "_build_stable_node_keys",
    "_canonicalize_material_val",
    "_decode_data_uri",
    "_decode_pil_rgba",
    "_extract_open_boundary_loops",
    "_eye_side_from_name",
    "_hash_quantized",
    "_normalize_json_val",
    "_orbital_sample_pts",
    "_png_has_trns",
    "_probe_mat_uv_linear_luminance",
    "_probe_tex_linear_luminance",
    "_ray_tris_max_t",
    "_rot_yaw_pitch",
    "_srgb_rgb_to_linear_lum",
    "_wrap_uv_coord",
    "audit_eye_clearance",
    "audit_hair_geometry",
    "audit_images",
    "audit_materials_and_uvs",
    "audit_vrm1_and_fingerprints",
    "audit_world_geometry",
    "build_material_keys",
    "build_mesh_keys",
    "evaluate_gates",
    "extract_open_boundary_loops",
    "extract_world_primitives",
    "probe_image_dimensions",
    "rasterize_uv_atlas_coverage",
    "run_preservation_audit",
    "transform_uv_khr",
    "validate_mesh_weights",
]
