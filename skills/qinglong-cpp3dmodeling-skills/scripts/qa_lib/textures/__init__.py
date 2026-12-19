"""Modular texture atlas, UV forensics, high-res 1024px garment diff, and per-motif verification package."""

from qa_lib.textures.atlas_audit import (
    audit_single_atlas,
    collect_model_texture_bindings,
    evaluate_model_textures,
)
from qa_lib.textures.channel_audit import (
    audit_normal_maps,
    audit_orm_channels,
    audit_outline_masks,
    audit_shade_maps,
    build_atlas_review_row,
)
from qa_lib.textures.highres_diff import (
    align_view_1024,
    evaluate_highres_view,
    hf_edge_match_maps,
    lab_structure_grad,
    masked_ssim_l,
    save_highres_detail_diff,
)
from qa_lib.textures.motif_eval import (
    check_motif_asymmetry,
    evaluate_garment_motifs,
    evaluate_views_and_motifs,
    hex_to_lab,
    motif_box_to_canvas_px,
    register_roi_shift,
    render_motif_row,
)
from qa_lib.textures.uv_ops import (
    apply_uv_transform,
    are_lr_mirror_twins,
    compute_uv_stretch_and_density,
    decode_data_uri,
    draw_banner,
    load_glb_image_rgba,
    rasterize_uv_triangles,
    resize_rgba,
    tex_source_and_sampler,
    wrap_uv_coord,
)

__all__ = [
    "align_view_1024",
    "apply_uv_transform",
    "are_lr_mirror_twins",
    "audit_normal_maps",
    "audit_orm_channels",
    "audit_outline_masks",
    "audit_shade_maps",
    "audit_single_atlas",
    "build_atlas_review_row",
    "check_motif_asymmetry",
    "collect_model_texture_bindings",
    "compute_uv_stretch_and_density",
    "decode_data_uri",
    "draw_banner",
    "evaluate_garment_motifs",
    "evaluate_highres_view",
    "evaluate_model_textures",
    "evaluate_views_and_motifs",
    "hex_to_lab",
    "hf_edge_match_maps",
    "lab_structure_grad",
    "load_glb_image_rgba",
    "masked_ssim_l",
    "motif_box_to_canvas_px",
    "rasterize_uv_triangles",
    "register_roi_shift",
    "render_motif_row",
    "resize_rgba",
    "save_highres_detail_diff",
    "tex_source_and_sampler",
    "wrap_uv_coord",
]
