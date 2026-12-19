"""Production topology quality-gate modules: quad-edge reconstruction, anatomy flow, and T1-T6 gates."""

from .anatomy import (
    _count_topological_joint_rings,
    _estimate_torso_bands_via_edges,
    _unit_vec,
    analyze_body_topology,
    analyze_face_topology,
    count_cross_section_rings,
)
from .gates import evaluate_topology_gates, inspect_topology
from .mesh_metrics import (
    compute_closed_shell_metrics,
    compute_triangle_quality,
    extract_quad_edges,
)

__all__ = [
    "extract_quad_edges",
    "compute_closed_shell_metrics",
    "compute_triangle_quality",
    "analyze_face_topology",
    "count_cross_section_rings",
    "_count_topological_joint_rings",
    "_estimate_torso_bands_via_edges",
    "_unit_vec",
    "analyze_body_topology",
    "inspect_topology",
    "evaluate_topology_gates",
]
