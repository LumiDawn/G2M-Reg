from __future__ import annotations

from typing import Any, Dict

def _get(config: Dict, key: str, default: Any):
    return config.get(key, default)

def _base_kwargs(benchmark: Dict) -> Dict:
    reg = benchmark["registration"]
    return dict(
        inlier_threshold=float(reg["inlier_threshold"]),
        num_node=benchmark["dataset"].get("num_node", "all"),
        use_mutual=bool(reg.get("use_mutual", False)),
        d_thre=float(reg.get("d_thre", reg["inlier_threshold"])),
        num_iterations=int(reg.get("num_iterations", 10)),
        ratio=float(reg.get("ratio", 0.2)),
        nms_radius=float(reg.get("nms_radius", reg["inlier_threshold"])),
        max_points=int(reg.get("max_points", 8000)),
        k1=int(reg.get("k1", 30)),
        k2=int(reg.get("k2", 20)),
        FS_TCD_thre=float(reg.get("FS_TCD_thre", 0.5 * reg["inlier_threshold"])),
        relax_match_num=int(reg.get("relax_match_num", 100)),
        NS_by_IC=int(reg.get("NS_by_IC", 50)),
        rco_selector_top_degree=int(reg.get("rco_selector_top_degree", 10)),
        rco_min_refine_inliers=int(reg.get("rco_min_refine_inliers", 3)),
    )

def _geometry_defaults(inlier: float) -> Dict:
    return dict(
        surface_distance_sigma=1.0 * inlier,
        surface_point_plane_sigma=0.6 * inlier,
        surface_attention_radius=2.0 * inlier,
        surface_topology_threshold=0.8 * inlier,
        verification_polish_max_translation=1.5 * inlier,
    )

def _proposal_kwargs(params: Dict, benchmark: Dict) -> Dict:
    reg = benchmark["registration"]
    return dict(
        proposal_scales=_get(params, "proposal_scales", [1.0]),
        proposal_k1=_get(params, "proposal_k1", [int(reg.get("k1", 30))]),
        proposal_k2=_get(params, "proposal_k2", [int(reg.get("k2", 20))]),
        proposal_base_seed_budget=_get(params, "proposal_base_seed_budget", 0),
        proposal_aux_seed_budget=_get(params, "proposal_aux_seed_budget", 256),
        proposal_base_anchor_keep=_get(params, "proposal_base_anchor_keep", 50),
        proposal_shortlist_per_metric=_get(params, "proposal_shortlist_per_metric", 16),
        proposal_shortlist_per_branch=_get(params, "proposal_shortlist_per_branch", 8),
        proposal_shortlist_max=_get(params, "proposal_shortlist_max", 80),
        proposal_selector_mode=_get(params, "proposal_selector_mode", "rrf"),
        proposal_enable_guided_refinement=_get(params, "proposal_enable_guided_refinement", True),
        proposal_enable_mode_voting=_get(params, "proposal_enable_mode_voting", False),
        proposal_enable_guard=_get(params, "proposal_enable_guard", True),
        proposal_guard_min_wins=_get(params, "proposal_guard_min_wins", 4),
        proposal_refine_iterations=_get(params, "proposal_refine_iterations", 3),
        proposal_verify_source_limit=_get(params, "proposal_verify_source_limit", 2048),
        proposal_refine_max_corr=_get(params, "proposal_refine_max_corr", 256),
        proposal_graph_corr=_get(params, "proposal_graph_corr", 96),
        proposal_rrf_constant=_get(params, "proposal_rrf_constant", 20.0),
        proposal_descriptor_weight=_get(params, "proposal_descriptor_weight", 0.35),
        proposal_mode_rotation_sigma_deg=_get(params, "proposal_mode_rotation_sigma_deg", 5.0),
        proposal_mode_translation_sigma=_get(params, "proposal_mode_translation_sigma", reg["inlier_threshold"]),
    )

def _surface_kwargs(params: Dict, benchmark: Dict) -> Dict:
    inlier = float(benchmark["registration"]["inlier_threshold"])
    defaults = _geometry_defaults(inlier)
    return dict(
        surface_enable=_get(params, "surface_enable", True),
        surface_mode=_get(params, "surface_mode", "fused"),
        surface_coarse_points=_get(params, "surface_coarse_points", 256),
        surface_detail_points=_get(params, "surface_detail_points", 512),
        surface_local_k=_get(params, "surface_local_k", 20),
        surface_attention_k=_get(params, "surface_attention_k", 8),
        surface_detail_keep=_get(params, "surface_detail_keep", 20),
        surface_surface_detail_keep=_get(params, "surface_surface_detail_keep", 20),
        surface_detail_max=_get(params, "surface_detail_max", 32),
        surface_detail_all=_get(params, "surface_detail_all", False),
        surface_distance_sigma=_get(params, "surface_distance_sigma", defaults["surface_distance_sigma"]),
        surface_point_plane_sigma=_get(params, "surface_point_plane_sigma", defaults["surface_point_plane_sigma"]),
        surface_normal_sigma=_get(params, "surface_normal_sigma", 0.25),
        surface_signature_sigma=_get(params, "surface_signature_sigma", 0.35),
        surface_attention_radius=_get(params, "surface_attention_radius", defaults["surface_attention_radius"]),
        surface_topology_corr=_get(params, "surface_topology_corr", 96),
        surface_topology_threshold=_get(params, "surface_topology_threshold", defaults["surface_topology_threshold"]),
        surface_group_weight=_get(params, "surface_group_weight", 1.0),
        surface_surface_group_weight=_get(params, "surface_surface_group_weight", 1.35),
        surface_guard_min_wins=_get(params, "surface_guard_min_wins", 5),
        surface_guard_evidence_margin=_get(params, "surface_guard_evidence_margin", 0.015),
        surface_guard_min_surface_ratio=_get(params, "surface_guard_min_surface_ratio", 0.98),
        surface_guard_min_topology_ratio=_get(params, "surface_guard_min_topology_ratio", 0.95),
        surface_use_normals=_get(params, "surface_use_normals", True),
        surface_use_signatures=_get(params, "surface_use_signatures", True),
        surface_use_attention_entropy=_get(params, "surface_use_attention_entropy", False),
        surface_use_topology=_get(params, "surface_use_topology", True),
        surface_use_saliency=_get(params, "surface_use_saliency", True),
    )

def _verification_kwargs(params: Dict, benchmark: Dict) -> Dict:
    defaults = _geometry_defaults(float(benchmark["registration"]["inlier_threshold"]))
    return dict(
        verification_batch_guided_refinement=_get(params, "verification_batch_guided_refinement", True),
        verification_batch_coarse_geometry=_get(params, "verification_batch_coarse_geometry", True),
        verification_shared_geometry_pyramid=_get(params, "verification_shared_geometry_pyramid", True),
        verification_geometry_batch_size=_get(params, "verification_geometry_batch_size", 96),
        verification_use_overlap_coherence=_get(params, "verification_use_overlap_coherence", True),
        verification_coherence_knn=_get(params, "verification_coherence_knn", 8),
        verification_coherence_fraction=_get(params, "verification_coherence_fraction", 0.20),
        verification_structure_group_weight=_get(params, "verification_structure_group_weight", 0.75),
        verification_use_observability=_get(params, "verification_use_observability", True),
        verification_observability_corr=_get(params, "verification_observability_corr", 96),
        verification_enable_surface_polish=_get(params, "verification_enable_surface_polish", True),
        verification_polish_keep=_get(params, "verification_polish_keep", 6),
        verification_polish_iterations=_get(params, "verification_polish_iterations", 2),
        verification_polish_max_corr=_get(params, "verification_polish_max_corr", 192),
        verification_polish_min_corr=_get(params, "verification_polish_min_corr", 12),
        verification_polish_max_rotation_deg=_get(params, "verification_polish_max_rotation_deg", 6.0),
        verification_polish_max_translation=_get(params, "verification_polish_max_translation", defaults["verification_polish_max_translation"]),
        verification_final_refinement=_get(params, "verification_final_refinement", "none"),
        verification_final_min_manifold_ratio=_get(params, "verification_final_min_manifold_ratio", 0.995),
        verification_final_min_topology_ratio=_get(params, "verification_final_min_topology_ratio", 0.98),
        verification_final_min_coherence_ratio=_get(params, "verification_final_min_coherence_ratio", 0.98),
        verification_adaptive_detail=_get(params, "verification_adaptive_detail", False),
        verification_detail_min=_get(params, "verification_detail_min", 20),
        verification_detail_agree_rank=_get(params, "verification_detail_agree_rank", 3),
        verification_return_timings=_get(params, "verification_return_timings", True),
    )

def build_matcher(config, descriptor):
    from .verification import Matcher
    from .registration import G2MReg
    reg = dict(config['registration'])
    reg.update(config['descriptors'][descriptor])
    benchmark = {'registration': reg, 'dataset': {'num_node': config['num_node']}}
    params = {}
    kwargs = _base_kwargs(benchmark)
    kwargs.update(_proposal_kwargs(params, benchmark))
    kwargs.update(_surface_kwargs(params, benchmark))
    kwargs.update(_verification_kwargs(params, benchmark))
    # Frozen Full settings differ from some historical constructor defaults.
    kwargs.update(FULL_PARAMETERS)
    matcher = Matcher(**kwargs)
    matcher.__class__ = G2MReg
    matcher.configure_fusion(config['fusion'])
    matcher.configure_phase6(profile=True)
    return matcher

FULL_PARAMETERS = {'proposal_scales': [1.0], 'proposal_base_seed_budget': 0, 'proposal_aux_seed_budget': 256, 'proposal_base_anchor_keep': 50, 'proposal_shortlist_per_metric': 16, 'proposal_shortlist_per_branch': 8, 'proposal_shortlist_max': 80, 'proposal_selector_mode': 'rrf', 'proposal_enable_guided_refinement': True, 'proposal_enable_mode_voting': False, 'proposal_enable_guard': True, 'proposal_guard_min_wins': 4, 'proposal_refine_iterations': 3, 'proposal_verify_source_limit': 2048, 'proposal_refine_max_corr': 256, 'proposal_graph_corr': 96, 'proposal_rrf_constant': 20.0, 'proposal_descriptor_weight': 0.35, 'surface_enable': True, 'surface_mode': 'fused', 'surface_coarse_points': 256, 'surface_detail_points': 512, 'surface_local_k': 20, 'surface_attention_k': 8, 'surface_detail_keep': 20, 'surface_surface_detail_keep': 20, 'surface_detail_max': 32, 'surface_detail_all': False, 'surface_normal_sigma': 0.25, 'surface_signature_sigma': 0.35, 'surface_topology_corr': 96, 'surface_group_weight': 1.0, 'surface_surface_group_weight': 1.35, 'surface_use_normals': True, 'surface_use_signatures': True, 'surface_use_attention_entropy': False, 'surface_use_topology': True, 'surface_use_saliency': True, 'verification_batch_guided_refinement': True, 'verification_batch_coarse_geometry': True, 'verification_shared_geometry_pyramid': True, 'verification_geometry_batch_size': 96, 'verification_use_overlap_coherence': True, 'verification_coherence_knn': 8, 'verification_coherence_fraction': 0.2, 'verification_structure_group_weight': 0.75, 'verification_use_observability': True, 'verification_observability_corr': 96, 'verification_enable_surface_polish': True, 'verification_polish_keep': 6, 'verification_polish_iterations': 2, 'verification_polish_max_corr': 192, 'verification_polish_min_corr': 12, 'verification_polish_max_rotation_deg': 6.0, 'verification_final_refinement': 'none', 'verification_adaptive_detail': False, 'verification_detail_min': 20, 'verification_detail_agree_rank': 3, 'verification_return_timings': True}
