"""Recall-First Cascading Sieve package for zero-shot open-vocabulary manipulation."""

from .schemas import AttributeFilter, Candidate, SelectionResult, TargetSpec, Tier3Logits
from .query_parser import parse_query
from .candidate_extractor import extract_candidates, extract_hybrid_mask, resolve_repo_model_path
from .cascade_filter import filter_candidates, compute_masked_color_score
from .mask_handoff import build_target_mask, filter_foreground_depth_mask
from .trial_recorder import TrialRecorder

__all__ = [
    "AttributeFilter",
    "Candidate",
    "SelectionResult",
    "TargetSpec",
    "Tier3Logits",
    "parse_query",
    "extract_candidates",
    "extract_hybrid_mask",
    "resolve_repo_model_path",
    "filter_candidates",
    "compute_masked_color_score",
    "build_target_mask",
    "filter_foreground_depth_mask",
    "TrialRecorder",
]
