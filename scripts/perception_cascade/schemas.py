"""Domain-agnostic schema definitions for the Recall-First Cascading Sieve."""

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class AttributeFilter:
    """Single parsed target attribute tagged by compute tier and visual scope."""

    name: str
    tier: int  # 1 = pixel/3D math, 2 = CLIP embedding, 3 = VLM state/relation
    kind: str  # "color" | "size" | "spatial" | "material_embedding" | "state"
    scope: str = "object_crop"  # "object_crop" | "scene_context"
    pos_claim: Optional[str] = None
    neg_claim: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttributeFilter":
        return cls(
            name=str(data["name"]),
            tier=int(data["tier"]),
            kind=str(data["kind"]),
            scope=str(data.get("scope", "object_crop")),
            pos_claim=data.get("pos_claim"),
            neg_claim=data.get("neg_claim"),
            params=dict(data.get("params") or {}),
        )


@dataclass
class TargetSpec:
    """Structured open-vocabulary target representation compiled from raw text."""

    raw_query: str
    base_noun: str
    distractors: List[str] = field(default_factory=list)
    filters: List[AttributeFilter] = field(default_factory=list)
    parser_mode: str = "rule"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_query": self.raw_query,
            "base_noun": self.base_noun,
            "distractors": list(self.distractors),
            "filters": [f.to_dict() for f in self.filters],
            "parser_mode": self.parser_mode,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TargetSpec":
        return cls(
            raw_query=str(data["raw_query"]),
            base_noun=str(data["base_noun"]),
            distractors=list(data.get("distractors") or []),
            filters=[AttributeFilter.from_dict(f) for f in (data.get("filters") or [])],
            parser_mode=str(data.get("parser_mode", "rule")),
        )


@dataclass
class Candidate:
    """Detected object instance with isolated binary mask and 3D geometry."""

    candidate_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    raw_class: str
    class_id: int
    confidence: float
    mask: Optional[np.ndarray] = None  # uint8 (H, W) values {0, 255}
    mask_source: str = "none"
    depth_coverage: float = 0.0
    centroid_cam_mm: Optional[Tuple[float, float, float]] = None
    centroid_base_mm: Optional[Tuple[float, float, float]] = None
    extent_mm: Optional[Tuple[float, float, float]] = None
    pixel_area: int = 0
    tier_scores: Dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self, mask_file: Optional[str] = None) -> Dict[str, Any]:
        return {
            "candidate_id": int(self.candidate_id),
            "bbox": [int(v) for v in self.bbox],
            "raw_class": str(self.raw_class),
            "class_id": int(self.class_id),
            "confidence": float(self.confidence),
            "mask_source": str(self.mask_source),
            "depth_coverage": round(float(self.depth_coverage), 4),
            "centroid_cam_mm": [round(float(x), 2) for x in self.centroid_cam_mm] if self.centroid_cam_mm is not None else None,
            "centroid_base_mm": [round(float(x), 2) for x in self.centroid_base_mm] if self.centroid_base_mm is not None else None,
            "extent_mm": [round(float(x), 2) for x in self.extent_mm] if self.extent_mm is not None else None,
            "pixel_area": int(self.pixel_area),
            "tier_scores": dict(self.tier_scores),
            "mask_file": mask_file,
        }


@dataclass
class Tier3Logits:
    """Raw counterbalanced A/B logits and debiased score for one candidate-filter evaluation."""

    candidate_id: int
    filter_name: str
    scope: str
    pass1_a_logit: float
    pass1_b_logit: float
    pass2_a_logit: float
    pass2_b_logit: float
    p_pass1_a: float
    p_pass2_b: float
    debiased_log_odds: float
    p_debiased: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SelectionResult:
    """Output of filter_candidates containing winner and full cascade telemetry."""

    winner: Optional[Candidate]
    status: str
    policy: str
    early_exit: bool
    early_exit_tier: Optional[int]
    funnel_counts: Dict[str, int]
    latencies_ms: Dict[str, float]
    tier3_logits: List[Tier3Logits] = field(default_factory=list)
    surviving_ids_by_tier: Dict[str, List[int]] = field(default_factory=dict)
    debug_captions: Dict[int, str] = field(default_factory=dict)

    def to_metrics_dict(self) -> Dict[str, Any]:
        return {
            "winner_id": int(self.winner.candidate_id) if self.winner is not None else None,
            "winner_bbox": [int(v) for v in self.winner.bbox] if self.winner is not None else None,
            "status": self.status,
            "policy": self.policy,
            "early_exit": bool(self.early_exit),
            "early_exit_tier": self.early_exit_tier,
            "funnel_counts": dict(self.funnel_counts),
            "latencies_ms": {k: round(float(v), 3) for k, v in self.latencies_ms.items()},
            "surviving_ids_by_tier": {k: list(v) for k, v in self.surviving_ids_by_tier.items()},
            "tier3_logits": [t.to_dict() for t in self.tier3_logits],
            "debug_captions": {str(k): v for k, v in self.debug_captions.items()},
        }
