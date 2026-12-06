"""Single-winner binary mask handoff into visual servoing and Stage 1.3 / AnyGrasp."""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from .schemas import Candidate


def filter_foreground_depth_mask(
    mask: np.ndarray,
    depth_raw: Optional[np.ndarray],
    depth_scale: float,
    min_range_mm: float = 70.0,
    thickness_band_mm: float = 120.0,
    min_valid_pct: float = 10.0,
    near_field_mm: float = 75.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Strip far-background depth bleed-through from a binary mask using a front-surface anchor.

    Computes depth percentiles strictly inside `mask > 0`, anchors on the p20 front surface,
    and removes pixels whose valid depth exceeds `max(p20, min_range_mm) + thickness_band_mm`.
    Pixels with zero/invalid depth are preserved so specular or translucent regions are not erased.
    """
    fg_bool = mask > 0
    mask_px = int(np.sum(fg_bool))
    diag: Dict[str, Any] = {
        "mask_px": mask_px,
        "valid_px": 0,
        "valid_px_pct": 0.0,
        "p10_mm": 0.0,
        "p25_mm": 0.0,
        "p50_mm": 0.0,
        "p90_mm": 0.0,
        "front_anchor_mm": 0.0,
        "max_fg_mm": 0.0,
        "stripped_bg_px": 0,
        "near_field_warn": False,
    }
    if mask_px == 0 or depth_raw is None or depth_raw.shape[:2] != mask.shape[:2]:
        if mask_px > 0 and depth_raw is not None:
            diag["near_field_warn"] = True
        return np.where(fg_bool, 255, 0).astype(np.uint8), diag

    scale_to_mm = float(depth_scale) * 1000.0 if float(depth_scale) < 0.1 else float(depth_scale)
    z_mm = depth_raw.astype(np.float32) * scale_to_mm
    valid = fg_bool & np.isfinite(z_mm) & (z_mm > 1.0)
    valid_px = int(np.sum(valid))
    valid_px_pct = 100.0 * float(valid_px) / float(max(1, mask_px))
    diag["valid_px"] = valid_px
    diag["valid_px_pct"] = round(valid_px_pct, 1)

    if valid_px == 0:
        diag["near_field_warn"] = True
        return np.where(fg_bool, 255, 0).astype(np.uint8), diag

    vals = z_mm[valid]
    p10 = float(np.percentile(vals, 10.0))
    p25 = float(np.percentile(vals, 25.0))
    p50 = float(np.percentile(vals, 50.0))
    p90 = float(np.percentile(vals, 90.0))
    max_fg_mm = max(p25, float(min_range_mm)) + float(thickness_band_mm)
    min_fg_mm = max(float(min_range_mm), p25 - 110.0) if p50 >= 185.0 else 1.0

    bg_outlier = valid & ((z_mm > max_fg_mm) | (z_mm < min_fg_mm))
    stripped_px = int(np.sum(bg_outlier))
    cleaned_bool = fg_bool & (~bg_outlier)
    if not np.any(cleaned_bool):
        cleaned_bool = fg_bool
        stripped_px = 0

    diag["p10_mm"] = round(p10, 1)
    diag["p25_mm"] = round(p25, 1)
    diag["p50_mm"] = round(p50, 1)
    diag["p90_mm"] = round(p90, 1)
    diag["front_anchor_mm"] = round(p25, 1)
    diag["max_fg_mm"] = round(max_fg_mm, 1)
    diag["stripped_bg_px"] = stripped_px
    diag["near_field_warn"] = bool(valid_px_pct < float(min_valid_pct) or p25 < float(near_field_mm))

    return np.where(cleaned_bool, 255, 0).astype(np.uint8), diag


def build_target_mask(
    winner: Optional[Candidate],
    image_shape: Tuple[int, ...],
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Emit ONLY the isolated binary mask and bbox for the single winning candidate."""
    if winner is None:
        return None, None

    H, W = int(image_shape[0]), int(image_shape[1])
    x1, y1, x2, y2 = winner.bbox
    x1 = max(0, min(W - 1, int(x1)))
    y1 = max(0, min(H - 1, int(y1)))
    x2 = max(x1 + 1, min(W, int(x2)))
    y2 = max(y1 + 1, min(H, int(y2)))

    out_mask = np.zeros((H, W), dtype=np.uint8)
    if winner.mask is not None and winner.mask.shape[:2] == (H, W) and np.any(winner.mask[y1:y2, x1:x2] > 0):
        out_mask[y1:y2, x1:x2] = np.where(winner.mask[y1:y2, x1:x2] > 0, 255, 0).astype(np.uint8)
    else:
        out_mask[y1:y2, x1:x2] = 255

    return out_mask, (x1, y1, x2, y2)
