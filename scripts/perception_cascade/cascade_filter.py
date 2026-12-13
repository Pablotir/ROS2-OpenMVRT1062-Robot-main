"""Latency-bounded Tier 1 -> Tier 2 -> Tier 3 candidate sieve and log-odds ranker.

Zero domain nouns, zero negative prompt instructions, and VRAM-safe micro-batching
for embedded 8 GB edge hardware.
"""

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from .schemas import AttributeFilter, Candidate, SelectionResult, TargetSpec, Tier3Logits


# OpenCV HSV color prototypes: (hue_centers_0_179, hue_tol, min_sat, min_val, max_val, is_achromatic)
_HSV_COLOR_TABLE: Dict[str, Tuple[Tuple[int, ...], int, int, int, int, bool]] = {
    "red":       ((0, 179), 12, 55, 35, 255, False),
    "crimson":   ((0, 175), 10, 65, 30, 220, False),
    "maroon":    ((0, 175), 10, 50, 20, 150, False),
    "scarlet":   ((3,),     10, 70, 50, 255, False),
    "orange":    ((14,),    10, 65, 50, 255, False),
    "amber":     ((18,),    10, 60, 50, 255, False),
    "yellow":    ((28,),    11, 55, 65, 255, False),
    "gold":      ((24,),    12, 45, 55, 255, False),
    "green":     ((60,),    22, 40, 30, 255, False),
    "lime":      ((45,),    14, 55, 60, 255, False),
    "olive":     ((42,),    14, 30, 25, 190, False),
    "emerald":   ((68,),    16, 45, 30, 240, False),
    "cyan":      ((90,),    13, 45, 45, 255, False),
    "teal":      ((88,),    14, 40, 30, 230, False),
    "turquoise": ((86,),    14, 45, 45, 255, False),
    "blue":      ((110,),   20, 40, 30, 255, False),
    "navy":      ((116,),   16, 40, 18, 150, False),
    "indigo":    ((124,),   14, 40, 20, 190, False),
    "purple":    ((140,),   18, 35, 25, 255, False),
    "violet":    ((136,),   16, 35, 30, 255, False),
    "magenta":   ((155,),   14, 45, 40, 255, False),
    "pink":      ((166, 0), 14, 25, 90, 255, False),
    "brown":     ((14,),    16, 35, 20, 155, False),
    "tan":       ((18,),    15, 25, 90, 235, False),
    "beige":     ((20,),    15, 18, 120, 250, False),
    "white":     ((),        0,  0, 165, 255, True),
    "silver":    ((),        0,  0, 110, 225, True),
    "gray":      ((),        0,  0,  55, 185, True),
    "grey":      ((),        0,  0,  55, 185, True),
    "black":     ((),        0,  0,   0,  70, True),
}


def compute_masked_color_score(rgb_bgr: np.ndarray, mask: Optional[np.ndarray], color_name: str) -> float:
    """Compute [0, 1] match score for `color_name` strictly inside candidate mask pixels."""
    spec = _HSV_COLOR_TABLE.get(color_name.strip().lower())
    if spec is None:
        return 0.5
    centers, hue_tol, min_sat, min_val, max_val, is_achrom = spec

    H_img, W_img = rgb_bgr.shape[:2]
    if mask is not None and mask.shape[:2] == (H_img, W_img) and np.any(mask > 0):
        px_bgr = rgb_bgr[mask > 0]
    else:
        px_bgr = rgb_bgr.reshape(-1, 3)

    if px_bgr.size == 0:
        return 0.0

    # Downsample very large masks deterministically for bounded Tier 1 latency
    if px_bgr.shape[0] > 8000:
        step = max(1, px_bgr.shape[0] // 8000)
        px_bgr = px_bgr[::step]

    hsv = cv2.cvtColor(px_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    h_ch, s_ch, v_ch = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    if is_achrom:
        max_sat = 65.0 if color_name.lower() != "white" else 55.0
        sat_ok = np.clip(1.0 - np.maximum(0.0, s_ch - 25.0) / max(1.0, max_sat), 0.0, 1.0)
        if color_name.lower() == "white":
            val_ok = np.clip((v_ch - 140.0) / 55.0, 0.0, 1.0)
        elif color_name.lower() == "black":
            val_ok = np.clip((85.0 - v_ch) / 50.0, 0.0, 1.0)
        else:
            mid = 0.5 * (min_val + max_val)
            half = max(25.0, 0.5 * (max_val - min_val))
            val_ok = np.clip(1.0 - np.abs(v_ch - mid) / (half * 1.35), 0.0, 1.0)
        scores = sat_ok * val_ok
    else:
        hue_dists = np.full(h_ch.shape, 999.0, dtype=np.float32)
        for c in centers:
            d = np.abs(h_ch - float(c))
            d = np.minimum(d, 180.0 - d)
            hue_dists = np.minimum(hue_dists, d)
        hue_w = np.exp(-0.5 * (hue_dists / float(max(4, hue_tol))) ** 2)
        sat_w = np.clip((s_ch - float(min_sat) * 0.5) / float(max(20, min_sat)), 0.0, 1.0)
        val_low = np.clip((v_ch - float(min_val) * 0.5) / 25.0, 0.0, 1.0)
        val_high = np.clip((float(max_val) + 25.0 - v_ch) / 35.0, 0.0, 1.0)
        scores = hue_w * sat_w * val_low * val_high

    # Blend mean pixel confidence with top-35% peak density so clear/multi-tone items still score well
    mean_s = float(np.mean(scores))
    top_k = max(1, int(0.35 * scores.size))
    top_mean = float(np.mean(np.partition(scores, -top_k)[-top_k:]))
    return float(0.65 * mean_s + 0.35 * top_mean)


def _metric_value_for_size(cand: Candidate, metric: str) -> float:
    x1, y1, x2, y2 = cand.bbox
    bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
    if cand.extent_mm is not None:
        ex, ey, ez = cand.extent_mm
        if metric == "width":
            return float(ex)
        if metric == "height":
            return float(ey)
        if metric == "length":
            return float(max(ex, ey, ez))
        if ex > 1.0 and ey > 1.0:
            return float(ex * ey)
    if metric == "width":
        return bw
    if metric == "height":
        return bh
    if metric == "length":
        return max(bw, bh)
    z_scale = (cand.centroid_cam_mm[2] / 300.0) ** 2 if cand.centroid_cam_mm is not None else 1.0
    area = float(cand.pixel_area) if cand.pixel_area > 0 else bw * bh
    return area * max(0.25, z_scale)


def _coord_for_spatial(cand: Candidate, axis: str) -> Tuple[float, bool]:
    """Return coordinate along axis ('x', 'y', 'z') and whether metric units (mm) are used."""
    idx = {"x": 0, "y": 1, "z": 2}[axis]
    if cand.centroid_cam_mm is not None:
        return float(cand.centroid_cam_mm[idx]), True
    x1, y1, x2, y2 = cand.bbox
    if axis == "x":
        return 0.5 * (x1 + x2), False
    if axis == "y":
        return 0.5 * (y1 + y2), False
    area = float(cand.pixel_area) if cand.pixel_area > 0 else float(max(1, (x2 - x1) * (y2 - y1)))
    return 1e6 / area, False


def _apply_tier1_filters(
    candidates: List[Candidate],
    tier1_filters: Sequence[AttributeFilter],
    rgb_bgr: np.ndarray,
) -> List[Candidate]:
    survivors = list(candidates)
    for f in tier1_filters:
        if not survivors:
            break
        if f.kind == "color":
            cname = str(f.params.get("color", f.name))
            scores = [compute_masked_color_score(rgb_bgr, c.mask, cname) for c in survivors]
            for c, s in zip(survivors, scores):
                c.tier_scores[f"tier1_color_{cname}"] = round(float(s), 4)
            max_s = max(scores)
            if max_s < 0.12:
                return []
            if len(survivors) == 1:
                if scores[0] < 0.14:
                    return []
            else:
                cutoff = max(0.14, max_s - 0.18, 0.55 * max_s)
                survivors = [c for c, s in zip(survivors, scores) if s >= cutoff]

        elif f.kind == "size":
            metric = str(f.params.get("metric", "size"))
            op = str(f.params.get("op", "max"))
            vals = [_metric_value_for_size(c, metric) for c in survivors]
            for c, v in zip(survivors, vals):
                c.tier_scores[f"tier1_size_{f.name}"] = round(float(v), 3)
            if len(survivors) > 1:
                best_v = max(vals) if op == "max" else min(vals)
                tol = 0.08 * max(1.0, best_v)
                survivors = [
                    c for c, v in zip(survivors, vals)
                    if (v >= best_v - tol if op == "max" else v <= best_v + tol)
                ]

        elif f.kind == "spatial":
            axis = str(f.params.get("axis", "x"))
            op = str(f.params.get("op", "min"))
            coords = [_coord_for_spatial(c, axis) for c in survivors]
            vals = [v for v, _ in coords]
            all_mm = all(is_mm for _, is_mm in coords)
            tol = 12.0 if all_mm else 12.0
            for c, v in zip(survivors, vals):
                c.tier_scores[f"tier1_spatial_{f.name}"] = round(float(v), 3)
            if len(survivors) > 1:
                best_v = max(vals) if op == "max" else min(vals)
                survivors = [
                    c for c, v in zip(survivors, vals)
                    if (v >= best_v - tol if op == "max" else v <= best_v + tol)
                ]

    return survivors


def build_tier3_view(rgb_bgr: np.ndarray, cand: Candidate, scope: str) -> np.ndarray:
    """Build masked crop (object_crop) or expanded highlighted crop (scene_context)."""
    H, W = rgb_bgr.shape[:2]
    x1, y1, x2, y2 = cand.bbox
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(W, int(x2)), min(H, int(y2))
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)

    if scope == "scene_context":
        pad_x = max(24, int(0.45 * bw))
        pad_y = max(24, int(0.45 * bh))
        vx1, vy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        vx2, vy2 = min(W, x2 + pad_x), min(H, y2 + pad_y)
        crop = rgb_bgr[vy1:vy2, vx1:vx2].copy()
        lx1, ly1 = x1 - vx1, y1 - vy1
        lx2, ly2 = x2 - vx1, y2 - vy1
        if cand.mask is not None and cand.mask.shape[:2] == (H, W) and np.any(cand.mask[y1:y2, x1:x2] > 0):
            sub_m = cand.mask[vy1:vy2, vx1:vx2]
            contours, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(crop, contours, -1, (0, 255, 0), 2)
        else:
            cv2.rectangle(crop, (lx1, ly1), (lx2, ly2), (0, 255, 0), 2)
        return crop

    # object_crop: tight crop with hole-filled outer silhouette mask and gentle outside attenuation
    pad_x = max(16, int(0.10 * bw))
    pad_y = max(16, int(0.10 * bh))
    vx1, vy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    vx2, vy2 = min(W, x2 + pad_x), min(H, y2 + pad_y)
    crop = rgb_bgr[vy1:vy2, vx1:vx2].copy()
    if cand.mask is not None and cand.mask.shape[:2] == (H, W) and np.any(cand.mask[y1:y2, x1:x2] > 0):
        sub_m_u8 = (cand.mask[vy1:vy2, vx1:vx2] > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(sub_m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(sub_m_u8, contours, -1, 255, thickness=-1)
        sub_m = sub_m_u8 > 0
        neutral = np.full_like(crop, 128, dtype=np.uint8)
        blended = (0.35 * crop.astype(np.float32) + 0.65 * neutral.astype(np.float32)).astype(np.uint8)
        crop = np.where(sub_m[:, :, None], crop, blended)
    return crop


def format_counterbalanced_prompt(opt_a: str, opt_b: str, scope: str) -> str:
    if scope == "scene_context":
        return (
            "Look at the object highlighted by the green outline and its surroundings. "
            f"Which statement is true? (A) {opt_a}. (B) {opt_b}. Reply with only A or B."
        )
    return (
        "Look closely at the object shown in the foreground. "
        f"Which statement is true? (A) {opt_a}. (B) {opt_b}. Reply with only A or B."
    )


def _apply_tier2_clip_filter(
    survivors: List[Candidate],
    tier2_filters: Sequence[AttributeFilter],
    target_spec: TargetSpec,
    rgb_bgr: np.ndarray,
    clip_backend: Any,
) -> List[Candidate]:
    cur = list(survivors)
    for f in tier2_filters:
        if not cur:
            break
        pos_txt = f"{f.pos_claim} {target_spec.base_noun}" if f.pos_claim else f"{f.name} {target_spec.base_noun}"
        neg_txt = f"{f.neg_claim} {target_spec.base_noun}" if f.neg_claim else f"{target_spec.base_noun}"
        views = [build_tier3_view(rgb_bgr, c, "object_crop") for c in cur]
        margins = clip_backend.score_text_pair(views, pos_txt, neg_txt)
        for c, m in zip(cur, margins):
            c.tier_scores[f"tier2_clip_{f.name}"] = round(float(m), 4)
        max_m = max(margins)
        if len(cur) > 1:
            cutoff = max(-0.5, max_m - 0.8)
            cur = [c for c, m in zip(cur, margins) if m >= cutoff]
        elif margins[0] < 0.0:
            cur = []
    return cur


def _run_tier3_vlm_ranking(
    survivors: List[Candidate],
    tier3_filters: Sequence[AttributeFilter],
    target_spec: TargetSpec,
    rgb_bgr: np.ndarray,
    vlm_backend: Any,
    vlm_batch_size: int = 4,
    debug_caption: bool = False,
) -> Tuple[List[Candidate], List[Tier3Logits], Dict[int, str], float]:
    """Evaluate all surviving candidates in VRAM-bounded micro-batches via counterbalanced A/B log-odds."""
    batch_items: List[Tuple[np.ndarray, str]] = []
    item_meta: List[Tuple[int, int, int, AttributeFilter, np.ndarray]] = []
    # For each (candidate, filter), build Pass 1 (A=pos, B=neg) and Pass 2 (A=neg, B=pos)
    view_cache: Dict[Tuple[int, str], np.ndarray] = {}

    for ci, cand in enumerate(survivors):
        for fi, f in enumerate(tier3_filters):
            key = (cand.candidate_id, f.scope)
            if key not in view_cache:
                view_cache[key] = build_tier3_view(rgb_bgr, cand, f.scope)
            view_img = view_cache[key]
            pos_c = f.pos_claim or f"the target {target_spec.base_noun} matches '{f.name}'"
            neg_c = f.neg_claim or f"the target {target_spec.base_noun} does not match '{f.name}'"
            p1 = format_counterbalanced_prompt(pos_c, neg_c, f.scope)
            p2 = format_counterbalanced_prompt(neg_c, pos_c, f.scope)
            idx1 = len(batch_items)
            batch_items.append((view_img, p1))
            idx2 = len(batch_items)
            batch_items.append((view_img, p2))
            item_meta.append((ci, idx1, idx2, f, view_img))

    # Micro-batch execution to keep 8 GB Jetson peak VRAM strictly bounded
    chunk = max(1, int(vlm_batch_size))
    ab_logits: List[Tuple[float, float]] = []
    for start in range(0, len(batch_items), chunk):
        sub_logits = vlm_backend.score_ab_batch(batch_items[start:start + chunk])
        ab_logits.extend(sub_logits)

    tot_log_odds: Dict[int, float] = {c.candidate_id: 0.0 for c in survivors}
    all_records: List[Tier3Logits] = []

    for ci, idx1, idx2, f, _ in item_meta:
        cand = survivors[ci]
        la1, lb1 = float(ab_logits[idx1][0]), float(ab_logits[idx1][1])
        la2, lb2 = float(ab_logits[idx2][0]), float(ab_logits[idx2][1])
        p_a1 = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, la1 - lb1))))
        p_b2 = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lb2 - la2))))
        debiased = 0.5 * ((la1 - lb1) + (lb2 - la2))
        p_deb = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, debiased))))

        tot_log_odds[cand.candidate_id] += debiased
        cand.tier_scores[f"tier3_{f.name}_log_odds"] = round(float(debiased), 4)
        all_records.append(Tier3Logits(
            candidate_id=cand.candidate_id,
            filter_name=f.name,
            scope=f.scope,
            pass1_a_logit=round(la1, 4),
            pass1_b_logit=round(lb1, 4),
            pass2_a_logit=round(la2, 4),
            pass2_b_logit=round(lb2, 4),
            p_pass1_a=round(p_a1, 4),
            p_pass2_b=round(p_b2, 4),
            debiased_log_odds=round(debiased, 4),
            p_debiased=round(p_deb, 4),
        ))

    for c in survivors:
        c.tier_scores["tier3_total_log_odds"] = round(float(tot_log_odds[c.candidate_id]), 4)

    ranked = sorted(
        survivors,
        key=lambda c: (tot_log_odds[c.candidate_id], c.confidence),
        reverse=True,
    )

    captions: Dict[int, str] = {}
    caption_ms = 0.0
    if debug_caption and hasattr(vlm_backend, "describe_crop"):
        tc0 = time.perf_counter()
        cap_prompt = (
            "In one concise sentence, describe the foreground object's color, surface material, "
            "physical shape condition, and spatial state."
        )
        for c in ranked:
            view = view_cache.get((c.candidate_id, "object_crop"))
            if view is None:
                view = build_tier3_view(rgb_bgr, c, "object_crop")
            captions[c.candidate_id] = str(vlm_backend.describe_crop(view, cap_prompt))
        caption_ms = (time.perf_counter() - tc0) * 1000.0

    return ranked, all_records, captions, caption_ms


def filter_candidates(
    candidates: List[Candidate],
    target_spec: TargetSpec,
    rgb_bgr: np.ndarray,
    vlm_backend: Any = None,
    clip_backend: Any = None,
    policy: str = "disambiguation",
    enable_tier2: bool = True,
    vlm_batch_size: int = 4,
    debug_caption: bool = False,
    n_raw: Optional[int] = None,
    min_log_odds: float = 0.20,
    min_margin: float = 0.15,
    single_min_log_odds: Optional[float] = None,
) -> SelectionResult:
    """Filter and rank candidates strictly across Tier 1 -> Tier 2 -> Tier 3 with configurable early exit."""
    t_start = time.perf_counter()
    n_raw_val = int(n_raw) if n_raw is not None else len(candidates)
    n_base = len(candidates)
    funnel = {
        "N_raw": n_raw_val,
        "N_base": n_base,
        "N_tier1": 0,
        "N_tier2": 0,
        "N_tier3": 0,
    }
    latencies: Dict[str, float] = {
        "tier1_ms": 0.0,
        "tier2_ms": 0.0,
        "tier3_ms": 0.0,
        "caption_ms": 0.0,
        "total_semantic_ms": 0.0,
    }
    surv_ids: Dict[str, List[int]] = {
        "base": [c.candidate_id for c in candidates],
        "tier1": [],
        "tier2": [],
        "tier3": [],
    }

    if not candidates:
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=None, status="NO_CANDIDATES", policy=policy,
            early_exit=False, early_exit_tier=None,
            funnel_counts=funnel, latencies_ms=latencies, surviving_ids_by_tier=surv_ids,
        )

    tier1_filters = [f for f in target_spec.filters if f.tier == 1]
    tier2_filters = [f for f in target_spec.filters if f.tier == 2]
    tier3_filters = [f for f in target_spec.filters if f.tier >= 3]

    # When Tier 2 CLIP is unavailable or disabled, promote Tier 2 filters into Tier 3 VLM
    if (not enable_tier2 or clip_backend is None) and tier2_filters:
        promoted = [
            AttributeFilter(
                name=f.name, tier=3, kind="state", scope=f.scope,
                pos_claim=f"the target {target_spec.base_noun} is {f.pos_claim or f.name}",
                neg_claim=f"the target {target_spec.base_noun} is {f.neg_claim or ('not ' + f.name)}",
                params=dict(f.params),
            )
            for f in tier2_filters
        ]
        tier3_filters = promoted + tier3_filters
        tier2_filters = []

    # ── Tier 1: Pixel / 3D Math ──────────────────────────────────────────────
    t1_0 = time.perf_counter()
    survivors = _apply_tier1_filters(candidates, tier1_filters, rgb_bgr)
    latencies["tier1_ms"] = (time.perf_counter() - t1_0) * 1000.0
    funnel["N_tier1"] = len(survivors)
    surv_ids["tier1"] = [c.candidate_id for c in survivors]

    if not survivors:
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=None, status="FILTERED_EMPTY", policy=policy,
            early_exit=False, early_exit_tier=None,
            funnel_counts=funnel, latencies_ms=latencies, surviving_ids_by_tier=surv_ids,
        )

    has_downstream_filters = bool(tier2_filters or tier3_filters)
    pruned_by_tier1 = (n_base > 1 and len(survivors) < n_base)
    if len(survivors) == 1 and (not has_downstream_filters or (policy == "disambiguation" and pruned_by_tier1)):
        winner = survivors[0]
        funnel["N_tier2"] = 0
        funnel["N_tier3"] = 0
        surv_ids["tier2"] = list(surv_ids["tier1"])
        surv_ids["tier3"] = list(surv_ids["tier1"])
        early = bool(has_downstream_filters and policy == "disambiguation" and pruned_by_tier1)
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=winner,
            status="EARLY_EXIT" if early else "SELECTED",
            policy=policy,
            early_exit=early,
            early_exit_tier=1 if early else None,
            funnel_counts=funnel,
            latencies_ms=latencies,
            surviving_ids_by_tier=surv_ids,
        )

    # ── Tier 2: Optional CLIP Material / Subtype Filtering ───────────────────
    n_before_t2 = len(survivors)
    ran_t2 = bool(tier2_filters and enable_tier2 and clip_backend is not None)
    if ran_t2:
        t2_0 = time.perf_counter()
        survivors = _apply_tier2_clip_filter(survivors, tier2_filters, target_spec, rgb_bgr, clip_backend)
        latencies["tier2_ms"] = (time.perf_counter() - t2_0) * 1000.0
    funnel["N_tier2"] = len(survivors)
    surv_ids["tier2"] = [c.candidate_id for c in survivors]

    if not survivors:
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=None, status="FILTERED_EMPTY", policy=policy,
            early_exit=False, early_exit_tier=None,
            funnel_counts=funnel, latencies_ms=latencies, surviving_ids_by_tier=surv_ids,
        )

    pruned_by_tier2 = bool(ran_t2 and n_before_t2 > 1 and len(survivors) < n_before_t2)
    pruned_so_far = pruned_by_tier1 or pruned_by_tier2
    if len(survivors) == 1 and (not tier3_filters or (policy == "disambiguation" and pruned_so_far)):
        winner = survivors[0]
        funnel["N_tier3"] = 0
        surv_ids["tier3"] = list(surv_ids["tier2"])
        early = bool(tier3_filters and policy == "disambiguation" and pruned_so_far)
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=winner,
            status="EARLY_EXIT" if early else "SELECTED",
            policy=policy,
            early_exit=early,
            early_exit_tier=2 if early else None,
            funnel_counts=funnel,
            latencies_ms=latencies,
            surviving_ids_by_tier=surv_ids,
        )

    # If no Tier 3 filters exist and multiple tied candidates remain, pick highest detector confidence
    if not tier3_filters:
        survivors.sort(key=lambda c: c.confidence, reverse=True)
        winner = survivors[0]
        funnel["N_tier3"] = len(survivors)
        surv_ids["tier3"] = [c.candidate_id for c in survivors]
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=winner, status="SELECTED", policy=policy,
            early_exit=False, early_exit_tier=None,
            funnel_counts=funnel, latencies_ms=latencies, surviving_ids_by_tier=surv_ids,
        )

    # ── Tier 3: Batched Counterbalanced A/B VLM Log-Odds Ranking ───────────────
    if vlm_backend is None:
        # Without VLM backend, pass through top confidence candidate cleanly
        winner = max(survivors, key=lambda c: c.confidence)
        funnel["N_tier3"] = len(survivors)
        surv_ids["tier3"] = [c.candidate_id for c in survivors]
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=winner, status="SELECTED", policy=policy,
            early_exit=False, early_exit_tier=None,
            funnel_counts=funnel, latencies_ms=latencies, surviving_ids_by_tier=surv_ids,
        )

    t3_0 = time.perf_counter()
    ranked, tier3_records, captions, caption_ms = _run_tier3_vlm_ranking(
        survivors=survivors,
        tier3_filters=tier3_filters,
        target_spec=target_spec,
        rgb_bgr=rgb_bgr,
        vlm_backend=vlm_backend,
        vlm_batch_size=vlm_batch_size,
        debug_caption=debug_caption,
    )
    total_t3 = (time.perf_counter() - t3_0) * 1000.0
    latencies["caption_ms"] = caption_ms
    latencies["tier3_ms"] = max(0.0, total_t3 - caption_ms)
    funnel["N_tier3"] = len(ranked)
    surv_ids["tier3"] = [c.candidate_id for c in ranked]

    winner = ranked[0]
    best_lo = float(winner.tier_scores.get("tier3_total_log_odds", 0.0))
    runner_lo = float(ranked[1].tier_scores.get("tier3_total_log_odds", 0.0)) if len(ranked) > 1 else None
    if runner_lo is not None:
        winner.tier_scores["tier3_margin_over_runner_up"] = round(best_lo - runner_lo, 4)

    # Stricter floor when only 1 candidate enters Tier 3 (no runner-up contrast to rely on)
    solo_floor = float(single_min_log_odds) if single_min_log_odds is not None else max(float(min_log_odds), 0.28)
    effective_floor = solo_floor if len(ranked) == 1 else float(min_log_odds)

    # Global noise-floor and ambiguity-margin guards
    if best_lo < effective_floor:
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=None, status="REJECTED_THRESHOLD", policy=policy,
            early_exit=False, early_exit_tier=None,
            funnel_counts=funnel, latencies_ms=latencies,
            tier3_logits=tier3_records, surviving_ids_by_tier=surv_ids, debug_captions=captions,
        )

    if runner_lo is not None and (best_lo - runner_lo) < float(min_margin):
        latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
        return SelectionResult(
            winner=None, status="REJECTED_AMBIGUOUS", policy=policy,
            early_exit=False, early_exit_tier=None,
            funnel_counts=funnel, latencies_ms=latencies,
            tier3_logits=tier3_records, surviving_ids_by_tier=surv_ids, debug_captions=captions,
        )

    latencies["total_semantic_ms"] = (time.perf_counter() - t_start) * 1000.0
    return SelectionResult(
        winner=winner, status="SELECTED", policy=policy,
        early_exit=False, early_exit_tier=None,
        funnel_counts=funnel, latencies_ms=latencies,
        tier3_logits=tier3_records, surviving_ids_by_tier=surv_ids, debug_captions=captions,
    )
