"""Open-vocabulary candidate extractor with depth-primary hybrid foreground masking.

Resolves repository models relative to package/repo paths (never brittle CWD),
runs permissive recall YOLO-World detection with `[base_noun, *distractors]` class
competition, strips background/support-surface pixels via aligned depth height
filtering + morphological cleanup, and automatically falls back to GrabCut /
LAB contrast segmentation when stereo depth is sparse or noisy.
"""

import os
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from .schemas import Candidate, TargetSpec


_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_PKG_DIR)
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)


def resolve_repo_model_path(model_name_or_path: str) -> Optional[str]:
    """Resolve model checkpoint paths cleanly relative to repo `models/` or container `/root/ros2_ws/models/`."""
    if not model_name_or_path:
        return None
    if os.path.isabs(model_name_or_path) and os.path.exists(model_name_or_path):
        return model_name_or_path
    base = os.path.basename(model_name_or_path)
    candidates = [
        "/root/ros2_ws/models/" + base,
        os.path.join(_REPO_ROOT, "models", base),
        os.path.join(_SCRIPTS_DIR, "models", base),
        os.path.join(_REPO_ROOT, model_name_or_path),
        os.path.join(_SCRIPTS_DIR, model_name_or_path),
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.abspath(path)
    return None


def _suppress_composite_boxes(
    boxes_with_scores: Sequence[Tuple[int, int, int, int, float]],
) -> List[Tuple[int, int, int, int, float]]:
    """Discard loose outer detections that wrap >=2 distinct objects or 1 much tighter high-conf object."""
    if len(boxes_with_scores) <= 1:
        return list(boxes_with_scores)
    kept: List[Tuple[int, int, int, int, float]] = []
    for i, (bx1, by1, bx2, by2, bconf) in enumerate(boxes_with_scores):
        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
        b_area = float(bw * bh)
        children: List[Tuple[int, int, int, int, float]] = []
        drop_loose_outer = False
        for j, (ax1, ay1, ax2, ay2, aconf) in enumerate(boxes_with_scores):
            if i == j:
                continue
            aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
            a_area = float(aw * ah)
            if a_area >= 0.82 * b_area:
                continue
            ix = max(0, min(bx2, ax2) - max(bx1, ax1))
            iy = max(0, min(by2, ay2) - max(by1, ay1))
            inter = float(ix * iy)
            if (inter / a_area) >= 0.55:
                children.append((ax1, ay1, ax2, ay2, aconf))
                if a_area <= 0.58 * b_area and bconf < 0.45 * aconf:
                    drop_loose_outer = True
        is_composite = drop_loose_outer
        if not is_composite and len(children) >= 2:
            for p in range(len(children)):
                for q in range(p + 1, len(children)):
                    c1, c2 = children[p], children[q]
                    w1, h1 = max(1, c1[2] - c1[0]), max(1, c1[3] - c1[1])
                    w2, h2 = max(1, c2[2] - c2[0]), max(1, c2[3] - c2[1])
                    ix = max(0, min(c1[2], c2[2]) - max(c1[0], c2[0]))
                    iy = max(0, min(c1[3], c2[3]) - max(c1[1], c2[1]))
                    inter = float(ix * iy)
                    a1, a2 = float(w1 * h1), float(w2 * h2)
                    c_iou = inter / max(1.0, a1 + a2 - inter)
                    dc = math.hypot(0.5 * (c1[0] + c1[2]) - 0.5 * (c2[0] + c2[2]), 0.5 * (c1[1] + c1[3]) - 0.5 * (c2[1] + c2[3]))
                    if c_iou < 0.35 or dc >= 0.30 * max(w1, h1, w2, h2):
                        is_composite = True
                        break
                if is_composite:
                    break
        if not is_composite:
            kept.append((bx1, by1, bx2, by2, bconf))
    return kept


def merge_same_object_fragments(
    boxes_with_scores: Sequence[Tuple[int, int, int, int, float]],
    gap_px: int = 18,
) -> List[Tuple[int, int, int, int, float]]:
    """Merge duplicate detections or small collinear fragments of one object.

    Never merges two comparable-size adjacent or parallel diagonal instances whose centers are separated.
    """
    filtered = _suppress_composite_boxes(boxes_with_scores)
    if len(filtered) <= 1:
        return list(filtered)
    merged = list(filtered)
    changed = True
    while changed:
        changed = False
        out: List[Tuple[int, int, int, int, float]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            ax1, ay1, ax2, ay2, aconf = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2, bconf = merged[j]
                aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
                bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                area_a, area_b = aw * ah, bw * bh
                ix = max(0, min(ax2, bx2) - max(ax1, bx1))
                iy = max(0, min(ay2, by2) - max(ay1, by1))
                inter = ix * iy
                iou = inter / float(max(1, area_a + area_b - inter))
                contain = inter / float(max(1, min(area_a, area_b)))
                small_frag = min(area_a, area_b) < 0.42 * max(area_a, area_b)
                vert_gap = max(0, max(ay1, by1) - min(ay2, by2))
                horiz_gap = max(0, max(ax1, bx1) - min(ax2, bx2))
                x_ov_frac = ix / float(max(1, min(aw, bw)))
                y_ov_frac = iy / float(max(1, min(ah, bh)))
                dc = math.hypot(0.5 * (ax1 + ax2) - 0.5 * (bx1 + bx2), 0.5 * (ay1 + ay2) - 0.5 * (by1 + by2))
                same_center = dc <= 0.30 * max(aw, ah, bw, bh)
                should_merge = (
                    (iou >= 0.50)
                    or (same_center and (iou >= 0.25 or contain >= 0.55))
                    or (small_frag and contain >= 0.72)
                    or (small_frag and x_ov_frac >= 0.60 and vert_gap <= gap_px)
                    or (small_frag and y_ov_frac >= 0.60 and horiz_gap <= gap_px)
                )
                if should_merge:
                    ax1, ay1 = min(ax1, bx1), min(ay1, by1)
                    ax2, ay2 = max(ax2, bx2), max(ay2, by2)
                    aconf = max(aconf, bconf)
                    used[j] = True
                    changed = True
            out.append((ax1, ay1, ax2, ay2, aconf))
        merged = out
    return _suppress_composite_boxes(merged)


def _depth_to_mm(depth_arr: np.ndarray, depth_scale: float) -> np.ndarray:
    scale_mm = float(depth_scale) * 1000.0 if float(depth_scale) < 0.1 else float(depth_scale)
    return depth_arr.astype(np.float32) * scale_mm


def _fit_local_support_depth(
    depth_mm_full: np.ndarray,
    rgb_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    d_min_mm: float = 50.0,
    d_max_mm: float = 900.0,
) -> Tuple[Optional[Tuple[float, float, float]], Optional[float], Optional[np.ndarray]]:
    """Fit exact perspective inverse-depth plane 1000/Z = a*u + b*v + c on perimeter ring."""
    H, W = depth_mm_full.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad = max(12, int(0.18 * max(bw, bh)))
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(W, x2 + pad), min(H, y2 + pad)

    patch = depth_mm_full[ry1:ry2, rx1:rx2]
    ring = np.ones(patch.shape, dtype=bool)
    ix1, iy1 = x1 - rx1, y1 - ry1
    ix2, iy2 = x2 - rx1, y2 - ry1
    ring[iy1:iy2, ix1:ix2] = False

    valid_ring = ring & (patch >= d_min_mm) & (patch <= d_max_mm)
    vs, us = np.where(valid_ring)
    bg_lab_med: Optional[np.ndarray] = None
    if len(us) >= 24:
        ds = patch[vs, us]
        # Exclude near-field chassis/manipulator pixels (< 140 mm) when table ring sits at >= 220 mm
        if float(np.percentile(ds, 75)) >= 220.0:
            far_keep = ds >= 140.0
            if int(np.sum(far_keep)) >= 24:
                vs, us, ds = vs[far_keep], us[far_keep], ds[far_keep]
        # Furthest 75% depths correspond to support surface rather than elevated neighbors
        d_cut = float(np.percentile(ds, 25))
        keep = ds >= d_cut
        if np.sum(keep) >= 18:
            us_k = (us[keep] + rx1).astype(np.float64)
            vs_k = (vs[keep] + ry1).astype(np.float64)
            inv_k = 1000.0 / ds[keep].astype(np.float64)
            A = np.column_stack([us_k, vs_k, np.ones_like(us_k)])
            coef, _, _, _ = np.linalg.lstsq(A, inv_k, rcond=None)
            pred_inv = np.clip(A @ coef, 0.5, 25.0)
            res_mm = ds[keep].astype(np.float64) - (1000.0 / pred_inv)
            mad = float(np.median(np.abs(res_mm))) * 1.4826
            inliers = np.abs(res_mm) <= max(7.0, 2.2 * mad)
            if np.sum(inliers) >= 12:
                coef, _, _, _ = np.linalg.lstsq(A[inliers], inv_k[inliers], rcond=None)
                inl_vs = vs[keep][inliers] + ry1
                inl_us = us[keep][inliers] + rx1
                ring_bgr = rgb_bgr[inl_vs, inl_us]
                if ring_bgr.shape[0] > 16:
                    ring_lab = cv2.cvtColor(ring_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
                    bg_lab_med = np.median(ring_lab, axis=0)
                return (float(coef[0]), float(coef[1]), float(coef[2])), float(np.median(ds[keep][inliers])), bg_lab_med
        return None, float(np.percentile(ds, 85)), None

    roi = depth_mm_full[y1:y2, x1:x2]
    v_roi = roi[(roi >= d_min_mm) & (roi <= d_max_mm)]
    if v_roi.size >= 20:
        return None, float(np.percentile(v_roi, 85)), None
    return None, None, None


def _keep_significant_components(mask_u8: np.ndarray, min_rel_area: float = 0.20) -> np.ndarray:
    num_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats((mask_u8 > 0).astype(np.uint8), connectivity=8)
    if num_cc <= 1:
        return (mask_u8 > 0).astype(np.uint8) * 255
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(np.max(areas))
    if max_area <= 0:
        return np.zeros_like(mask_u8)
    keep = np.zeros_like(mask_u8)
    for idx in range(1, num_cc):
        if int(stats[idx, cv2.CC_STAT_AREA]) >= max(32, int(min_rel_area * max_area)):
            keep[cc_map == idx] = 255
    return keep


def _smooth_outline_fill(mask_u8: np.ndarray, eps_frac: float = 0.0045) -> np.ndarray:
    """Fill enclosed interior holes and smooth jagged outer boundaries via external contours."""
    if not np.any(mask_u8 > 0):
        return np.zeros_like(mask_u8)
    cnts, _ = cv2.findContours((mask_u8 > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask_u8)
    smoothed = []
    for cnt in cnts:
        if cv2.contourArea(cnt) < 25.0:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.0, float(eps_frac) * peri), True)
        smoothed.append(approx)
    if smoothed:
        cv2.drawContours(out, smoothed, -1, 255, cv2.FILLED)
    return out


def _grabcut_or_contrast_fallback(rgb_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[np.ndarray, str]:
    """Fallback segmentation when stereo depth is sparse, noisy, or absent."""
    H, W = rgb_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    bbox_area = float(bw * bh)

    pad = max(8, int(0.15 * max(bw, bh)))
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(W, x2 + pad), min(H, y2 + pad)
    patch = rgb_bgr[ry1:ry2, rx1:rx2]
    ph, pw = patch.shape[:2]

    lx1, ly1 = x1 - rx1, y1 - ry1
    lx2, ly2 = x2 - rx1, y2 - ry1

    if bw >= 16 and bh >= 16:
        try:
            gc_mask = np.full((ph, pw), cv2.GC_BGD, dtype=np.uint8)
            gc_mask[ly1:ly2, lx1:lx2] = cv2.GC_PR_FGD
            mx = max(2, int(0.28 * bw))
            my = max(2, int(0.28 * bh))
            if (lx2 - lx1) > 2 * mx and (ly2 - ly1) > 2 * my:
                gc_mask[ly1 + my:ly2 - my, lx1 + mx:lx2 - mx] = cv2.GC_FGD
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(patch, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            fg_sub = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            fg_sub = _smooth_outline_fill(_keep_significant_components(fg_sub[ly1:ly2, lx1:lx2]))
            cov = float(np.sum(fg_sub > 0)) / bbox_area
            if 0.05 <= cov <= 0.94:
                full = np.zeros((H, W), dtype=np.uint8)
                full[y1:y2, x1:x2] = fg_sub
                return full, "grabcut"
        except Exception:
            pass

    roi = rgb_bgr[y1:y2, x1:x2]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_pixels = np.concatenate([lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0)
    bg_med = np.median(border_pixels, axis=0)
    dist_u8 = np.clip(np.linalg.norm(lab - bg_med[None, None, :], axis=-1) * 2.5, 0, 255).astype(np.uint8)
    _, otsu = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    otsu = _smooth_outline_fill(_keep_significant_components(otsu))
    cov = float(np.sum(otsu > 0)) / bbox_area
    full = np.zeros((H, W), dtype=np.uint8)
    if cov >= 0.04:
        full[y1:y2, x1:x2] = otsu
        return full, "color_contrast"

    full[y1:y2, x1:x2] = 255
    return full, "bbox"


def extract_hybrid_mask(
    rgb_bgr: np.ndarray,
    depth_raw: Optional[np.ndarray],
    depth_scale: float,
    bbox: Tuple[int, int, int, int],
    height_thresh_mm: float = 8.0,
    mask_backend: str = "hybrid",
    mobilesam_model: Any = None,
) -> Tuple[np.ndarray, str, float]:
    """Zero-VRAM outline-guided depth + contour fill mask with GrabCut/contrast fallback."""
    H, W = rgb_bgr.shape[:2]
    x1 = max(0, min(W - 1, int(bbox[0])))
    y1 = max(0, min(H - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(W, int(bbox[2])))
    y2 = max(y1 + 1, min(H, int(bbox[3])))
    clamped = (x1, y1, x2, y2)
    bbox_area = float((x2 - x1) * (y2 - y1))

    if mask_backend == "mobilesam" and mobilesam_model is not None:
        try:
            res = mobilesam_model(rgb_bgr, bboxes=[[x1, y1, x2, y2]], verbose=False)
            if res and len(res) > 0 and res[0].masks is not None and len(res[0].masks.data) > 0:
                m_raw = res[0].masks.data[0].cpu().numpy()
                m_u8 = (cv2.resize((m_raw > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8)
                return m_u8, "mobilesam", float(np.sum(m_u8[y1:y2, x1:x2] > 0)) / bbox_area
        except Exception:
            pass

    depth_cov = 0.0
    if depth_raw is not None and depth_raw.shape[:2] == (H, W):
        depth_mm_full = _depth_to_mm(depth_raw, depth_scale)
        roi_d = depth_mm_full[y1:y2, x1:x2]
        valid_roi = (roi_d >= 50.0) & (roi_d <= 900.0)
        valid_frac = float(np.sum(valid_roi)) / bbox_area

        if valid_frac >= 0.15:
            inv_coef, fallback_bg_d, bg_lab_med = _fit_local_support_depth(depth_mm_full, rgb_bgr, clamped)
            if inv_coef is not None:
                a, b, c = inv_coef
                uu, vv = np.meshgrid(np.arange(x1, x2, dtype=np.float32), np.arange(y1, y2, dtype=np.float32))
                inv_pred = np.clip(a * uu + b * vv + c, 0.5, 25.0)
                surf_d = 1000.0 / inv_pred
            elif fallback_bg_d is not None:
                surf_d = np.full(roi_d.shape, float(fallback_bg_d), dtype=np.float32)
            else:
                surf_d = None

            if surf_d is not None:
                elev_raw = np.where(valid_roi, surf_d - roi_d, 0.0).astype(np.float32)
                w_num = cv2.GaussianBlur(np.where(valid_roi, elev_raw, 0.0), (5, 5), 0)
                w_den = cv2.GaussianBlur(valid_roi.astype(np.float32), (5, 5), 0)
                elev_smooth = np.where(w_den > 1e-3, w_num / np.maximum(w_den, 1e-3), 0.0)

                fg_depth = valid_roi & (elev_smooth >= float(height_thresh_mm)) & (elev_smooth <= 400.0)
                # Strip isolated near-field wrist/chassis intrusion before building outer outline
                if np.any(fg_depth):
                    fg_vals = roi_d[fg_depth]
                    if fg_vals.size >= 24:
                        p25_fg = float(np.percentile(fg_vals, 25.0))
                        p50_fg = float(np.percentile(fg_vals, 50.0))
                        if p50_fg >= 185.0:
                            fg_depth &= (roi_d >= max(70.0, p25_fg - 110.0))

                fg_core_u8 = np.where(fg_depth, 255, 0).astype(np.uint8)
                fg_core_u8 = cv2.morphologyEx(fg_core_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                fg_core_u8 = _keep_significant_components(fg_core_u8, min_rel_area=0.20)

                if np.any(fg_core_u8 > 0):
                    # Seal clear/specular gaps ONLY within a tight envelope of the 3D core using crisp outlines,
                    # blocking both flat table depth (< 5 mm) and darker table shadows.
                    roi_bgr = rgb_bgr[y1:y2, x1:x2]
                    gray_blur = cv2.GaussianBlur(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                    edges = cv2.Canny(gray_blur, 45, 130)
                    flat_bg = valid_roi & (elev_smooth < 5.0)
                    near_band = cv2.dilate(fg_core_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
                    non_shadow = np.ones(roi_d.shape, dtype=bool)
                    if bg_lab_med is not None:
                        l_ch = cv2.GaussianBlur(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)[:, :, 0], (5, 5), 0).astype(np.float32)
                        non_shadow = l_ch >= (float(bg_lab_med[0]) - 12.0)

                    outline_seal = (edges > 0) & near_band & (~flat_bg) & non_shadow
                    combined_u8 = np.where((fg_core_u8 > 0) | outline_seal, 255, 0).astype(np.uint8)
                    combined_u8 = cv2.morphologyEx(combined_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    combined_u8 = _keep_significant_components(combined_u8, min_rel_area=0.22)
                    combined_u8 = _smooth_outline_fill(combined_u8, eps_frac=0.005)
                    # Strip any flat table pixels introduced along smoothed polygon chords outside the object
                    combined_u8[flat_bg & (fg_core_u8 == 0)] = 0
                    combined_u8 = _smooth_outline_fill(combined_u8, eps_frac=0.004)
                else:
                    combined_u8 = fg_core_u8

                depth_cov = float(np.sum(combined_u8 > 0)) / bbox_area
                if 0.06 <= depth_cov <= 0.90:
                    full = np.zeros((H, W), dtype=np.uint8)
                    full[y1:y2, x1:x2] = combined_u8
                    return full, "depth_hybrid", depth_cov

    fg_full, src = _grabcut_or_contrast_fallback(rgb_bgr, clamped)
    return fg_full, src, depth_cov


def _compute_3d_stats(
    mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    depth_raw: Optional[np.ndarray],
    depth_scale: float,
    intrinsics: Optional[Dict[str, float]],
    T_cam_wrist: Optional[np.ndarray] = None,
    q_joints: Optional[Dict[str, float]] = None,
    fk_fn: Optional[Callable[[Dict[str, float]], np.ndarray]] = None,
) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]]]:
    if depth_raw is None or intrinsics is None:
        return None, None, None
    depth_mm = _depth_to_mm(depth_raw, depth_scale)
    x1, y1, x2, y2 = bbox
    sub_m = mask[y1:y2, x1:x2] > 0
    sub_d = depth_mm[y1:y2, x1:x2]
    valid = sub_m & (sub_d >= 50.0) & (sub_d <= 900.0)
    vs_l, us_l = np.where(valid)
    if len(us_l) < 8:
        # Try entire bbox valid depth as secondary geometry estimate
        valid = (sub_d >= 50.0) & (sub_d <= 900.0)
        vs_l, us_l = np.where(valid)
        if len(us_l) < 5:
            return None, None, None

    us = us_l.astype(np.float64) + float(x1)
    vs = vs_l.astype(np.float64) + float(y1)
    zs = sub_d[vs_l, us_l].astype(np.float64)
    fx = float(intrinsics.get("fx", 385.0))
    fy = float(intrinsics.get("fy", 385.0))
    cx = float(intrinsics.get("cx", 320.0))
    cy = float(intrinsics.get("cy", 240.0))

    xs = (us - cx) * zs / max(1.0, fx)
    ys = (vs - cy) * zs / max(1.0, fy)
    pts_cam = np.stack([xs, ys, zs], axis=-1)

    med_cam = (float(np.median(xs)), float(np.median(ys)), float(np.median(zs)))
    ext_mm = (
        float(np.percentile(xs, 95) - np.percentile(xs, 5)),
        float(np.percentile(ys, 95) - np.percentile(ys, 5)),
        float(np.percentile(zs, 95) - np.percentile(zs, 5)),
    )

    cent_base = None
    if T_cam_wrist is not None and q_joints is not None and fk_fn is not None:
        try:
            T_base_cam = fk_fn(q_joints) @ T_cam_wrist
            p_h = np.array([med_cam[0], med_cam[1], med_cam[2], 1.0], dtype=np.float64)
            pb = T_base_cam @ p_h
            cent_base = (float(pb[0]), float(pb[1]), float(pb[2]))
        except Exception:
            cent_base = None
    return med_cam, cent_base, ext_mm


def extract_candidates(
    rgb_bgr: np.ndarray,
    depth_raw: Optional[np.ndarray],
    depth_scale: float,
    intrinsics: Optional[Dict[str, float]],
    detector_model: Any,
    target_spec: TargetSpec,
    conf_thresh: float = 0.20,
    iou_thresh: float = 0.55,
    mask_backend: str = "hybrid",
    mobilesam_model: Any = None,
    height_thresh_mm: float = 8.0,
    detect_fn: Optional[Callable[..., Any]] = None,
    cycle_one_rotation: bool = True,
    T_cam_wrist: Optional[np.ndarray] = None,
    q_joints: Optional[Dict[str, float]] = None,
    fk_fn: Optional[Callable[[Dict[str, float]], np.ndarray]] = None,
    precomputed_detections: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Candidate], Dict[str, int]]:
    """Run class-competitive YOLO-World detection + hybrid foreground mask extraction.

    Prompt classes are ordered as `[base_noun, *distractors]`. With `agnostic_nms=True`,
    any region whose top-scoring class belongs to a distractor (`cls_id != 0`) is discarded.
    """
    H, W = rgb_bgr.shape[:2]
    target_prompts = [target_spec.base_noun]
    raw_q_clean = target_spec.raw_query.strip()
    if raw_q_clean and raw_q_clean.lower() != target_spec.base_noun.strip().lower():
        target_prompts.append(raw_q_clean)
    distractor_prompts = [d for d in target_spec.distractors if d.lower() not in {t.lower() for t in target_prompts}]
    prompt_classes = target_prompts + distractor_prompts

    raw_items: List[Tuple[int, int, int, int, int, float]] = []
    if precomputed_detections is not None:
        target_id_set = {0}
        for det in precomputed_detections:
            bx1, by1, bx2, by2 = map(int, det["bbox"])
            cid = int(det.get("class_id", 0))
            conf = float(det.get("confidence", 0.5))
            raw_items.append((max(0, bx1), max(0, by1), min(W, bx2), min(H, by2), cid, conf))
    else:
        target_id_set = set(range(len(target_prompts)))
        if hasattr(detector_model, "set_classes"):
            cached_cls = getattr(detector_model, "_cascade_prompt_classes", None)
            if cached_cls != list(prompt_classes):
                detector_model.set_classes(prompt_classes)
                try:
                    setattr(detector_model, "_cascade_prompt_classes", list(prompt_classes))
                except Exception:
                    pass
        target_ids = sorted(target_id_set)
        if detect_fn is not None:
            results = detect_fn(
                detector_model, rgb_bgr, conf=conf_thresh, iou=iou_thresh,
                target_class_ids=target_ids, cycle_one_rotation=cycle_one_rotation,
            )
        else:
            results = detector_model(rgb_bgr, verbose=False, conf=conf_thresh, iou=iou_thresh, agnostic_nms=True)
        if results and len(results) > 0 and getattr(results[0], "boxes", None) is not None:
            for det_item in results[0].boxes:
                bx1, by1, bx2, by2 = map(int, det_item.xyxy[0].tolist())
                cid = int(det_item.cls[0].item())
                conf = float(det_item.conf[0].item()) if getattr(det_item, "conf", None) is not None else 0.5
                raw_items.append((max(0, bx1), max(0, by1), min(W, bx2), min(H, by2), cid, conf))

    n_raw = len(raw_items)
    # Discard distractors via class competition: retain detections whose winning class is in target_id_set.
    base_raw = [(x1, y1, x2, y2, conf) for (x1, y1, x2, y2, cid, conf) in raw_items if cid in target_id_set and (x2 - x1) >= 8 and (y2 - y1) >= 8]
    merged_base = merge_same_object_fragments(base_raw, gap_px=18)

    candidates: List[Candidate] = []
    for x1, y1, x2, y2, conf in merged_base:
        mask, m_src, d_cov = extract_hybrid_mask(
            rgb_bgr=rgb_bgr,
            depth_raw=depth_raw,
            depth_scale=depth_scale,
            bbox=(x1, y1, x2, y2),
            height_thresh_mm=height_thresh_mm,
            mask_backend=mask_backend,
            mobilesam_model=mobilesam_model,
        )
        px_area = int(np.sum(mask > 0))
        # --- BEGIN OPTIONAL FILTER: >40% frame-area background guard (comment out lines below to disable) ---
        if precomputed_detections is None:
            _rect_area = float((x2 - x1) * (y2 - y1))
            _frame_area = float(H * W)
            if _rect_area > 0.40 * _frame_area or px_area > int(0.35 * _frame_area):
                continue
        # --- END OPTIONAL FILTER: >40% frame-area background guard ---
        # Drop small frame-border slivers barely poking into the viewport edge
        if precomputed_detections is None:
            on_border = (x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2)
            if on_border and px_area < 4500 and (min(x2 - x1, y2 - y1) < 95 or (d_cov < 0.08 and conf < 0.20)):
                continue
        # Ultra-low confidence tail (< 0.08) must be a bounded 3D object (rejects giant background ghosts)
        if precomputed_detections is None and conf < 0.08:
            if m_src != "depth_hybrid" or px_area < 1200 or not (0.15 <= d_cov <= 0.78):
                continue
        c_cam, c_base, ext_mm = _compute_3d_stats(
            mask=mask,
            bbox=(x1, y1, x2, y2),
            depth_raw=depth_raw,
            depth_scale=depth_scale,
            intrinsics=intrinsics,
            T_cam_wrist=T_cam_wrist,
            q_joints=q_joints,
            fk_fn=fk_fn,
        )
        candidates.append(Candidate(
            candidate_id=len(candidates),
            bbox=(x1, y1, x2, y2),
            raw_class=target_spec.base_noun,
            class_id=0,
            confidence=conf,
            mask=mask,
            mask_source=m_src,
            depth_coverage=d_cov,
            centroid_cam_mm=c_cam,
            centroid_base_mm=c_base,
            extent_mm=ext_mm,
            pixel_area=px_area,
        ))

    return candidates, {"N_raw": n_raw, "N_base": len(candidates)}
