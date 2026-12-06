#!/usr/bin/env python3
"""Offline replay & regression benchmark comparing legacy vs cascade perception modes.

Evaluates three modes on identical recorded trial bundles (`rgb.png`, `depth.npy`, `meta.json`):
  1. legacy                 (single-candidate gate baseline)
  2. cascade_disambiguation (early exit when N == 1 after cheaper tier)
  3. cascade_strict         (early skip of multi-way ranking, still verifies Tier 3 on survivor)

Zero hardcoded physical object nouns: all semantics come dynamically from each trial's query/spec.
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from perception_cascade import (  # noqa: E402
    Candidate,
    TargetSpec,
    build_target_mask,
    extract_candidates,
    filter_candidates,
    parse_query,
)
from perception_cascade.backends import CLIPTier2Backend, SmolVLM2CascadeBackend  # noqa: E402
from perception_cascade.cascade_filter import build_tier3_view, format_counterbalanced_prompt  # noqa: E402
from perception_cascade.candidate_extractor import resolve_repo_model_path  # noqa: E402


def compute_box_iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    xA = max(int(box_a[0]), int(box_b[0]))
    yA = max(int(box_a[1]), int(box_b[1]))
    xB = min(int(box_a[2]), int(box_b[2]))
    yB = min(int(box_a[3]), int(box_b[3]))
    inter = max(0, xB - xA) * max(0, yB - yA)
    area_a = max(1, (int(box_a[2]) - int(box_a[0])) * (int(box_a[3]) - int(box_a[1])))
    area_b = max(1, (int(box_b[2]) - int(box_b[0])) * (int(box_b[3]) - int(box_b[1])))
    return float(inter) / float(area_a + area_b - inter)


class RecordedLogitMockVLM:
    """Deterministic offline VLM replay backend reading pre-recorded or oracle per-region scores."""

    def __init__(self, trial_meta: Dict[str, Any]):
        self.meta = trial_meta
        self.call_count = 0

    def _lookup_cand_scores(self, view_bgr: np.ndarray, prompt_text: str) -> Tuple[float, float]:
        # Match against pre-stored mock oracle entries or recorded tier3_logits
        mock_vlm = self.meta.get("mock_vlm_scores") or {}
        if mock_vlm:
            # Find key whose claim substring appears inside prompt_text and best matches crop
            for key, entry in mock_vlm.items():
                pos_kw = str(entry.get("pos_hint", ""))
                neg_kw = str(entry.get("neg_hint", ""))
                if pos_kw and pos_kw in prompt_text:
                    # Determine whether prompt placed pos_kw in (A) or (B)
                    a_part = prompt_text.split("(B)")[0] if "(B)" in prompt_text else prompt_text
                    if pos_kw in a_part:
                        return float(entry["pass1_a"]), float(entry["pass1_b"])
                    return float(entry["pass2_a"]), float(entry["pass2_b"])
                if neg_kw and neg_kw in prompt_text:
                    a_part = prompt_text.split("(B)")[0] if "(B)" in prompt_text else prompt_text
                    if neg_kw in a_part:
                        return float(entry["pass2_a"]), float(entry["pass2_b"])
                    return float(entry["pass1_a"]), float(entry["pass1_b"])
        return 0.5, 0.0

    def score_ab_batch(self, items: Sequence[Tuple[np.ndarray, str]]) -> List[Tuple[float, float]]:
        self.call_count += len(items)
        return [self._lookup_cand_scores(v, p) for v, p in items]


class RegionalMockVLM:
    """Spatial-region oracle VLM backend used for offline regression when live weights aren't loaded."""

    def __init__(self, region_scores: List[Dict[str, Any]]):
        """Each item in region_scores: {'bbox': [x1,y1,x2,y2], 'pos_hint': str, 'pass1': (a,b), 'pass2': (a,b)}."""
        self.region_scores = region_scores
        self.call_count = 0

    def _infer_one(self, view_bgr: np.ndarray, prompt_text: str) -> Tuple[float, float]:
        # Identify which candidate this crop depicts by mean intensity tag or order;
        # wait: offline bundles store candidate masks/boxes so RegionalMockVLM inspects image statistics
        mean_bgr = np.mean(view_bgr, axis=(0, 1)) if view_bgr.size > 0 else np.zeros(3)
        best_entry = None
        best_dist = 1e9
        for entry in self.region_scores:
            sig = entry.get("mean_bgr_sig")
            if sig is None:
                continue
            d = float(np.linalg.norm(mean_bgr - np.asarray(sig, dtype=np.float32)))
            pos_hint = str(entry.get("pos_hint", ""))
            if pos_hint and pos_hint in prompt_text and d < best_dist:
                best_dist = d
                best_entry = entry
        if best_entry is None and self.region_scores:
            best_entry = self.region_scores[0]
        if best_entry is None:
            return 0.1, 0.1
        pos_hint = str(best_entry.get("pos_hint", ""))
        a_seg = prompt_text.split("(B)")[0] if "(B)" in prompt_text else prompt_text
        if pos_hint and pos_hint in a_seg:
            return tuple(best_entry["pass1"])
        return tuple(best_entry["pass2"])

    def score_ab_batch(self, items: Sequence[Tuple[np.ndarray, str]]) -> List[Tuple[float, float]]:
        self.call_count += len(items)
        # Simulate tiny compute time so Mean/P95 latency comparisons are well-formed
        time.sleep(0.002 * len(items))
        return [self._infer_one(v, p) for v, p in items]


def _load_trial_bundles(dataset_dir: str) -> List[Tuple[str, np.ndarray, Optional[np.ndarray], Dict[str, Any]]]:
    bundles: List[Tuple[str, np.ndarray, Optional[np.ndarray], Dict[str, Any]]] = []
    for root, dirs, files in os.walk(dataset_dir):
        if "meta.json" in files and "rgb.png" in files:
            meta_path = os.path.join(root, "meta.json")
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            rgb = cv2.imread(os.path.join(root, "rgb.png"))
            depth_path = os.path.join(root, "depth.npy")
            depth = np.load(depth_path) if os.path.exists(depth_path) else None
            if rgb is not None:
                bundles.append((root, rgb, depth, meta))
    bundles.sort(key=lambda x: x[0])
    return bundles


def _evaluate_legacy_single_candidate(
    rgb: np.ndarray,
    depth: Optional[np.ndarray],
    meta: Dict[str, Any],
    spec: TargetSpec,
    detector_model: Any,
    vlm_backend: Any,
    mask_backend: str,
) -> Tuple[Optional[Tuple[int, int, int, int]], float, int]:
    """Replay legacy sequential baseline: first base detection inspected without Tier 1/ranking."""
    t0 = time.perf_counter()
    pre_dets = meta.get("raw_detections") if detector_model is None else None
    cands, _ = extract_candidates(
        rgb_bgr=rgb,
        depth_raw=depth,
        depth_scale=float(meta.get("depth_scale", 0.001)),
        intrinsics=meta.get("intrinsics"),
        detector_model=detector_model,
        target_spec=spec,
        mask_backend=mask_backend,
        precomputed_detections=pre_dets,
    )
    if not cands:
        return None, (time.perf_counter() - t0) * 1000.0, 0

    vlm_calls = 0
    # Legacy checks candidates one-by-one in bbox order using old A/B gate without Tier 1 color/spatial ranking
    tier3_filters = [f for f in spec.filters if f.tier >= 1]
    for cand in cands:
        ok_all = True
        if vlm_backend is not None and spec.filters:
            # In legacy mode, evaluate only state/color via VLM pass/fail > 0.14 log-odds
            view = build_tier3_view(rgb, cand, "object_crop")
            for f in spec.filters:
                if f.pos_claim and f.neg_claim:
                    pos_c, neg_c = f.pos_claim, f.neg_claim
                else:
                    pos_c = f"the {spec.base_noun} is {f.name}"
                    neg_c = f"the {spec.base_noun} is not {f.name}"
                p1 = format_counterbalanced_prompt(pos_c, neg_c, "object_crop")
                p2 = format_counterbalanced_prompt(neg_c, pos_c, "object_crop")
                scores = vlm_backend.score_ab_batch([(view, p1), (view, p2)])
                vlm_calls += 2
                la1, lb1 = scores[0]
                la2, lb2 = scores[1]
                lo = 0.5 * ((la1 - lb1) + (lb2 - la2))
                if lo < 0.14:
                    ok_all = False
                    break
        if ok_all:
            return cand.bbox, (time.perf_counter() - t0) * 1000.0, vlm_calls

    return None, (time.perf_counter() - t0) * 1000.0, vlm_calls


def run_offline_evaluation(
    dataset_dir: str,
    detector_model: Any = None,
    vlm_backend: Any = None,
    clip_backend: Any = None,
    mask_backend: str = "hybrid",
    vlm_batch_size: int = 4,
) -> Dict[str, Dict[str, float]]:
    bundles = _load_trial_bundles(dataset_dir)
    if not bundles:
        raise FileNotFoundError(f"No recorded trial bundles found under {dataset_dir}")

    modes = ("legacy", "cascade_disambiguation", "cascade_strict")
    stats: Dict[str, Dict[str, Any]] = {
        m: {"correct": 0, "total": 0, "latencies": [], "vlm_calls": []} for m in modes
    }

    for trial_dir, rgb, depth, meta in bundles:
        spec = TargetSpec.from_dict(meta["target_spec"]) if "target_spec" in meta else parse_query(meta["raw_query"])
        gt = meta.get("gt") or {}
        gt_bbox = gt.get("target_bbox")
        gt_cid = gt.get("target_candidate_id")
        pre_dets = meta.get("raw_detections") if detector_model is None else None

        # Choose VLM backend: real GPU model if passed, else bundle's deterministic mock oracle
        local_vlm = vlm_backend
        if local_vlm is None and meta.get("mock_regions"):
            local_vlm = RegionalMockVLM(meta["mock_regions"])

        # 1. Legacy replay
        pred_box_leg, lat_leg, calls_leg = _evaluate_legacy_single_candidate(
            rgb, depth, meta, spec, detector_model, local_vlm, mask_backend
        )
        ok_leg = _matches_gt(pred_box_leg, None, gt_bbox, gt_cid)
        stats["legacy"]["correct"] += int(ok_leg)
        stats["legacy"]["total"] += 1
        stats["legacy"]["latencies"].append(lat_leg)
        stats["legacy"]["vlm_calls"].append(calls_leg)

        # 2 & 3. Cascade modes
        for mode_name, policy in (("cascade_disambiguation", "disambiguation"), ("cascade_strict", "strict")):
            if local_vlm is not None and hasattr(local_vlm, "call_count"):
                local_vlm.call_count = 0
            t0 = time.perf_counter()
            cands, funnel_init = extract_candidates(
                rgb_bgr=rgb,
                depth_raw=depth,
                depth_scale=float(meta.get("depth_scale", 0.001)),
                intrinsics=meta.get("intrinsics"),
                detector_model=detector_model,
                target_spec=spec,
                mask_backend=mask_backend,
                precomputed_detections=pre_dets,
            )
            sel = filter_candidates(
                candidates=cands,
                target_spec=spec,
                rgb_bgr=rgb,
                vlm_backend=local_vlm,
                clip_backend=clip_backend,
                policy=policy,
                vlm_batch_size=vlm_batch_size,
                n_raw=funnel_init.get("N_raw", len(cands)),
            )
            _win_mask, win_box = build_target_mask(sel.winner, rgb.shape[:2])
            total_ms = (time.perf_counter() - t0) * 1000.0
            t3_calls = 2 * len(sel.tier3_logits)
            win_cid = sel.winner.candidate_id if sel.winner is not None else None
            ok_c = _matches_gt(win_box, win_cid, gt_bbox, gt_cid)

            stats[mode_name]["correct"] += int(ok_c)
            stats[mode_name]["total"] += 1
            stats[mode_name]["latencies"].append(total_ms)
            stats[mode_name]["vlm_calls"].append(t3_calls)

    summary: Dict[str, Dict[str, float]] = {}
    for m in modes:
        lats = sorted(stats[m]["latencies"])
        total = max(1, stats[m]["total"])
        p95_idx = min(len(lats) - 1, int(math.ceil(0.95 * len(lats))) - 1) if lats else 0
        summary[m] = {
            "trials": float(stats[m]["total"]),
            "top1_acc_pct": round(100.0 * stats[m]["correct"] / float(total), 2),
            "mean_ms": round(float(np.mean(lats)) if lats else 0.0, 2),
            "p95_ms": round(float(lats[p95_idx]) if lats else 0.0, 2),
            "avg_tier3_calls": round(float(np.mean(stats[m]["vlm_calls"])) if stats[m]["vlm_calls"] else 0.0, 2),
        }
    return summary


def _matches_gt(
    pred_bbox: Optional[Sequence[int]],
    pred_cid: Optional[int],
    gt_bbox: Optional[Sequence[int]],
    gt_cid: Optional[int],
) -> bool:
    if gt_bbox is None and gt_cid is None:
        return pred_bbox is None
    if pred_bbox is None:
        return False
    if gt_cid is not None and pred_cid is not None and int(pred_cid) == int(gt_cid):
        return True
    if gt_bbox is not None:
        return compute_box_iou(pred_bbox, gt_bbox) >= 0.50
    return False


def print_benchmark_table(summary: Dict[str, Dict[str, float]]) -> None:
    print("\n" + "=" * 78)
    print(" OFFLINE CASCADE EVALUATION BENCHMARK")
    print("=" * 78)
    print(f" {'Mode':<24} | {'Trials':>6} | {'Top-1 Acc':>9} | {'Mean (ms)':>9} | {'P95 (ms)':>8} | {'Avg VLM':>7}")
    print("-" * 78)
    for mode, row in summary.items():
        print(
            f" {mode:<24} | {int(row['trials']):>6} | {row['top1_acc_pct']:>8.1f}% | "
            f"{row['mean_ms']:>9.2f} | {row['p95_ms']:>8.2f} | {row['avg_tier3_calls']:>7.2f}"
        )
    print("=" * 78 + "\n")


def _load_live_models(enable_clip: bool = False):
    from ultralytics import YOLO
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    yolo_path = resolve_repo_model_path("yolov8s-worldv2.pt") or "yolov8s-worldv2.pt"
    detector = YOLO(yolo_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    proc = AutoProcessor.from_pretrained(model_id)
    if hasattr(proc, "tokenizer"):
        proc.tokenizer.padding_side = "left"
    if hasattr(proc, "image_processor"):
        ip = proc.image_processor
        if hasattr(ip, "do_image_splitting"):
            ip.do_image_splitting = False
        if hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
            ip.size["longest_edge"] = 512
        if hasattr(ip, "max_image_size") and isinstance(ip.max_image_size, dict) and "longest_edge" in ip.max_image_size:
            ip.max_image_size["longest_edge"] = 512
    vlm_model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype).to(device)
    vlm_model.eval()
    vlm_backend = SmolVLM2CascadeBackend(vlm_model, proc, torch, device=device, dtype=dtype)
    clip_backend = CLIPTier2Backend(device=device) if enable_clip else None
    return detector, vlm_backend, clip_backend


def main():
    parser = argparse.ArgumentParser(description="Offline Replay & Benchmark Harness for Recall-First Cascade")
    parser.add_argument("--dataset", type=str, required=True, help="Directory containing recorded trial_XXXX bundles")
    parser.add_argument("--live-models", action="store_true", help="Load YOLO-World + SmolVLM2 for live GPU replay")
    parser.add_argument("--enable-tier2", action="store_true", help="Enable CLIP Tier 2 model during live replay")
    parser.add_argument("--mask-backend", choices=["hybrid", "mobilesam"], default="hybrid")
    parser.add_argument("--vlm-batch-size", type=int, default=4)
    args = parser.parse_args()

    detector, vlm_backend, clip_backend = (None, None, None)
    if args.live_models:
        detector, vlm_backend, clip_backend = _load_live_models(enable_clip=args.enable_tier2)

    summary = run_offline_evaluation(
        dataset_dir=args.dataset,
        detector_model=detector,
        vlm_backend=vlm_backend,
        clip_backend=clip_backend,
        mask_backend=args.mask_backend,
        vlm_batch_size=args.vlm_batch_size,
    )
    print_benchmark_table(summary)


if __name__ == "__main__":
    main()
