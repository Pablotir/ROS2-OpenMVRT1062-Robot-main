"""Immutable offline-replayable raw trial bundle recorder (`--record-trial`)."""

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence
import cv2
import numpy as np

from .schemas import Candidate, SelectionResult, TargetSpec


class TrialRecorder:
    """Saves immutable per-trial bundles containing raw RGB, depth, calibration, masks, and cascade telemetry."""

    def __init__(self, base_dir: Optional[str] = None, enabled: bool = True):
        self.enabled = enabled
        self.trial_idx = 0
        self.run_id = time.strftime("%Y%m%d_%H%M%S")
        if base_dir is None:
            default_root = "/root/ros2_ws/logs" if os.path.exists("/root/ros2_ws/logs") else os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs"
            )
            base_dir = os.path.join(default_root, "cascade_trials", self.run_id)
        self.out_dir = base_dir
        if self.enabled:
            os.makedirs(self.out_dir, exist_ok=True)
            print(f"📦 [TrialRecorder] Saving immutable replay bundles under: {self.out_dir}")

    def record_trial(
        self,
        rgb_bgr: np.ndarray,
        depth_raw: Optional[np.ndarray],
        depth_scale: float,
        intrinsics: Optional[Dict[str, float]],
        q_current: Optional[Dict[str, float]],
        T_cam_wrist: Optional[np.ndarray],
        target_spec: TargetSpec,
        candidates: Sequence[Candidate],
        selection: SelectionResult,
        pipeline_mode: str = "cascade",
        extract_ms: float = 0.0,
        stage2_outcome: Optional[Dict[str, Any]] = None,
        gt: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None

        self.trial_idx += 1
        trial_name = f"trial_{self.trial_idx:04d}"
        trial_dir = os.path.join(self.out_dir, trial_name)
        cand_dir = os.path.join(trial_dir, "candidates")
        os.makedirs(cand_dir, exist_ok=True)

        cv2.imwrite(os.path.join(trial_dir, "rgb.png"), rgb_bgr)
        if depth_raw is not None:
            np.save(os.path.join(trial_dir, "depth.npy"), depth_raw)

        cand_records: List[Dict[str, Any]] = []
        for c in candidates:
            mask_rel = None
            if c.mask is not None:
                mask_name = f"cand_{c.candidate_id:02d}_mask.png"
                mask_rel = f"candidates/{mask_name}"
                cv2.imwrite(os.path.join(cand_dir, mask_name), c.mask)
            cand_records.append(c.to_metadata_dict(mask_file=mask_rel))

        sel_dict = selection.to_metrics_dict()
        sel_dict["latencies_ms"]["extract_ms"] = round(float(extract_ms), 3)

        meta: Dict[str, Any] = {
            "trial_id": self.trial_idx,
            "trial_name": trial_name,
            "timestamp": time.time(),
            "pipeline_mode": pipeline_mode,
            "raw_query": target_spec.raw_query,
            "depth_scale": float(depth_scale),
            "intrinsics": dict(intrinsics) if intrinsics is not None else None,
            "q_current": dict(q_current) if q_current is not None else None,
            "T_cam_wrist": np.asarray(T_cam_wrist, dtype=float).tolist() if T_cam_wrist is not None else None,
            "target_spec": target_spec.to_dict(),
            "candidates": cand_records,
            "selection": sel_dict,
            "stage2_outcome": stage2_outcome,
            "gt": gt if gt is not None else {"target_bbox": None, "target_candidate_id": None, "notes": ""},
        }

        meta_path = os.path.join(trial_dir, "meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

        print(f"   💾 [TrialRecorder] Saved replay bundle -> {trial_dir}")
        return trial_dir
