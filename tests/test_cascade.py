#!/usr/bin/env python3
"""Automated static lint, unit tests, and offline synthetic replay regression for perception_cascade."""

import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from typing import List, Sequence, Tuple
import cv2
import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
_SCRIPTS_DIR = os.path.join(_REPO_ROOT, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import eval_cascade  # noqa: E402
from perception_cascade import (  # noqa: E402
    Candidate,
    TargetSpec,
    TrialRecorder,
    build_target_mask,
    extract_candidates,
    extract_hybrid_mask,
    filter_candidates,
    filter_foreground_depth_mask,
    parse_query,
)
from perception_cascade.candidate_extractor import merge_same_object_fragments  # noqa: E402


_FORBIDDEN_DOMAIN_NOUNS = [
    "bottle", "cap", "lid", "label", "sock", "mug", "cup", "box", "phone", "cable", "wire",
]


class _MockBatchVLM:
    """Deterministic mock Tier 3 scorer verifying micro-batch limits & A/B debiasing."""

    def __init__(self, per_candidate_scores: dict, slot_b_bias: float = 0.0):
        # Maps prompt marker / image luma key -> true symmetric (pos_score - neg_score)
        self.per_candidate_scores = per_candidate_scores
        self.slot_b_bias = float(slot_b_bias)
        self.batch_sizes: List[int] = []
        self.total_prompts: int = 0

    def score_ab_batch(self, items: Sequence[Tuple[np.ndarray, str]]) -> List[Tuple[float, float]]:
        self.batch_sizes.append(len(items))
        self.total_prompts += len(items)
        out: List[Tuple[float, float]] = []
        for view_bgr, prompt_text in items:
            # Recover encoded candidate tag from mean intensity of green/blue test patch
            mean_val = int(round(float(np.mean(view_bgr))))
            # Find nearest integer key in per_candidate_scores
            key = min(self.per_candidate_scores.keys(), key=lambda k: abs(k - mean_val))
            pos_hint, net_delta = self.per_candidate_scores[key]
            a_seg = prompt_text.split("(B)")[0] if "(B)" in prompt_text else prompt_text
            if pos_hint in a_seg:
                # Pass 1: A = pos, B = neg (apply strong synthetic slot-B bias)
                la = 10.0 + 0.5 * net_delta
                lb = 10.0 - 0.5 * net_delta + self.slot_b_bias
            else:
                # Pass 2: A = neg, B = pos
                la = 10.0 - 0.5 * net_delta
                lb = 10.0 + 0.5 * net_delta + self.slot_b_bias
            out.append((la, lb))
        return out


class TestStaticDomainNounLint(unittest.TestCase):
    def test_zero_domain_nouns_in_cascade_modules(self):
        pkg_dir = os.path.join(_SCRIPTS_DIR, "perception_cascade")
        files_to_scan = [
            os.path.join(pkg_dir, fn)
            for fn in os.listdir(pkg_dir)
            if fn.endswith(".py")
        ] + [os.path.join(_SCRIPTS_DIR, "eval_cascade.py")]

        self.assertGreaterEqual(len(files_to_scan), 6)
        pattern = re.compile(r"\b(" + "|".join(_FORBIDDEN_DOMAIN_NOUNS) + r")s?\b", re.IGNORECASE)
        neg_prompt_pat = re.compile(r"ignore any white robotic gripper", re.IGNORECASE)

        violations = []
        for path in files_to_scan:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            for lineno, line in enumerate(content.splitlines(), 1):
                for m in pattern.finditer(line):
                    violations.append(f"{os.path.basename(path)}:{lineno}: forbidden word '{m.group(0)}'")
                if neg_prompt_pat.search(line):
                    violations.append(f"{os.path.basename(path)}:{lineno}: forbidden negative prompt")

        self.assertEqual(violations, [], "Static lint violations:\n" + "\n".join(violations))


class TestParseQuery(unittest.TestCase):
    def test_six_diverse_unseen_queries(self):
        # 1. "deformed water bottle" -> Tier 3 deformed + base_noun "water bottle"
        s1 = parse_query("deformed water bottle")
        self.assertEqual(s1.base_noun, "water bottle")
        self.assertTrue(any(f.tier == 3 and f.name == "deformed" and f.scope == "object_crop" for f in s1.filters))

        # 2. "blue crumpled sock" -> Tier 1 blue + Tier 3 crumpled + base_noun "sock"
        s2 = parse_query("blue crumpled sock")
        self.assertEqual(s2.base_noun, "sock")
        self.assertEqual([(f.tier, f.kind, f.name) for f in s2.filters], [
            (1, "color", "blue"),
            (3, "state", "crumpled"),
        ])

        # 3. "rolled sock" -> Tier 3 rolled + base_noun "sock"
        s3 = parse_query("rolled sock")
        self.assertEqual(s3.base_noun, "sock")
        self.assertEqual(s3.filters[0].tier, 3)
        self.assertEqual(s3.filters[0].name, "rolled")

        # 4. "largest red block" -> Tier 1 size + Tier 1 color + base_noun "block"
        s4 = parse_query("largest red block")
        self.assertEqual(s4.base_noun, "block")
        self.assertTrue(all(f.tier == 1 for f in s4.filters))
        self.assertEqual({f.name for f in s4.filters}, {"largest", "red"})

        # 5. "open cardboard box" -> Tier 2 cardboard + Tier 3 open + base_noun "box"
        s5 = parse_query("open cardboard box")
        self.assertEqual(s5.base_noun, "box")
        self.assertEqual([(f.tier, f.kind, f.name) for f in s5.filters], [
            (2, "material_embedding", "cardboard"),
            (3, "state", "open"),
        ])

        # 6. "leftmost tipped mug" -> Tier 1 spatial leftmost + Tier 3 tipped + base_noun "mug"
        s6 = parse_query("leftmost tipped mug")
        self.assertEqual(s6.base_noun, "mug")
        self.assertEqual([(f.tier, f.kind, f.name) for f in s6.filters], [
            (1, "spatial", "leftmost"),
            (3, "state", "tipped"),
        ])

    def test_scene_context_relation_and_distractors(self):
        s = parse_query("blue unplugged adapter inside tray", distractors=["charger", "hub"])
        self.assertEqual(s.base_noun, "adapter")
        self.assertEqual(s.distractors, ["charger", "hub"])
        t3_scopes = {f.name: f.scope for f in s.filters if f.tier == 3}
        self.assertEqual(t3_scopes.get("unplugged"), "scene_context")
        self.assertEqual(t3_scopes.get("inside tray"), "scene_context")


class TestHybridMaskingAndFragments(unittest.TestCase):
    def test_depth_hybrid_and_grabcut_fallback(self):
        H, W = 240, 320
        rgb = np.full((H, W, 3), 120, dtype=np.uint8)
        rgb[70:150, 100:180] = (200, 50, 20)  # Blue rectangle on gray surface

        # Depth table at 350 mm, elevated object (+14 mm -> 336 mm)
        depth = np.full((H, W), 350, dtype=np.uint16)
        depth[75:145, 105:175] = 336
        mask, src, cov = extract_hybrid_mask(rgb, depth, 0.001, (100, 70, 180, 150), height_thresh_mm=8.0)
        self.assertEqual(src, "depth_hybrid")
        self.assertGreater(cov, 0.50)
        self.assertEqual(int(mask[10, 10]), 0)
        self.assertEqual(int(mask[110, 140]), 255)

        # Sparse/empty stereo depth triggers fallback seamlessly
        sparse_depth = np.zeros((H, W), dtype=np.uint16)
        mask_fb, src_fb, _ = extract_hybrid_mask(rgb, sparse_depth, 0.001, (100, 70, 180, 150))
        self.assertIn(src_fb, ("grabcut", "color_contrast", "bbox"))
        self.assertGreater(int(np.sum(mask_fb > 0)), 100)

    def test_side_by_side_never_merges_and_mask_handoff_isolated(self):
        separated = merge_same_object_fragments([
            (40, 60, 120, 200, 0.9),
            (150, 60, 230, 200, 0.85),
            (35, 58, 235, 204, 0.09),  # Composite multi-object mega-box must be suppressed
        ])
        self.assertEqual(len(separated), 2)

        # Two parallel diagonal instances (overlapping AABB corners) must NEVER merge into one box
        diag_sep = merge_same_object_fragments([
            (107, 156, 360, 320, 0.45),
            (200, 225, 370, 417, 0.14),
            (103, 155, 434, 453, 0.09),
        ])
        self.assertEqual(len(diag_sep), 2)
        diag_two = merge_same_object_fragments([
            (107, 156, 360, 320, 0.45),
            (200, 225, 370, 417, 0.14),
        ])
        self.assertEqual(len(diag_two), 2)

        # Slanted perspective 1/Z plane + interior 0-depth hole must fill cleanly without flat-corner bleed
        H, W = 240, 320
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        inv_plane = 0.0040 - 0.000004 * yy + 0.000001 * xx
        slanted = (1.0 / inv_plane).astype(np.float32)
        rgb_s = np.full((H, W, 3), 120, dtype=np.uint8)
        rgb_s[55:195, 95:165] = (180, 180, 180)
        slanted[55:195, 95:165] -= 28.0
        slanted[100:135, 110:150] = 0.0  # Specular interior dropout enclosed by foreground
        mask_s, src_s, _ = extract_hybrid_mask(rgb_s, slanted.astype(np.uint16), 0.001, (80, 40, 180, 210), height_thresh_mm=8.0)
        self.assertEqual(src_s, "depth_hybrid")
        self.assertEqual(int(mask_s[43, 83]), 0)    # Flat upper-left corner on slanted plane excluded
        self.assertEqual(int(mask_s[118, 130]), 255)  # Interior specular hole solidly filled by outline

        full_mask = np.zeros((240, 320), dtype=np.uint8)
        full_mask[60:200, 150:230] = 255
        win = Candidate(candidate_id=1, bbox=(150, 60, 230, 200), raw_class="item", class_id=0, confidence=0.9, mask=full_mask)
        isolated, box = build_target_mask(win, (240, 320))
        self.assertEqual(box, (150, 60, 230, 200))
        self.assertEqual(int(np.sum(isolated[:, :150] > 0)), 0)
        self.assertGreater(int(np.sum(isolated[60:200, 150:230] > 0)), 5000)

    def test_foreground_depth_mask_strips_far_bleed_and_warns_near_field(self):
        H, W = 120, 160
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[20:100, 40:120] = 255
        depth = np.full((H, W), 520, dtype=np.uint16)  # Background bleed at 520 mm
        depth[30:90, 50:110] = 265                     # True foreground object at 265 mm
        depth[30:36, 50:70] = 78                       # Near-field self-occlusion / outlier at 78 mm
        depth[40:50, 60:70] = 0                        # Specular/invalid depth patch inside object

        cleaned, diag = filter_foreground_depth_mask(mask, depth, depth_scale=0.001)
        self.assertGreater(diag["stripped_bg_px"], 1000)
        self.assertEqual(int(cleaned[22, 42]), 0)      # Far-background bleed stripped
        self.assertEqual(int(cleaned[32, 55]), 0)      # Near-field outlier (< p25 - 110) stripped
        self.assertEqual(int(cleaned[60, 80]), 255)    # Foreground kept
        self.assertEqual(int(cleaned[45, 65]), 255)    # Invalid/specular interior kept
        self.assertFalse(diag["near_field_warn"])

        # Near-field / dropout warning check (p25 < 75 mm)
        near_depth = np.full((H, W), 60, dtype=np.uint16)
        _, near_diag = filter_foreground_depth_mask(mask, near_depth, depth_scale=0.001)
        self.assertTrue(near_diag["near_field_warn"])


class TestCascadeFilterAndMicroBatching(unittest.TestCase):
    def _make_two_sock_scene(self):
        H, W = 240, 320
        rgb = np.full((H, W, 3), 130, dtype=np.uint8)
        rgb[60:160, 40:120] = (20, 20, 210)   # Left: red (mean ~83)
        rgb[60:160, 180:260] = (220, 30, 20)  # Right: blue (mean ~90)
        m0 = np.zeros((H, W), dtype=np.uint8); m0[60:160, 40:120] = 255
        m1 = np.zeros((H, W), dtype=np.uint8); m1[60:160, 180:260] = 255
        c0 = Candidate(0, (40, 60, 120, 160), "sock", 0, 0.85, mask=m0, mask_source="depth_hybrid", pixel_area=8000)
        c1 = Candidate(1, (180, 60, 260, 160), "sock", 0, 0.85, mask=m1, mask_source="depth_hybrid", pixel_area=8000)
        return rgb, [c0, c1]

    def test_disambiguation_early_exit_vs_strict_verification(self):
        rgb, cands = self._make_two_sock_scene()
        spec = parse_query("blue crumpled sock")
        mock_vlm = _MockBatchVLM({95: ("crumpled", +2.2)})

        # Disambiguation: Tier 1 narrows N=2 -> N=1, fires early exit with 0 VLM calls
        sel_fast = filter_candidates(list(cands), spec, rgb, vlm_backend=mock_vlm, policy="disambiguation")
        self.assertEqual(sel_fast.winner.candidate_id, 1)
        self.assertTrue(sel_fast.early_exit)
        self.assertEqual(sel_fast.early_exit_tier, 1)
        self.assertEqual(mock_vlm.total_prompts, 0)
        self.assertEqual(sel_fast.funnel_counts["N_tier1"], 1)

        # Strict: Tier 1 narrows N=2 -> N=1, still runs 1 counterbalanced VLM pair (2 prompts)
        sel_strict = filter_candidates(list(cands), spec, rgb, vlm_backend=mock_vlm, policy="strict")
        self.assertEqual(sel_strict.winner.candidate_id, 1)
        self.assertFalse(sel_strict.early_exit)
        self.assertEqual(mock_vlm.total_prompts, 2)
        self.assertEqual(len(sel_strict.tier3_logits), 1)
        self.assertGreater(sel_strict.tier3_logits[0].debiased_log_odds, 0.0)

    def test_debiased_ranking_under_strong_slot_bias_and_microbatch_cap(self):
        from perception_cascade.cascade_filter import build_tier3_view
        H, W = 240, 500
        rgb = np.full((H, W, 3), 0, dtype=np.uint8)
        cands = []
        vlm_map = {}
        # Build 5 candidates with distinct brightness signatures so mock scores map unambiguously
        intensities = [20, 75, 135, 195, 250]
        net_deltas = [-1.5, -0.4, +2.6, +0.5, -1.0]  # Candidate #2 is true winner (+2.6)
        for i, (val, delta) in enumerate(zip(intensities, net_deltas)):
            x1, x2 = 20 + i * 95, 85 + i * 95
            rgb[50:190, x1:x2] = (val, val, val)
            m = np.zeros((H, W), dtype=np.uint8)
            m[50:190, x1:x2] = 255
            cand = Candidate(i, (x1, 50, x2, 190), "water bottle", 0, 0.70, mask=m, mask_source="depth_hybrid", pixel_area=9100)
            cands.append(cand)
            view_mean = int(round(float(np.mean(build_tier3_view(rgb, cand, "object_crop")))))
            vlm_map[view_mean] = ("deformed", delta)

        spec = parse_query("deformed water bottle")
        # Huge slot-B bias (+4.0 logits): naive Pass 1 alone would be overwhelmed, counterbalancing cancels it
        mock_vlm = _MockBatchVLM(vlm_map, slot_b_bias=4.0)
        sel = filter_candidates(cands, spec, rgb, vlm_backend=mock_vlm, policy="disambiguation", vlm_batch_size=3)

        self.assertIsNotNone(sel.winner)
        self.assertEqual(sel.winner.candidate_id, 2)
        self.assertEqual(len(sel.tier3_logits), 5)  # Logits saved for ALL 5 surviving candidates
        self.assertTrue(all(bs <= 3 for bs in mock_vlm.batch_sizes), f"Exceeded batch limit: {mock_vlm.batch_sizes}")
        self.assertEqual(mock_vlm.batch_sizes, [3, 3, 3, 1])

    def test_disambiguation_no_early_exit_when_unpruned_single_candidate(self):
        H, W = 240, 320
        rgb = np.full((H, W, 3), 120, dtype=np.uint8)
        rgb[50:180, 90:190] = (140, 140, 140)
        m = np.zeros((H, W), dtype=np.uint8)
        m[50:180, 90:190] = 255
        cand = Candidate(0, (90, 50, 190, 180), "water bottle", 0, 0.88, mask=m, mask_source="depth_hybrid", pixel_area=13000)
        spec = parse_query("deformed water bottle")

        # Negative score on the single unpruned candidate must run Tier 3 and reject
        mock_vlm = _MockBatchVLM({140: ("deformed", -1.2)})
        sel = filter_candidates([cand], spec, rgb, vlm_backend=mock_vlm, policy="disambiguation")
        self.assertFalse(sel.early_exit)
        self.assertEqual(mock_vlm.total_prompts, 2)
        self.assertEqual(sel.status, "REJECTED_THRESHOLD")
        self.assertIsNone(sel.winner)

    def test_tier3_min_log_odds_and_tie_ambiguity_rejection(self):
        H, W = 240, 320
        rgb = np.full((H, W, 3), 100, dtype=np.uint8)
        rgb[40:180, 30:120] = (80, 80, 80)
        rgb[40:180, 170:260] = (200, 200, 200)
        m0 = np.zeros((H, W), dtype=np.uint8); m0[40:180, 30:120] = 255
        m1 = np.zeros((H, W), dtype=np.uint8); m1[40:180, 170:260] = 255
        c0 = Candidate(0, (30, 40, 120, 180), "water bottle", 0, 0.85, mask=m0, mask_source="depth_hybrid", pixel_area=12600)
        c1 = Candidate(1, (170, 40, 260, 180), "water bottle", 0, 0.85, mask=m1, mask_source="depth_hybrid", pixel_area=12600)
        spec = parse_query("deformed water bottle")

        # 1) Noise floor: single candidate with log_odds=+0.10 < 0.20 -> REJECTED_THRESHOLD
        sel_low = filter_candidates([c0], spec, rgb, vlm_backend=_MockBatchVLM({80: ("deformed", 0.10)}), policy="disambiguation")
        self.assertIsNone(sel_low.winner)
        self.assertEqual(sel_low.status, "REJECTED_THRESHOLD")

        # 2) Ambiguous tie: +0.35 vs +0.34 (margin 0.01 < 0.15) -> REJECTED_AMBIGUOUS
        sel_tie = filter_candidates(
            [c0, c1], spec, rgb,
            vlm_backend=_MockBatchVLM({80: ("deformed", 0.35), 200: ("deformed", 0.34)}),
            policy="disambiguation",
        )
        self.assertIsNone(sel_tie.winner)
        self.assertEqual(sel_tie.status, "REJECTED_AMBIGUOUS")

        # 3) Clean margin: +0.48 vs +0.03 (margin 0.45 >= 0.15) -> SELECTED #0
        sel_win = filter_candidates(
            [c0, c1], spec, rgb,
            vlm_backend=_MockBatchVLM({80: ("deformed", 0.48), 200: ("deformed", 0.03)}),
            policy="disambiguation",
        )
        self.assertIsNotNone(sel_win.winner)
        self.assertEqual(sel_win.winner.candidate_id, 0)
        self.assertEqual(sel_win.status, "SELECTED")

        # 4) Stricter solo bar: +0.23 fails alone (< 0.28 solo floor) even though it passes with a clean runner-up (>= 0.20)
        sel_solo_weak = filter_candidates(
            [c0], spec, rgb,
            vlm_backend=_MockBatchVLM({80: ("deformed", 0.23)}),
            policy="strict",
        )
        self.assertIsNone(sel_solo_weak.winner)
        self.assertEqual(sel_solo_weak.status, "REJECTED_THRESHOLD")

        sel_pair_ok = filter_candidates(
            [c0, c1], spec, rgb,
            vlm_backend=_MockBatchVLM({80: ("deformed", 0.23), 200: ("deformed", 0.02)}),
            policy="strict",
        )
        self.assertIsNotNone(sel_pair_ok.winner)
        self.assertEqual(sel_pair_ok.winner.candidate_id, 0)

        sel_solo_strong = filter_candidates(
            [c0], spec, rgb,
            vlm_backend=_MockBatchVLM({80: ("deformed", 0.33)}),
            policy="strict",
        )
        self.assertIsNotNone(sel_solo_strong.winner)

    def test_edge_sliver_drop_and_anti_poke_straddle_solver(self):
        import soarm101_pick as sp

        H, W = 480, 848
        rgb = np.full((H, W, 3), 80, dtype=np.uint8)
        depth = np.full((H, W), 340, dtype=np.uint16)
        rgb[140:300, 100:340] = (180, 180, 180)
        depth[145:295, 105:335] = 300
        rgb[400:479, 200:260] = (180, 180, 180)
        depth[405:479, 205:255] = 300

        class _FakeDet:
            def __init__(self, boxes):
                self.boxes = boxes

        class _FakeBox:
            def __init__(self, xyxy, cls_id, conf):
                self.xyxy = [np.array(xyxy, dtype=np.float32)]
                self.cls = [np.array(cls_id)]
                self.conf = [np.array(conf)]

        def _fake_det_fn(*args, **kwargs):
            return [_FakeDet([
                _FakeBox([100, 140, 340, 300], 0, 0.35),  # Full object inside frame -> keep
                _FakeBox([200, 400, 260, 479], 0, 0.10),  # Tiny bottom-border sliver (bh=79, area<4500) -> drop
            ])]

        spec = parse_query("deformed water bottle")
        intr = {"fx": 425.0, "fy": 425.0, "cx": 424.0, "cy": 240.0, "width": W, "height": H}
        cands, _ = extract_candidates(rgb, depth, 0.001, intr, None, spec, detect_fn=_fake_det_fn)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].bbox, (100, 140, 340, 300))

        # Anti-poke solver check: wide flattened base (78mm) vs slim waist (42mm)
        solver = sp.VectorizedSO101GraspSolver()
        eng = sp.PretrainedGraspEngine.__new__(sp.PretrainedGraspEngine)
        eng.num_samples = 100
        eng.cgn_model = None
        eng.trt_session = None
        pts = []
        for s_val in np.linspace(-75.0, 70.0, 35):
            half_w = 39.0 if s_val < -5.0 else 21.0
            for w_val in np.linspace(-half_w, half_w, 12):
                pts.append([281.0 + w_val, 74.0 + s_val, -225.0 + 18.0 * float(np.sqrt(max(0.0, 1.0 - (w_val / (half_w + 2.0))**2)))])
        P_cr = np.array(pts, dtype=np.float64)
        T, sc, wd = eng._vectorized_antipodal_synthesis(P_cr, 100, "water bottle", Z_table=-215.0)
        _, res = solver.solve_pipeline(T, sc, wd, P_cr, -215.0, sp._BASE, "water bottle")
        self.assertGreater(res["valid_candidate_count"], 0)
        self.assertLess(res["valid_candidate_count"], res["total_candidate_count"])
        self.assertLess(res["slice_width_mm"], 55.0)
        self.assertGreaterEqual(res["delta_lat_mm"], 15.0)
        self.assertLessEqual(res["delta_lat_mm"], 24.0)


class TestStandingGeometryPromptIndependence(unittest.TestCase):
    def test_tall_upright_unseen_label_gets_level_waist_grasp(self):
        import soarm101_pick

        z_tbl = -225.0
        zs = np.linspace(-220.0, -50.0, 28)
        th = np.linspace(-np.pi, np.pi, 24)
        zz, tt = np.meshgrid(zs, th)
        P_tall = np.stack([
            270.0 + 31.0 * np.cos(tt).ravel(),
            40.0 + 31.0 * np.sin(tt).ravel(),
            zz.ravel(),
        ], axis=-1)

        for label in ("water bottle", "pink sports drink", "unseen item"):
            geom = soarm101_pick.classify_object_geometry(P_tall, target_label=label, Z_table=z_tbl)
            self.assertTrue(geom["is_standing_cylinder"], f"Failed standing classification for {label!r}")
            self.assertFalse(geom["is_flat_lying"])

        # Candidate mix: steeply plunging grasps (like unguided CGN outputs) vs level waist grasps
        solver = soarm101_pick.VectorizedSO101GraspSolver()
        engine = object.__new__(soarm101_pick.PretrainedGraspEngine)
        engine.num_samples = 40
        T_syn, sc_syn, w_syn = soarm101_pick.PretrainedGraspEngine._vectorized_antipodal_synthesis(
            engine, P_tall, 40, target_label="pink sports drink", Z_table=z_tbl
        )
        # Add competing plunging candidates at -55 deg near bottom
        T_plunge = T_syn[:10].copy()
        q_obj = np.arctan2(40.0, 270.0)
        p_steep = np.radians(-55.0)
        u_rx, u_ry = np.cos(q_obj), np.sin(q_obj)
        u_tx, u_ty = -np.sin(q_obj), np.cos(q_obj)
        z_app = np.array([np.cos(p_steep) * u_rx, np.cos(p_steep) * u_ry, np.sin(p_steep)])
        x_cls = np.array([u_tx, u_ty, 0.0])
        y_thk = np.cross(z_app, x_cls)
        T_plunge[:, :3, 0] = x_cls
        T_plunge[:, :3, 1] = y_thk
        T_plunge[:, :3, 2] = z_app
        T_plunge[:, :3, 3] = [270.0, 40.0, -185.0]
        sc_plunge = np.full(10, 0.99, dtype=np.float64)
        w_plunge = np.full(10, 45.0, dtype=np.float64)

        T_all = np.concatenate([T_plunge, T_syn], axis=0)
        sc_all = np.concatenate([sc_plunge, sc_syn], axis=0)
        w_all = np.concatenate([w_plunge, w_syn], axis=0)

        q_curr = {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -45.0, "elbow_flex.pos": 80.0, "wrist_flex.pos": 30.0, "wrist_roll.pos": 0.0}
        _, res = solver.solve_pipeline(T_all, sc_all, w_all, P_tall, z_tbl, q_curr, target_label="pink sports drink")
        self.assertGreaterEqual(res["pitch_deg"], -15.0)
        self.assertGreaterEqual(res["best_wrist_pose"][2, 3], z_tbl + 45.0)

        # Lying flat/crumpled object with the same unseen label remains flat_lying
        xl, thl = np.meshgrid(np.linspace(210.0, 310.0, 20), np.linspace(0.0, np.pi, 16))
        P_lying = np.stack([
            xl.ravel(),
            20.0 + 25.0 * np.cos(thl).ravel(),
            z_tbl + 25.0 * np.sin(thl).ravel(),
        ], axis=-1)
        geom_lying = soarm101_pick.classify_object_geometry(P_lying, target_label="pink sports drink", Z_table=z_tbl)
        self.assertFalse(geom_lying["is_standing_cylinder"])
        self.assertTrue(geom_lying["is_flat_lying"])


class TestTrialRecorderAndOfflineEval(unittest.TestCase):
    def test_synthetic_end_to_end_record_and_eval_replay(self):
        tmp_dir = tempfile.mkdtemp(prefix="cascade_eval_")
        try:
            recorder = TrialRecorder(base_dir=tmp_dir, enabled=True)
            scenarios = [
                ("blue crumpled sock",     [(40, 50, 130, 170, (25, 25, 210), (-1.5,)), (180, 50, 270, 170, (220, 30, 20), (+2.2,))], 1),
                ("deformed water bottle",  [(40, 50, 130, 170, (70, 70, 70), (-1.8,)),  (180, 50, 270, 170, (210, 210, 210), (+2.4,))], 1),
                ("largest red block",      [(40, 70, 100, 130, (20, 20, 215), (+1.0,)), (160, 30, 290, 200, (20, 20, 220), (+1.0,))], 1),
                ("open cardboard box",     [(40, 50, 130, 170, (80, 110, 150), (-1.6,)), (180, 50, 270, 170, (180, 200, 215), (+2.1,))], 1),
                ("leftmost tipped mug",    [(40, 50, 130, 170, (220, 220, 220), (+2.0,)), (180, 50, 270, 170, (60, 60, 60), (-1.4,))], 0),
                ("unplugged adapter inside tray", [(40, 50, 130, 170, (55, 55, 55), (-1.7,)), (180, 50, 270, 170, (225, 225, 225), (+2.5,))], 1),
            ]

            for query, boxes, gt_idx in scenarios:
                H, W = 240, 320
                rgb = np.full((H, W, 3), 125, dtype=np.uint8)
                depth = np.full((H, W), 360, dtype=np.uint16)
                spec = parse_query(query)
                intr = {"fx": 385.0, "fy": 385.0, "cx": 160.0, "cy": 120.0, "width": W, "height": H}
                raw_dets = []
                mock_regions = []

                state_filters = [f for f in spec.filters if f.tier >= 2 or f.kind == "color"]
                pos_hint = "open" if "open" in query else ("crumpled" if "crumpled" in query else (
                    "deformed" if "deformed" in query else ("tipped" if "tipped" in query else (
                        "unplugged" if "unplugged" in query else "red"
                    ))
                ))

                for bi, (x1, y1, x2, y2, color_bgr, (delta,)) in enumerate(boxes):
                    rgb[y1:y2, x1:x2] = color_bgr
                    depth[y1 + 4:y2 - 4, x1 + 4:x2 - 4] = 344
                    raw_dets.append({"bbox": [x1, y1, x2, y2], "class_id": 0, "confidence": 0.90 - 0.05 * bi})
                    mock_regions.append({
                        "bbox": [x1, y1, x2, y2],
                        "mean_bgr_sig": list(color_bgr),
                        "pos_hint": pos_hint,
                        "pass1": [10.0 + 0.5 * delta, 10.0 - 0.5 * delta + 1.5],
                        "pass2": [10.0 - 0.5 * delta, 10.0 + 0.5 * delta + 1.5],
                    })

                cands, funnel = extract_candidates(rgb, depth, 0.001, intr, None, spec, precomputed_detections=raw_dets)
                sel = filter_candidates(cands, spec, rgb, vlm_backend=eval_cascade.RegionalMockVLM(mock_regions), policy="disambiguation", n_raw=funnel["N_raw"])
                gt_box = list(boxes[gt_idx][:4])
                t_dir = recorder.record_trial(
                    rgb_bgr=rgb,
                    depth_raw=depth,
                    depth_scale=0.001,
                    intrinsics=intr,
                    q_current={"shoulder_pan.pos": -10.0},
                    T_cam_wrist=np.eye(4),
                    target_spec=spec,
                    candidates=cands,
                    selection=sel,
                    gt={"target_bbox": gt_box, "target_candidate_id": gt_idx, "notes": "synthetic"},
                )
                # Store replay inputs inside meta.json for detector-free offline harness test
                meta_path = os.path.join(t_dir, "meta.json")
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta["raw_detections"] = raw_dets
                meta["mock_regions"] = mock_regions
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)

            summary = eval_cascade.run_offline_evaluation(tmp_dir)
            eval_cascade.print_benchmark_table(summary)
            self.assertEqual(summary["cascade_disambiguation"]["trials"], 6.0)
            self.assertEqual(summary["cascade_strict"]["trials"], 6.0)
            self.assertEqual(summary["legacy"]["trials"], 6.0)
            self.assertEqual(summary["cascade_disambiguation"]["top1_acc_pct"], 100.0)
            self.assertEqual(summary["cascade_strict"]["top1_acc_pct"], 100.0)
            self.assertLessEqual(
                summary["cascade_disambiguation"]["avg_tier3_calls"],
                summary["legacy"]["avg_tier3_calls"],
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
