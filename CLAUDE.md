# Project Architecture & Anti-Overfitting Rules

## 4 Non-Negotiable Architecture Rules
1. **Zero domain nouns in core pipeline code:**
   Files under `scripts/perception_cascade/` and `scripts/eval_cascade.py` MUST NEVER contain hardcoded physical object nouns, test-item parts, or scenario-specific strings (`bottle`, `cap`, `lid`, `label`, `sock`, `mug`, `cup`, `box`, `phone`, `cable`, `wire`, etc.). All target semantics must enter dynamically at runtime via `TargetSpec` from `parse_query()`.
2. **No Stage 4 (no post-grasp verification):**
   Keep pipeline scope strictly bounded to pre-grasp semantic selection (`extract_candidates` -> `filter_candidates` -> `build_target_mask`) handing a single winning binary mask into Stage 1 visual servoing and Stage 1.3 / Stage 2a (Contact-GraspNet / AnyGrasp).
3. **Preserve working baselines:**
   Do NOT alter kinematics (`forward_kinematics`, `solve_ik`), Stage 1.3 deprojection/RANSAC table-plane math, Stage 2a Contact-GraspNet synthesis/5-DoF solver, or Stage 3 arm execution except to accept the single winning binary mask cleanly. Keep `--pipeline legacy` working so `legacy` vs `cascade` can be benchmarked head-to-head on identical recorded frames. Also always preserve Docker X11 MIT-SHM safety (`_ensure_no_mitshm_preload()`, main-thread OpenCV GUI calls, no `Gdk-ERROR` regressions).
4. **Global thresholds only:**
   Never tune a confidence or log-odds threshold to force one specific test object to pass. Use relative ranking (`argmax(debiased_log_odds)`) with global neutral sanity boundaries (`> 0.0` log-odds) and verify changes against the automated static lint + offline regression suite (`tests/test_cascade.py` and `scripts/eval_cascade.py`).
