#!/usr/bin/env python3
"""
soarm101_pick.py — Unified SO-ARM101 Automatic Pick-and-Place Pipeline (Option 4 + 3-Stage AnyGrasp)
=====================================================================================================
Single-file combination of:
  - Option 4 automatic pick-and-place logic (from arm_picker.py)
  - 3-Stage Zero-Shot 6-DoF Grasp Synthesis & 5-DoF Kinematic Projection (from soarm101_anygrasp_pipeline.py)

On startup, automatically initializes hardware/GPU models and prompts for the target object to grab
(or accepts --target "<phrase>"). Includes a Stage 0 verification hook ready for SmolVLM2-500M
integration in the next step.
"""

import os
import sys
import time
import math
import json
import glob
import shutil
import signal
import atexit
import logging
import argparse
import threading
import contextlib
import subprocess
import gc
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any

_SELF_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SELF_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SELF_SCRIPTS_DIR)

try:
    from perception_cascade import (
        Candidate,
        TargetSpec,
        TrialRecorder,
        build_target_mask,
        extract_candidates,
        extract_hybrid_mask,
        filter_candidates,
        filter_foreground_depth_mask,
        parse_query,
        resolve_repo_model_path,
    )
    from perception_cascade.backends import CLIPTier2Backend, SmolVLM2CascadeBackend
    _CASCADE_AVAILABLE = True
except Exception as _cascade_imp_err:
    _CASCADE_AVAILABLE = False
    _CASCADE_IMPORT_ERROR = str(_cascade_imp_err)

# ── Disable X11 MIT-SHM inside Docker BEFORE any GUI/CUDA library loads ──────
# GTK3 (used by OpenCV cv2.imshow) ignores env vars and calls XShmAttach across
# Docker's IPC boundary, causing fatal Gdk-ERROR BadAccess/BadValue crashes.
# Returning 0 from XShmQueryExtension forces GTK3 onto standard XPutImage.
def _ensure_no_mitshm_preload():
    if not os.path.exists("/.dockerenv"):
        return
    if not sys.argv or not os.path.isfile(sys.argv[0]):
        return
    so_path = "/tmp/no_mitshm.so"
    if so_path in os.environ.get("LD_PRELOAD", ""):
        return
    gcc = shutil.which("gcc")
    if not gcc:
        return
    if not os.path.exists(so_path):
        c_src = (
            "int XShmQueryExtension(void *d) { return 0; }\n"
            "int XShmQueryVersion(void *d, int *a, int *b, int *c) { return 0; }\n"
        )
        try:
            c_path = "/tmp/no_mitshm.c"
            with open(c_path, "w") as f:
                f.write(c_src)
            subprocess.run([gcc, "-shared", "-fPIC", "-O2", c_path, "-o", so_path], check=True)
        except Exception:
            return
    if os.path.exists(so_path):
        prev = os.environ.get("LD_PRELOAD", "").strip()
        os.environ["LD_PRELOAD"] = f"{so_path}:{prev}" if prev else so_path
        os.execv(sys.executable, [sys.executable] + sys.argv)


_ensure_no_mitshm_preload()

# ── JetPack / aarch64 CUDA Runtime & Memory Safety ───────────────────────────
# Prevent PyTorch/OpenMP glibc heap corruption on Jetson Orin (aarch64)
os.environ["MALLOC_TRIM_THRESHOLD_"] = "0"
os.environ["MALLOC_MMAP_THRESHOLD_"] = "131072"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Persist HuggingFace (SmolVLM2) and Ultralytics settings inside bind-mounted repo `models/`
# so weights survive `docker compose down` / container rebuilds without re-downloading.
def _configure_persistent_caches() -> None:
    for cand_models in ("/root/ros2_ws/models", os.path.join(os.path.dirname(_SELF_SCRIPTS_DIR), "models")):
        if os.path.isdir(cand_models) and os.access(cand_models, os.W_OK):
            hf_dir = os.path.join(cand_models, "hf_cache")
            yolo_cfg_dir = os.path.join(cand_models, ".ultralytics")
            try:
                os.makedirs(hf_dir, exist_ok=True)
                os.makedirs(yolo_cfg_dir, exist_ok=True)
                legacy_model = "/root/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
                host_model = os.path.join(hf_dir, "hub", "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct")
                if os.path.isdir(legacy_model) and not os.path.isdir(host_model):
                    break  # Use existing container cache this run unless already migrated to host models/
                os.environ["HF_HOME"] = hf_dir
                os.environ.setdefault("YOLO_CONFIG_DIR", yolo_cfg_dir)
            except Exception:
                pass
            break


_configure_persistent_caches()
if os.path.exists("/.dockerenv") and os.path.isdir("/root/.cache"):
    os.environ["HF_HOME"] = "/root/.cache/huggingface"
    os.environ.pop("TRANSFORMERS_CACHE", None)

try:
    import ctypes
    _libc = ctypes.CDLL("libc.so.6")
    _libc.mallopt(-1, -1)      # M_TRIM_THRESHOLD
    _libc.mallopt(-3, 131072)  # M_MMAP_THRESHOLD
    _libc.mallopt(-8, 2)       # M_ARENA_MAX
except Exception:
    pass

# On NVIDIA Jetson, torch MUST be imported before cv2 to initialize CUDA/OpenMP cleanly.
try:
    import torch
    if torch.cuda.is_available():
        torch.cuda.init()
except ImportError:
    torch = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# Prevent PyTorch/Ultralytics Conv+BN fusion glibc heap corruption on Jetson
try:
    import ultralytics.nn.autobackend as _ab
    _orig_ab_init = _ab.AutoBackend.__init__

    def _safe_ab_init(self, *args, **kwargs):
        kwargs["fuse"] = False
        return _orig_ab_init(self, *args, **kwargs)

    _ab.AutoBackend.__init__ = _safe_ab_init
except Exception:
    pass

if torch is not None:
    try:
        import torch.nn.utils.fusion as _fusion
        _fusion.fuse_conv_bn_weights = (
            lambda conv_w, bn_w, bn_b=None, bn_rm=None, bn_rv=None, eps=1e-5: (conv_w, bn_b)
        )
    except Exception:
        pass

try:
    import ultralytics.utils.torch_utils as _utu
    _utu.fuse_conv_and_bn = lambda c, b: c
except Exception:
    pass

try:
    import ultralytics.nn.tasks as _tasks
    for _cls_name in ("BaseModel", "DetectionModel", "WorldModel"):
        if hasattr(_tasks, _cls_name):
            _cls = getattr(_tasks, _cls_name)
            _cls.is_fused = lambda self: True
            _cls.fuse = lambda self, *args, **kwargs: self
except Exception:
    pass

# ── Native Jetson Monitor Display Setup ───────────────────────────────────────
# Disable MIT-SHM shared memory X extension BEFORE importing cv2 — prevents Docker GDK BadAccess/BadValue crashes
os.environ.setdefault("QT_X11_NO_MITSHM", "1")
os.environ.setdefault("_X11_NO_MITSHM", "1")
os.environ.setdefault("GDK_SYNCHRONIZE", "1")
os.environ.setdefault("OPENCV_UI_USE_MSMF", "0")
os.environ.setdefault("NO_AT_BRIDGE", "1")

import cv2
import yaml
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

try:
    from lerobot.robots.so101_follower.so101_follower import SO101Follower as SOFollower
    from lerobot.robots.so101_follower.config_so101_follower import SO101FollowerConfig as SOFollowerRobotConfig
except (ImportError, ModuleNotFoundError):
    try:
        from lerobot.robots.so_follower.so_follower import SOFollower
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    except (ImportError, ModuleNotFoundError):
        try:
            from lerobot.common.robot_devices.robots.feetech import SO100Follower as SOFollower
            from lerobot.common.robot_devices.robots.configs import SO100FollowerConfig as SOFollowerRobotConfig
        except (ImportError, ModuleNotFoundError):
            SOFollower = None
            SOFollowerRobotConfig = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SOARM101Pick")


HEADLESS = False
_windows_created = set()
_last_show_t = 0.0


def _setup_native_display() -> bool:
    """Authorize X11 and open native CV display window on Jetson monitor if available."""
    global HEADLESS
    cur_auth = os.environ.get("XAUTHORITY", "")
    if not cur_auth or not os.path.exists(cur_auth):
        candidates = [
            "/home/pablo/.Xauthority",
            "/home/jetson/.Xauthority",
            "/root/.Xauthority",
            "/run/user/1000/gdm/Xauthority",
            "/run/user/1000/Xauthority",
        ]
        candidates.extend(glob.glob("/home/*/.Xauthority"))
        for p in candidates:
            if os.path.exists(p) and os.path.getsize(p) > 0:
                os.environ["XAUTHORITY"] = p
                break

    display_candidates = []
    if os.environ.get("DISPLAY"):
        display_candidates.append(os.environ["DISPLAY"])
    display_candidates.extend([":0", ":1", ":0.0", ":1.0"])

    seen = set()
    unique_displays = [d for d in display_candidates if not (d in seen or seen.add(d))]

    for disp in unique_displays:
        os.environ["DISPLAY"] = disp
        try:
            subprocess.run(["xhost", "+local:root"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.5)
        except Exception:
            try:
                subprocess.run(["xhost", "+"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.5)
            except Exception:
                pass

        try:
            test_win = "__display_probe__"
            cv2.namedWindow(test_win, cv2.WINDOW_AUTOSIZE)
            cv2.imshow(test_win, np.zeros((10, 10, 3), dtype=np.uint8))
            cv2.waitKey(1)
            cv2.destroyWindow(test_win)
            cv2.waitKey(1)
            HEADLESS = False
            print(f"🖥️  Jetson screen connected! Native live popup window enabled on DISPLAY={disp}.")
            return True
        except Exception:
            continue

    HEADLESS = True
    print("\n" + "═" * 65)
    print(" ⚠️  COULD NOT OPEN NATIVE WINDOW ON THE JETSON SCREEN.")
    print(" 👉 Running in headless mode. To enable GUI on Jetson desktop:")
    print("        xhost +")
    print("═" * 65 + "\n")
    return False


def _init_display_mode() -> None:
    _setup_native_display()


def _show_frame(name: str, img: np.ndarray) -> None:
    global HEADLESS
    if HEADLESS or img is None or img.size == 0:
        return
    try:
        if name not in _windows_created:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            h, w = img.shape[:2]
            cv2.resizeWindow(name, min(w, 1280), min(h, 720))
            _windows_created.add(name)
        cv2.imshow(name, np.ascontiguousarray(img, dtype=np.uint8))
        cv2.waitKey(1)
    except Exception as e:
        print(f"⚠️  Window display error: {e}")
        HEADLESS = True


def _destroy_windows() -> None:
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except Exception:
        pass


def _make_vis(img: np.ndarray, depth_map=None) -> np.ndarray:
    if depth_map is not None and isinstance(depth_map, np.ndarray) and depth_map.ndim == 3:
        if depth_map.shape[:2] == img.shape[:2]:
            return np.hstack((img, depth_map))
    return img


# ═══════════════════════════════════════════════════════════════════════════════
# Hardware, Detection, & Kinematic Constants (SO-ARM101 + RealSense D405)
# ═══════════════════════════════════════════════════════════════════════════════
PORT   = "/dev/arm_controller"
ARM_ID = "jetson_arm"

TARGET_DESC        = "bottle"
YOLO_CLASS_ID      = 39
TARGET_CLASS_IDS   = [39]
YOLO_CONF          = 0.15
USE_TIER2_ANYGRASP = True

# Link geometry (mm)
IK_L1 = 115.0                  # Shoulder pivot -> Elbow pivot
IK_L2 = 137.5                  # Elbow pivot -> Wrist flex pivot
IK_L3 = 153.0                  # Wrist flex pivot -> Gripper fingertips
IK_SHOULDER_HEIGHT_MM = 135.0  # Shoulder pivot height above table base

# Joint limits & calibration offsets (deg)
PAN_ZERO_OFFSET_DEG       = -4.6
PAN_MIN_DEG               = -113.8
PAN_MAX_DEG               =  113.8
LIFT_MIN_DEG              = -110.0
LIFT_MAX_DEG              =  150.0   # Used by VectorizedSO101GraspSolver
ELBOW_MIN_DEG             = -120.0
ELBOW_MAX_DEG             =  90.0
WRIST_FLEX_MIN_DEG        = -135.0
WRIST_FLEX_MAX_DEG        =  135.0
WRIST_ROLL_MIN_DEG        = -150.0
WRIST_ROLL_MAX_DEG        =  150.0
HARDWARE_NEUTRAL_ROLL_DEG =  29.27
ENABLE_AZIMUTH_ALIGN_OVERRIDE = False

# Empirical R3 Workspace Bounds (mm, arm base frame)
WS_X_MIN_MM      = -140.0
WS_X_MAX_MM      =  400.0
WS_Y_MAX_MM      =  280.0
WS_Y_MIN_MM      = -280.0
WS_Z_MIN_MM      = -280.0
WS_Z_MAX_MM      =  300.0
WS_RHO_MAX_MM    =  400.0
TABLE_FLOOR_Z_MM = -200.0

# RealSense D405 range & offsets
D405_MIN_RANGE_M  = 0.07
D405_MAX_RANGE_M  = 0.50
D405_MIN_RANGE_MM = 70.0
D405_MAX_RANGE_MM = 500.0
MAX_GRAB_DEPTH_MM = 400.0

# Grasp & Gripper Geometry
GRASP_PENETRATION_MM            = 20.0
GRASP_FLAT_RADIAL_OFFSET_MM     = -30.0
PREFERRED_GRAB_PITCH_DEG        = 0.0
GRAB_LATERAL_OFFSET_STANDING_MM = 35.0
GRAB_LATERAL_OFFSET_FLAT_MM     = 50.0

GRIPPER_CLOSED_POS_DEG      = 4.14
GRIPPER_OPEN_POS_DEG        = 91.58
GRIPPER_NOMINAL_WIDTH_MM    = 40.0
GRIPPER_CLEARANCE_MARGIN_MM = 6.0
RADIAL_PULLBACK_MM          = -15.0
TABLETOP_CLEARANCE_GUARD_MM = 8.0
Z_TABLE_ELEVATION_MM        = -150.0
Z_FLOOR_LIMIT               = -250.0

GRIPPER_MAX_STROKE_MM     = 84.0
GRIPPER_SAFE_CLEARANCE_MM = 65.0
GRIPPER_OPTIMAL_MIN_MM    = 12.0

# Searching & Visual Servoing Alignment
SWEEP_ON_SEARCH     = False
SEARCH_SWEEP_RANGE  = 80.0
SEARCH_SWEEP_SPEED  = 0.5
ALIGN_MAX_FRAMES    = 150
ALIGN_THRESHOLD     = 30
ALIGN_CENTRED_NEED  = 4
ALIGN_LOST_GRACE    = 8
ALIGN_PAN_OFFSET    = 0
ALIGN_PAN_K         = 0.08
ALIGN_WRIST_K       = 0.10
ALIGN_LIFT_K        = 0.04
ALIGN_MAX_PAN_DEG   = 5.0
ALIGN_MAX_WRIST_DEG = 5.0
ALIGN_MAX_LIFT_DEG  = 2.5

# Reference Postures (calibrated to jetson_arm.json)
_BASE = {
    "shoulder_pan.pos":   -11.60,
    "shoulder_lift.pos": -104.92,
    "elbow_flex.pos":      96.09,
    "wrist_flex.pos":      32.53,
    "wrist_roll.pos":      29.27,
    "gripper.pos":         91.58,
}
_STOW_BASE = {
    "shoulder_pan.pos":   -11.60,
    "shoulder_lift.pos": -100.00,
    "elbow_flex.pos":      96.09,
    "wrist_flex.pos":      76.84,
    "wrist_roll.pos":      29.27,
    "gripper.pos":         91.58,
}

T_CAM_WRIST: Optional[np.ndarray] = None


def angle_for_width(width_mm: float) -> float:
    return float(np.clip(width_mm * 1.2, 30.0, 95.0))


def workspace_in_bounds(x_mm: float, y_mm: float, z_mm: float) -> bool:
    rho = math.sqrt(x_mm**2 + y_mm**2)
    if x_mm < WS_X_MIN_MM or x_mm > WS_X_MAX_MM:
        return False
    if y_mm < WS_Y_MIN_MM or y_mm > WS_Y_MAX_MM:
        return False
    if z_mm < WS_Z_MIN_MM or z_mm > WS_Z_MAX_MM:
        return False
    if rho > WS_RHO_MAX_MM:
        return False
    return True


def load_hand_eye_calibration(calib_path: Optional[str] = None, strict: bool = False) -> np.ndarray:
    """Load 4x4 T_cam_wrist from hand_eye_calibration.yaml."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        calib_path,
        "/root/ros2_ws/scripts/hand_eye_calibration.yaml",
        "/root/ros2_ws/calibration/hand_eye_calibration.yaml",
        os.path.join(script_dir, "hand_eye_calibration.yaml"),
        os.path.join(script_dir, "..", "calibration", "hand_eye_calibration.yaml"),
        os.path.join(script_dir, "calibration", "hand_eye_calibration.yaml"),
        "calibration/hand_eye_calibration.yaml",
        "hand_eye_calibration.yaml",
    ]
    for p in candidates:
        if p and os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    calib = yaml.safe_load(f)
                R = np.array(calib["rotation_matrix"], dtype=np.float64)
                t = np.array(calib["translation_mm"], dtype=np.float64).flatten()
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = t
                logger.info(f"Loaded calibrated T_cam_wrist from {p}: Translation={t}")
                return T
            except Exception as e:
                logger.warning(f"Error parsing {p}: {e}")

    if strict:
        raise RuntimeError(
            "CRITICAL ERROR: hand_eye_calibration.yaml not found! "
            "Ensure hand_eye_calibration.yaml exists in scripts/ or calibration/."
        )

    logger.warning("hand_eye_calibration.yaml not found! Using calibrated baseline matrix.")
    return np.array([
        [0.039968, -0.513600,  0.857099, 102.84],
        [-0.480634, -0.761910, -0.434147,  75.73],
        [0.876010, -0.394599, -0.277306,  27.92],
        [0.0,       0.0,       0.0,        1.0]
    ], dtype=np.float64)


def _load_reference_poses() -> Optional[str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    search_paths = [
        "/root/ros2_ws/scripts/arm_reference_poses.yaml",
        "/root/ros2_ws/calibration/arm_reference_poses.yaml",
        os.path.join(script_dir, "../calibration/arm_reference_poses.yaml"),
        os.path.join(script_dir, "calibration/arm_reference_poses.yaml"),
        os.path.join(script_dir, "arm_reference_poses.yaml"),
        "arm_reference_poses.yaml",
    ]
    for p in search_paths:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    data = yaml.safe_load(f)
                if not data:
                    continue
                scan = data.get("scan_base", {}).get("joints")
                stow = data.get("stow_base", {}).get("joints")
                if scan:
                    for k, v in scan.items():
                        _BASE[k] = round(float(v), 2)
                    print(f"Loaded scan_base posture from: {p}")
                if stow:
                    for k, v in stow.items():
                        _STOW_BASE[k] = round(float(v), 2)
                    print(f"Loaded stow_base posture from: {p}")
                return p
            except Exception as e:
                print(f"[!] Failed reading {p}: {e}")
    return None


_load_reference_poses()


# ═══════════════════════════════════════════════════════════════════════════════
# RealSense D405 Camera Stream
# ═══════════════════════════════════════════════════════════════════════════════
class RealSenseStream:
    """Background thread pulling aligned RGB + Depth frames from Intel RealSense D405."""

    def __init__(self, width=848, height=480, fps=0):
        if rs is None:
            raise RuntimeError("pyrealsense2 is not installed.")
        self._pipeline = rs.pipeline()
        self._profile = None
        self._bgr_convert = False

        target_fps_list = [30, 15] if (not fps or fps <= 0) else [fps, 30, 15]
        target_fps_list = list(dict.fromkeys(target_fps_list))

        candidates = []
        for f in target_fps_list:
            candidates.append((width, height, rs.format.yuyv, f, f"YUYV {width}x{height} {f}fps"))
            candidates.append((640, 480, rs.format.yuyv, f, f"YUYV 640x480 {f}fps"))

        for (w, h, fmt, f, label) in candidates:
            try:
                cfg = rs.config()
                cfg.enable_stream(rs.stream.color, w, h, fmt, f)
                cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, f)
                self._profile = self._pipeline.start(cfg)
                self._bgr_convert = (fmt == rs.format.rgb8 or fmt == rs.format.yuyv)
                print(f"📷 RealSense D405 started: {label} (bgr_convert={self._bgr_convert})")
                width, height = w, h
                break
            except Exception:
                if self._profile:
                    self._pipeline.stop()
                self._pipeline = rs.pipeline()

        if self._profile is None:
            try:
                print("   🔄 Trying pipeline auto-detect...")
                self._profile = self._pipeline.start()
                self._bgr_convert = True
                print("📷 RealSense D405 started: auto-detect")
            except Exception as e:
                raise RuntimeError(f"❌ Could not open RealSense in any format: {e}")

        color_stream = self._profile.get_stream(rs.stream.color)
        self._color_format = color_stream.format()
        try:
            self._actual_fps = color_stream.fps()
            print(f"   🔍 Actual hardware stream: {self._color_format} @ {self._actual_fps} FPS")
        except Exception:
            print(f"   🔍 Actual color format: {self._color_format}")

        self._colorizer = None
        device = self._profile.get_device()
        depth_sensor = device.first_depth_sensor()
        self._depth_scale = depth_sensor.get_depth_scale()
        # Ensure indoor auto-exposure is enabled on D405 color/RGB sensor (avoids dim frames)
        try:
            for sensor in device.query_sensors():
                if sensor.supports(rs.option.enable_auto_exposure):
                    sensor.set_option(rs.option.enable_auto_exposure, 1.0)
        except Exception:
            pass

        self._lock = threading.Lock()
        self._color = np.zeros((height, width, 3), dtype=np.uint8)
        self._depth_img = None
        self._depth_frame_raw = None
        self._intrinsics = None
        self._frame_count = 0
        self._new_frame_event = threading.Event()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=250)
                if not self._running:
                    break
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    time.sleep(0.1)
                    continue
                color = np.asanyarray(color_frame.get_data())
                fmt = self._color_format
                if fmt == rs.format.bgr8:
                    pass
                elif fmt == rs.format.rgb8:
                    color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
                elif fmt == rs.format.rgba8:
                    color = cv2.cvtColor(color, cv2.COLOR_RGBA2BGR)
                elif fmt == rs.format.bgra8:
                    color = cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
                elif fmt == rs.format.yuyv:
                    raw = np.asanyarray(color_frame.get_data()).view(np.uint8)
                    color = raw.reshape(color_frame.height, color_frame.width, 2)
                    color = cv2.cvtColor(color, cv2.COLOR_YUV2BGR_YUYV)
                elif fmt == rs.format.uyvy:
                    if color.ndim == 2 and color.shape[1] != color_frame.width:
                        color = color.reshape(color_frame.height, color_frame.width, 2)
                    color = cv2.cvtColor(color, cv2.COLOR_YUV2BGR_UYVY)
                elif fmt == rs.format.z16:
                    color = cv2.cvtColor((color >> 8).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                else:
                    if color.ndim == 2:
                        color = cv2.cvtColor(color.astype(np.uint8), cv2.COLOR_GRAY2BGR)
                    elif color.shape[2] == 4:
                        color = cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
                    elif color.shape[2] == 3 and self._bgr_convert:
                        color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)

                color = np.ascontiguousarray(color, dtype=np.uint8)
                depth_img = np.asanyarray(depth_frame.get_data()).copy()

                with self._lock:
                    self._color = color
                    self._depth_img = depth_img
                    self._depth_frame_raw = depth_frame
                    self._intrinsics = color_frame.profile.as_video_stream_profile().intrinsics
                    self._frame_count += 1
                self._new_frame_event.set()
            except Exception as e:
                if not self._running:
                    break
                print(f"⚠️  RealSense frame error: {e}")
                time.sleep(0.05)

    def read(self, wait_new=False, timeout=0.05):
        if wait_new:
            self._new_frame_event.wait(timeout=timeout)
            self._new_frame_event.clear()
        with self._lock:
            if self._depth_img is None:
                return self._color.copy(), False, None
            return self._color.copy(), True, None

    def get_raw_depth(self):
        with self._lock:
            if self._depth_img is None:
                return None, 0.001
            return self._depth_img.copy(), float(self._depth_scale)

    def get_xyz(self, px: int, py: int, search_w=40, search_h=40):
        with self._lock:
            depth_img = self._depth_img
            intr = self._intrinsics
            scale = self._depth_scale
        if depth_img is None or intr is None:
            return None

        x1 = max(0, px - search_w // 2)
        x2 = min(intr.width, px + search_w // 2 + 1)
        y1 = max(0, py - search_h // 2)
        y2 = min(intr.height, py + search_h // 2 + 1)

        patch = depth_img[y1:y2, x1:x2]
        if patch.size == 0:
            return None

        distances = patch.astype(float) * scale
        valid = distances[(distances > 0.001) & (distances < 2.0)]
        if valid.size == 0:
            return None

        d_min = float(np.percentile(valid, 5))
        fg = valid[(valid >= d_min) & (valid <= d_min + 0.025)]
        z_m = float(np.median(fg)) if fg.size >= 3 else float(np.median(valid))
        point = rs.rs2_deproject_pixel_to_point(intr, [float(px), float(py)], z_m)
        return point[0] * 1000.0, point[1] * 1000.0, point[2] * 1000.0

    def get_xyz_from_mask(self, mask: np.ndarray, target_px: Optional[Tuple[int, int]] = None) -> Optional[Tuple[float, float, float]]:
        with self._lock:
            depth_img = self._depth_img
            intr = self._intrinsics
            scale = self._depth_scale
        if depth_img is None or intr is None:
            return None

        if target_px is not None:
            cx_px, cy_px = int(target_px[0]), int(target_px[1])
        else:
            M = cv2.moments(mask)
            if M["m00"] < 1:
                return None
            cx_px = int(M["m10"] / M["m00"])
            cy_px = int(M["m01"] / M["m00"])

        h, w = depth_img.shape[:2]
        mh, mw = mask.shape[:2]
        mask_rs = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) if (mh, mw) != (h, w) else mask

        if target_px is not None:
            rw = 20
            y1_p, y2_p = max(0, cy_px - rw), min(h, cy_px + rw + 1)
            x1_p, x2_p = max(0, cx_px - rw), min(w, cx_px + rw + 1)
            raw_depths = depth_img[y1_p:y2_p, x1_p:x2_p][mask_rs[y1_p:y2_p, x1_p:x2_p] == 255].astype(float) * scale
            valid = raw_depths[(raw_depths > 0.001) & (raw_depths < 2.0)]
            if valid.size < 5:
                raw_depths = depth_img[mask_rs == 255].astype(float) * scale
                valid = raw_depths[(raw_depths > 0.001) & (raw_depths < 2.0)]
        else:
            raw_depths = depth_img[mask_rs == 255].astype(float) * scale
            valid = raw_depths[(raw_depths > 0.001) & (raw_depths < 2.0)]

        if valid.size == 0:
            return None

        z_m = float(np.median(valid))
        point = rs.rs2_deproject_pixel_to_point(intr, [float(cx_px), float(cy_px)], z_m)
        return float(point[0] * 1000.0), float(point[1] * 1000.0), float(z_m * 1000.0)

    def stop(self):
        if not self._running:
            return
        self._running = False
        try:
            if hasattr(self, "_thread") and self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=1.5)
        except Exception:
            pass
        try:
            if self._pipeline is not None and hasattr(self, "_thread") and (not self._thread.is_alive()):
                self._pipeline.stop()
                self._pipeline = None
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
# Robot Bus & Smooth Motion Helpers
# ═══════════════════════════════════════════════════════════════════════════════
_HW_ERR_BITS = {
    0x01: "Input Voltage Error",
    0x02: "Motor Overheat",
    0x04: "Overload Error",
    0x08: "ElectricalShock Error",
    0x10: "Overheated Error",
    0x20: "Instruction Error",
}
_MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
_ERR_REG_CANDIDATES = ["Hardware_Error_Status", "hardware_error_status", "Hw_Error_Status", "HW_Error_Status"]
_LOAD_REG_CANDIDATES = ["Present_Load", "present_load", "Load"]
_LOAD_STALL_THRESHOLD = 800


def get_pos(robot) -> dict:
    obs = robot.get_observation()
    joints = {"shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
              "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"}
    return {k: v for k, v in obs.items() if k in joints}


def check_servo_health(robot) -> bool:
    print("🩺 Checking servo health...")
    err_reg = None
    for candidate in _ERR_REG_CANDIDATES:
        try:
            robot.bus.read(candidate, _MOTOR_NAMES[0])
            err_reg = candidate
            break
        except Exception:
            continue

    if err_reg is not None:
        all_ok = True
        for name in _MOTOR_NAMES:
            try:
                val = int(robot.bus.read(err_reg, name))
                if val != 0:
                    flags = [desc for bit, desc in _HW_ERR_BITS.items() if val & bit]
                    print(f"   ❌  {name}: error=0x{val:02X} ({', '.join(flags)})")
                    all_ok = False
                else:
                    print(f"   ✅  {name}: OK")
            except Exception as e:
                print(f"   ⚠️  {name}: read failed ({e})")
        if not all_ok:
            print("\n   ⛔  Power-cycle the arm before moving.\n")
        else:
            print("   ✅ All servos healthy — safe to move.\n")
        return all_ok

    load_reg = None
    for candidate in _LOAD_REG_CANDIDATES:
        try:
            robot.bus.read(candidate, _MOTOR_NAMES[0])
            load_reg = candidate
            break
        except Exception:
            continue

    if load_reg is not None:
        all_ok = True
        for name in _MOTOR_NAMES:
            try:
                raw_val = abs(int(robot.bus.read(load_reg, name)))
                load_mag = raw_val & 0x03FF
                if load_mag > _LOAD_STALL_THRESHOLD:
                    print(f"   ❌  {name}: high load ({load_mag}/1023)")
                    all_ok = False
                else:
                    print(f"   ✅  {name}: load={load_mag}/1023")
            except Exception as e:
                print(f"   ⚠️  {name}: load read failed ({e})")
        return all_ok

    print("   ⚠️  Health check unavailable — proceeding carefully.\n")
    return True


def smooth_move(robot, target: dict, step_size=1.5, step_delay=0.02, hold_joints=None):
    if hold_joints is None:
        hold_joints = []
    cur = get_pos(robot)
    for j in hold_joints:
        if j in target:
            cur[j] = target[j]
    max_delta = max(abs(target[j] - cur.get(j, 0.0)) for j in target)
    if max_delta < 0.5:
        return
    n = max(1, int(max_delta / step_size))
    for s in range(1, n + 1):
        t = s / n
        t_eased = 0.5 * (1.0 - math.cos(math.pi * t))
        interp = {j: cur.get(j, 0.0) + t_eased * (target[j] - cur.get(j, 0.0)) for j in target}
        robot.send_action(interp)
        time.sleep(step_delay)


def cartesian_approach(robot, target: dict, step_size=1.0, step_delay=0.025):
    cur = get_pos(robot)
    max_delta = max(abs(target[j] - cur.get(j, 0.0)) for j in target)
    if max_delta < 0.5:
        return

    # Step 1: Rotate pan (left/right swing) and wrist_roll (wrist twist) FIRST while lifted high,
    # so the arm lines up above the target before descending and does not sweep sideways into it.
    if cur.get("shoulder_lift.pos", -100.0) <= -45.0:
        pre_align = dict(cur)
        for j_pre in ("shoulder_pan.pos", "wrist_roll.pos", "gripper.pos"):
            if j_pre in target:
                pre_align[j_pre] = target[j_pre]
        smooth_move(robot, pre_align, step_size=max(1.5, step_size * 1.5), step_delay=max(0.015, step_delay * 0.8))
        cur = get_pos(robot)
        max_delta = max(abs(target[j] - cur.get(j, 0.0)) for j in target)
        if max_delta < 0.5:
            return

    L1, L2, L3 = IK_L1, IK_L2, IK_L3

    def _fk(pos):
        lift = pos.get("shoulder_lift.pos", 0.0)
        elb = pos.get("elbow_flex.pos", 0.0)
        wst = pos.get("wrist_flex.pos", 0.0)
        t1 = math.radians(90.0 - lift)
        t2 = math.radians(-elb - 81.0)
        pitch = t1 + t2 - math.radians(wst + 5.0)
        rho = L1 * math.cos(t1) + L2 * math.cos(t1 + t2) + L3 * math.cos(pitch)
        z = L1 * math.sin(t1) + L2 * math.sin(t1 + t2) + L3 * math.sin(pitch)
        return rho, z, pitch

    def _ik(rho_tip, z_tip, pitch):
        rho_p = rho_tip - L3 * math.cos(pitch)
        z_p = z_tip - L3 * math.sin(pitch)
        D_sq = rho_p**2 + z_p**2
        cos_t2 = (D_sq - L1**2 - L2**2) / (2.0 * L1 * L2)
        if abs(cos_t2) > 1.0:
            return None
        t2 = -math.acos(np.clip(cos_t2, -1.0, 1.0))
        alpha = math.atan2(z_p, rho_p)
        beta = math.atan2(L2 * math.sin(t2), L1 + L2 * math.cos(t2))
        t1 = alpha - beta
        lift = 90.0 - math.degrees(t1)
        elb = -math.degrees(t2) - 81.0
        wst = math.degrees(t1 + t2 - pitch) - 5.0
        return lift, elb, wst

    rho_0, z_0, pitch_0 = _fk(cur)
    rho_1, z_1, pitch_1 = _fk(target)
    n_steps = max(15, int(max_delta / step_size))

    trajectory = []
    feasible = True
    for s in range(1, n_steps + 1):
        t = s / float(n_steps)
        t_eased = 0.5 * (1.0 - math.cos(math.pi * t))
        rho = rho_0 + t_eased * (rho_1 - rho_0)
        z = z_0 + t_eased * (z_1 - z_0)
        pitch = pitch_0 + t_eased * (pitch_1 - pitch_0)
        sol = _ik(rho, z, pitch)
        if sol is None:
            feasible = False
            break
        interp = dict(target)
        interp["shoulder_pan.pos"] = cur.get("shoulder_pan.pos", 0.0) + t_eased * (target.get("shoulder_pan.pos", 0.0) - cur.get("shoulder_pan.pos", 0.0))
        interp["shoulder_lift.pos"] = sol[0]
        interp["elbow_flex.pos"] = sol[1]
        interp["wrist_flex.pos"] = sol[2]
        interp["wrist_roll.pos"] = cur.get("wrist_roll.pos", 29.27) + t_eased * (target.get("wrist_roll.pos", 29.27) - cur.get("wrist_roll.pos", 29.27))
        interp["gripper.pos"] = target.get("gripper.pos", GRIPPER_OPEN_POS_DEG)
        trajectory.append(interp)

    if feasible and len(trajectory) == n_steps:
        for cmd in trajectory:
            robot.send_action(cmd)
            time.sleep(step_delay)
    else:
        smooth_move(robot, target, step_size=step_size, step_delay=step_delay)


def connect_robot():
    if SOFollower is None or SOFollowerRobotConfig is None:
        raise RuntimeError("LeRobot SOFollower modules are not installed.")
    print("🔌 Connecting to SO-ARM101...")
    config = SOFollowerRobotConfig(port=PORT, id=ARM_ID, use_degrees=True)
    robot = SOFollower(config)

    import pathlib as _pathlib
    import builtins as _builtins
    _hf_home = _pathlib.Path(os.environ.get("HF_HOME", os.environ.get("TRANSFORMERS_CACHE", str(_pathlib.Path.home() / ".cache" / "huggingface"))))
    _calib_search = [
        _pathlib.Path(f"/root/ros2_ws/calibration/{ARM_ID}.json"),
        _pathlib.Path(f"/root/ros2_ws/scripts/{ARM_ID}.json"),
        _pathlib.Path(__file__).parent / f"{ARM_ID}.json",
        _pathlib.Path(__file__).parent.parent / "calibration" / f"{ARM_ID}.json",
        _pathlib.Path(__file__).parent / "calibration" / f"{ARM_ID}.json",
        _pathlib.Path(f"calibration/{ARM_ID}.json"),
        _pathlib.Path(f"/data/models/huggingface/lerobot/calibration/robots/so101_follower/{ARM_ID}.json"),
        _pathlib.Path(f"/data/models/huggingface/lerobot/calibration/robots/so_follower/{ARM_ID}.json"),
        _hf_home / f"lerobot/calibration/robots/so101_follower/{ARM_ID}.json",
        _hf_home / f"lerobot/calibration/robots/so_follower/{ARM_ID}.json",
        _pathlib.Path(f"/root/.cache/huggingface/lerobot/calibration/robots/so101_follower/{ARM_ID}.json"),
        _pathlib.Path(f"/root/.cache/huggingface/lerobot/calibration/robots/so_follower/{ARM_ID}.json"),
        _pathlib.Path.home() / f".cache/huggingface/lerobot/calibration/robots/so101_follower/{ARM_ID}.json",
        _pathlib.Path.home() / f".cache/huggingface/lerobot/calibration/robots/so_follower/{ARM_ID}.json",
    ]
    _calib_path = next((p for p in _calib_search if p.exists()), None)

    _EMBEDDED_CALIB = {
        "shoulder_pan":  {"id": 1, "drive_mode": 0, "homing_offset": 1604,  "range_min": 962,  "range_max": 3486},
        "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": -1498, "range_min": 814,  "range_max": 3207},
        "elbow_flex":    {"id": 3, "drive_mode": 0, "homing_offset": 1619,  "range_min": 882,  "range_max": 3138},
        "wrist_flex":    {"id": 4, "drive_mode": 0, "homing_offset": -1885, "range_min": 887,  "range_max": 3243},
        "wrist_roll":    {"id": 5, "drive_mode": 0, "homing_offset": -1120, "range_min": 765,  "range_max": 3495},
        "gripper":       {"id": 6, "drive_mode": 0, "homing_offset": 1947,  "range_min": 1530, "range_max": 2860},
    }

    if _calib_path is not None:
        print(f"   📂 Calibration: {_calib_path}")
        with open(_calib_path) as _f:
            _calib_data = json.load(_f)
    else:
        print(f"   📂 Calibration file not found on disk — using embedded calibrated profile for '{ARM_ID}'.")
        _calib_data = _EMBEDDED_CALIB

    if hasattr(robot, "bus") and hasattr(robot.bus, "default_num_retry"):
        robot.bus.default_num_retry = 3

    connected = False
    last_err = None
    for attempt in range(1, 4):
        try:
            try:
                robot.connect(calibrate=False)
            except TypeError:
                _real_input = _builtins.input

                def _auto_use_file(prompt=""):
                    if "enter" in prompt.lower() and "range" not in prompt.lower():
                        return ""
                    _builtins.input = _real_input
                    return _real_input(prompt)

                _builtins.input = _auto_use_file
                try:
                    robot.connect()
                finally:
                    _builtins.input = _real_input
            connected = True
            break
        except Exception as e:
            last_err = e
            print(f"   ⚠️  Connection attempt {attempt}/3 failed: {e}")
            if hasattr(robot, "bus"):
                try:
                    robot.bus.disconnect()
                except Exception:
                    pass
            time.sleep(0.6)

    if not connected:
        raise RuntimeError(f"Could not connect to arm: {last_err}")

    from types import SimpleNamespace as _NS
    _MC = None
    for _mc_mod in ("lerobot.motors.motors_bus", "lerobot.motors.feetech", "lerobot.common.robot_devices.motors.feetech"):
        try:
            import importlib as _il
            _mod = _il.import_module(_mc_mod)
            for _cname in ("MotorCalibration", "CalibrationData", "Calibration"):
                if hasattr(_mod, _cname):
                    _MC = getattr(_mod, _cname)
                    break
            if _MC:
                break
        except Exception:
            pass

    def _make_motor_calib(d: dict):
        if _MC is not None:
            try:
                import dataclasses as _dc
                if _dc.is_dataclass(_MC):
                    _fields = {f.name for f in _dc.fields(_MC)}
                    return _MC(**{k: v for k, v in d.items() if k in _fields})
                return _MC(**d)
            except Exception:
                pass
        return _NS(**d)

    _typed_calib = {_motor: _make_motor_calib(_jdata) for _motor, _jdata in _calib_data.items() if isinstance(_jdata, dict)}
    _registered = False
    for _method in ("set_calibration", "load_calibration", "_set_calibration"):
        if hasattr(robot.bus, _method):
            for _payload in (_typed_calib, _calib_data):
                try:
                    getattr(robot.bus, _method)(_payload)
                    _registered = True
                    break
                except Exception:
                    pass
            if _registered:
                break
    if not _registered:
        for _attr in ("calibration", "_calibration"):
            try:
                setattr(robot.bus, _attr, _typed_calib)
                break
            except Exception:
                pass

    print("   ✅ Arm connected and calibration registered")
    if not check_servo_health(robot):
        robot.disconnect()
        raise RuntimeError("Servo health check failed — power cycle arm.")
    return robot


# ═══════════════════════════════════════════════════════════════════════════════
# Latency Profiler & Forward Kinematics
# ═══════════════════════════════════════════════════════════════════════════════
class LatencyProfiler:
    def __init__(self):
        self.stage_timings: Dict[str, float] = {}
        self.stage_budgets: Dict[str, float] = {
            "Stage 1: Semantic Confirmation & Dense Masking": 350.0,
            "Stage 1.3: Deprojection & Table Plane Fit": 35.0,
            "Stage 2: 6-DoF Point-Cloud Grasp Synthesis": 180.0,
            "Stage 3: Local Asymmetric Transform & 5-DoF IK": 20.0,
            "Total Grasp Pipeline": 1500.0,
        }
        self.history: List[Dict[str, float]] = []

    def record(self, stage_name: str, duration_ms: float):
        self.stage_timings[stage_name] = duration_ms

    def start_run(self):
        self.stage_timings = {}

    def end_run(self):
        if "Total Grasp Pipeline" not in self.stage_timings:
            self.stage_timings["Total Grasp Pipeline"] = sum(
                v for k, v in self.stage_timings.items() if k != "Stage 1.3: Deprojection & Table Plane Fit"
            )
        self.history.append(dict(self.stage_timings))

    def print_summary(self):
        print("\n" + "=" * 75)
        print(" [LATENCY PROFILER] SUB-3-SECOND PIPELINE EXECUTION BENCHMARK")
        print("=" * 75)
        all_passed = True
        for stage, duration in self.stage_timings.items():
            budget = self.stage_budgets.get(stage, 3000.0)
            status = "PASS" if duration <= budget else "EXCEEDS BUDGET"
            flag = "[OK]" if duration <= budget else "[WARN]"
            if duration > budget:
                all_passed = False
            print(f"  {flag} {stage:<48}: {duration:6.2f} ms (Budget: {budget:6.1f} ms) -> {status}")
        print("-" * 75)
        total_duration = self.stage_timings.get("Total Grasp Pipeline", 0.0)
        overall_status = "MEETS TARGET (<1500ms)" if total_duration <= 1500.0 else ("PASS (<3000ms)" if total_duration <= 3000.0 else "FAIL (>3000ms)")
        print(f"  --> Cumulative End-to-End Latency: {total_duration:6.2f} ms | Status: {overall_status}")
        print("=" * 75 + "\n")
        return all_passed


GLOBAL_PROFILER = LatencyProfiler()


def profile_stage(stage_name: str, target_ms: float = 350.0):
    def decorator(func):
        def wrapper(*args, **kwargs):
            t_start = time.perf_counter()
            result = func(*args, **kwargs)
            GLOBAL_PROFILER.record(stage_name, (time.perf_counter() - t_start) * 1000.0)
            return result
        return wrapper
    return decorator


def forward_kinematics(q: Dict[str, float]) -> np.ndarray:
    """Full 4x4 homogeneous Forward Kinematics returning T_wrist_base."""
    pan  = math.radians(-q.get("shoulder_pan.pos",  0.0) - PAN_ZERO_OFFSET_DEG)
    lift = q.get("shoulder_lift.pos", 0.0)
    elb  = q.get("elbow_flex.pos",    0.0)
    wst  = q.get("wrist_flex.pos",    0.0)
    roll = math.radians(-q.get("wrist_roll.pos",   0.0))

    t1 = math.radians(90.0 - lift)
    t2 = t1 - math.radians(elb + 81.0)
    t3 = t2 - math.radians(wst + 5.0)

    rho_w = IK_L1 * math.cos(t1) + IK_L2 * math.cos(t2)
    z_w   = IK_L1 * math.sin(t1) + IK_L2 * math.sin(t2)
    wx, wy, wz = rho_w * math.cos(pan), rho_w * math.sin(pan), z_w

    ax = math.cos(t3) * math.cos(pan)
    ay = math.cos(t3) * math.sin(pan)
    az = math.sin(t3)
    zx, zy, zz = -math.sin(pan), math.cos(pan), 0.0
    yx = zy * az - zz * ay
    yy = zz * ax - zx * az
    yz = zx * ay - zy * ax

    R_base = np.array([[ax, yx, zx], [ay, yy, zy], [az, yz, zz]], dtype=np.float64)
    R_roll = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(roll), -math.sin(roll)],
        [0.0, math.sin(roll),  math.cos(roll)]
    ], dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_base @ R_roll
    T[:3, 3] = [wx, wy, wz]
    return T


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 0: SmolVLM2-500M Batch Attribute Gate & 3D-Space Rejection Cache
# ═══════════════════════════════════════════════════════════════════════════════
SMOLVLM_MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

_BASE_OBJECT_NOUNS = [
    "bottle", "flask", "jug", "cup", "mug", "glass", "can", "tin",
    "ball", "sphere", "phone", "smartphone", "box", "carton", "cube",
    "block", "bowl", "plate", "book", "notebook", "remote", "controller",
    "shoe", "bag", "pillow", "pen", "pencil", "marker", "key", "keys",
    "cloth", "towel", "shirt", "sock", "glove", "apple", "orange", "banana",
]


def extract_base_object_and_checks(target_desc: str) -> Tuple[str, List[Tuple[str, Optional[str]]]]:
    """
    Splits any natural user phrase (e.g. 'bottle with its missing grey translucent cap',
    'crushed bottle', 'folded blue towel', 'mug with a chipped rim') into:
      1. base_noun: single object class for fast YOLO-World detection
      2. checks:    list of (positive_question, optional_opposite_question) pairs.
    Handles absence clauses ('missing ... cap', 'without ...') so modifiers inside the
    absent clause aren't treated as required attributes of the object itself, and falls
    back to a universal contrastive full-phrase check for any arbitrary description.
    """
    import re
    desc_low = target_desc.strip().lower()
    raw_words = [w.strip(".,!?;:'\"") for w in desc_low.split() if w.strip(".,!?;:'\"")]

    base_noun = None
    for noun in _BASE_OBJECT_NOUNS:
        if noun in raw_words or re.search(rf"\b{re.escape(noun)}\b", desc_low):
            base_noun = noun
            break
    if base_noun is None:
        base_noun = raw_words[-1] if raw_words else "object"

    checks: List[Tuple[str, Optional[str]]] = [(f"Is the main object a {base_noun}?", None)]

    # Split off absence/negation clause (e.g. "missing grey translucent cap", "without lid")
    neg_triggers = ("missing", "without", "no", "lacking", "removed", "off")
    pos_words: List[str] = []
    has_cap_off = any(p in desc_low for p in ("cap removed", "no cap", "without cap", "without a cap", "cap off", "uncapped")) or (
        "cap" in raw_words and any(t in raw_words for t in ("missing", "without", "no", "removed", "off", "lacking"))
    )
    has_cap_on = (not has_cap_off) and (
        any(p in desc_low for p in ("cap on", "with cap", "with a cap", "capped"))
    )

    in_absence_clause = False
    for w in raw_words:
        if w in neg_triggers:
            in_absence_clause = True
            continue
        if in_absence_clause:
            # Stop ignoring once we hit a conjunction or the base noun itself
            if w in ("and", "but", base_noun):
                in_absence_clause = False
            else:
                continue
        pos_words.append(w)

    if has_cap_off:
        checks.append((
            f"the {base_noun} has no cap or lid on top (completely open neck)",
            f"the {base_noun} has a cap or lid closed on its top",
        ))
    elif has_cap_on:
        checks.append((
            f"the {base_noun} has a cap or lid closed on its top",
            f"the {base_noun} has no cap or lid on top (completely open neck)",
        ))

    if any(p in desc_low for p in ("crushed", "squished", "dented", "crumpled", "deformed", "bent", "smashed", "warped", "flattened", "squashed")):
        checks.append((
            f"the {base_noun} is deformed, crushed, dented, or bent",
            f"the {base_noun} is smooth, intact, and uncrushed",
        ))

    if any(p in desc_low for p in ("folded", "creased")):
        checks.append((
            f"the {base_noun} is folded or creased",
            f"the {base_noun} is flat and unfolded",
        ))

    if any(p in desc_low for p in ("sparkly", "glittery", "glitter", "shiny", "metallic")):
        checks.append((
            f"the {base_noun} looks sparkly, glittery, or shiny",
            f"the {base_noun} is matte and non-sparkly",
        ))

    stopwords = set(_BASE_OBJECT_NOUNS) | {
        "with", "its", "their", "a", "an", "the", "that", "has", "have", "been",
        "is", "are", "of", "on", "in", "for", "to", "and", "but", "very", "really",
        "cap", "removed", "no", "without", "off", "uncapped", "capped", "missing", "lacking",
        "crushed", "squished", "dented", "crumpled", "deformed", "bent", "smashed", "warped", "flattened", "squashed",
        "folded", "creased",
        "sparkly", "glittery", "glitter", "shiny", "metallic", "looks", "look",
    }
    remaining = [w for w in pos_words if w not in stopwords]

    # If there are remaining condition/attribute words (or multi-word custom condition like "chipped rim"),
    # verify the user's exact phrase contrastively when multiple words exist, or single attribute if 1 word.
    if len(remaining) == 1:
        attr = remaining[0]
        checks.append((
            f"the {base_noun} is {attr}",
            f"the {base_noun} is not {attr}",
        ))
    elif len(remaining) > 1:
        checks.append((
            f"this {base_noun} matches '{target_desc}'",
            f"this {base_noun} does NOT match '{target_desc}'",
        ))

    return base_noun, checks


class RejectionCache3D:
    """
    Caches rejected object centroids (arm base frame) + tight object-only footprint
    (binary bbox + physical 3D extent half-axes, zero extra margin) so nearby neighboring
    objects are never swallowed. Clears after vacate_s or hard max_ttl_s.
    """

    def __init__(self, radius_mm: float = 35.0, vacate_s: float = 4.0, max_ttl_s: float = 8.0):
        self.radius_mm = radius_mm
        self.vacate_s = vacate_s
        self.max_ttl_s = max_ttl_s
        # [x, y, z, last_seen_t, reason, bbox, created_t, half_extents_xyz, ttl_s, pan_deg]
        self._entries: List[List[Any]] = []

    @staticmethod
    def _derive_half_extents(extent_mm: Optional[Tuple[float, float, float]], fallback_r: float) -> Tuple[float, float, float]:
        if extent_mm is None:
            r = max(12.0, min(40.0, float(fallback_r)))
            return (r, r, max(20.0, r * 1.5))
        ex, ey, ez = float(extent_mm[0]), float(extent_mm[1]), float(extent_mm[2])
        return (
            min(55.0, max(12.0, 0.45 * ex)),
            min(55.0, max(12.0, 0.45 * ey)),
            min(85.0, max(15.0, 0.50 * ez)),
        )

    @staticmethod
    def _matches_entry(
        e: List[Any],
        xyz_base: Optional[Tuple[float, float, float]],
        bbox: Optional[Tuple[int, int, int, int]],
        pan_deg: Optional[float] = None,
    ) -> bool:
        e_bbox = e[5]
        iou = compute_iou(list(bbox), list(e_bbox)) if (bbox is not None and e_bbox is not None) else None
        if iou is not None and iou >= 0.45:
            return True

        # Stationary camera check: disjoint boxes on screen are distinct objects (never swallow neighbor)
        e_pan = e[9] if len(e) > 9 else None
        same_view = (pan_deg is None or e_pan is None or abs(float(pan_deg) - float(e_pan)) < 3.0)
        if same_view and iou is not None and iou < 0.15:
            return False

        if xyz_base is not None and e[0] is not None:
            hx, hy, hz = e[7] if (len(e) > 7 and e[7] is not None) else (30.0, 30.0, 45.0)
            norm_d2 = (
                ((xyz_base[0] - e[0]) / max(10.0, hx)) ** 2
                + ((xyz_base[1] - e[1]) / max(10.0, hy)) ** 2
                + ((xyz_base[2] - e[2]) / max(15.0, hz)) ** 2
            )
            return norm_d2 <= 1.0
        return False

    def add(self, xyz_base: Optional[Tuple[float, float, float]], reason: str = "rejected",
            bbox: Optional[Tuple[int, int, int, int]] = None,
            extent_mm: Optional[Tuple[float, float, float]] = None,
            ttl_s: Optional[float] = None,
            pan_deg: Optional[float] = None):
        if xyz_base is None and bbox is None:
            return
        now = time.time()
        half_ext = self._derive_half_extents(extent_mm, self.radius_mm)
        entry_ttl = float(ttl_s) if ttl_s is not None else float(self.max_ttl_s)
        for e in self._entries:
            if self._matches_entry(e, xyz_base, bbox, pan_deg=pan_deg):
                if xyz_base is not None:
                    e[0], e[1], e[2] = xyz_base[0], xyz_base[1], xyz_base[2]
                e[3], e[4] = now, reason
                if bbox is not None:
                    e[5] = tuple(bbox)
                if len(e) > 6:
                    e[6] = now
                if extent_mm is not None and len(e) > 7:
                    e[7] = half_ext
                if len(e) > 8:
                    e[8] = entry_ttl
                if pan_deg is not None and len(e) > 9:
                    e[9] = float(pan_deg)
                return
        px = (xyz_base[0], xyz_base[1], xyz_base[2]) if xyz_base is not None else (None, None, None)
        self._entries.append([
            px[0], px[1], px[2], now, reason,
            tuple(bbox) if bbox is not None else None,
            now, half_ext, entry_ttl, float(pan_deg) if pan_deg is not None else None,
        ])
        if xyz_base is not None:
            print(f"   🚫 Cached object-only rejection at ({xyz_base[0]:+.0f}, {xyz_base[1]:+.0f}, {xyz_base[2]:+.0f}) mm ext={tuple(round(v) for v in half_ext)} [{reason}]")
        else:
            print(f"   🚫 Cached 2D rejection at box={bbox} [{reason}]")

    def mark_seen_or_check(self, xyz_base: Optional[Tuple[float, float, float]],
                           bbox: Optional[Tuple[int, int, int, int]] = None,
                           pan_deg: Optional[float] = None) -> bool:
        now = time.time()
        for e in self._entries:
            if self._matches_entry(e, xyz_base, bbox, pan_deg=pan_deg):
                e[3] = now
                if bbox is not None:
                    e[5] = tuple(bbox)
                return True
        return False

    def shift_timestamps(self, delta_s: float):
        """Compensate cached timestamps for blocking VLM inference time on another object."""
        if delta_s > 0.0:
            for e in self._entries:
                e[3] += delta_s
                if len(e) > 6:
                    e[6] += delta_s

    def prune_vacated(self) -> int:
        """Remove entries vacated for >= vacate_s or expired past ttl_lim. Returns count expired by TTL."""
        if not self._entries:
            return 0
        now = time.time()
        kept = []
        ttl_expired = 0
        for e in self._entries:
            created_t = e[6] if len(e) > 6 else e[3]
            ttl_lim = float(e[8]) if len(e) > 8 else float(self.max_ttl_s)
            unseen_expired = (now - e[3]) > self.vacate_s
            age_expired = (now - created_t) > ttl_lim
            if not unseen_expired and not age_expired:
                kept.append(e)
            else:
                loc_str = f"({e[0]:+.0f}, {e[1]:+.0f}, {e[2]:+.0f}) mm" if e[0] is not None else f"box={e[5]}"
                tag = "vacated 3D" if (unseen_expired and e[0] is not None) else ("vacated 2D" if unseen_expired else "expired TTL")
                if not unseen_expired:
                    ttl_expired += 1
                print(f"   ♻️  Cleared {tag} rejection at {loc_str}")
        self._entries = kept
        return ttl_expired


class SmolVLM2Verifier:
    """
    Single-pass batched Mini-VLM verifier using HuggingFaceTB/SmolVLM2-500M-Video-Instruct.
    Uses do_image_splitting=False on a tight ROI crop for fast (~150-350 ms) Jetson inference.
    """

    def __init__(self, model_id: str = SMOLVLM_MODEL_ID):
        self.model_id = model_id
        self.processor = None
        self.model = None
        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.dtype = torch.float16 if (torch is not None and self.device == "cuda") else (torch.float32 if torch is not None else None)

    def load(self) -> bool:
        if self.model is not None:
            return True
        try:
            import PIL
            import PIL.Image
            import PIL.ImagePalette
            import transformers
            from transformers import AutoProcessor
            try:
                from transformers import AutoModelForImageTextToText as _VLMAutoModel
            except ImportError:
                print(f"   ⚠️  transformers {transformers.__version__} is too old for SmolVLM2 (needs >= 4.49.0).")
                print("   👉 Run: pip3 install --upgrade \"transformers>=4.49.0\"")
                from transformers import AutoModelForVision2Seq as _VLMAutoModel
            print(f"🧠 Loading {self.model_id} ({self.device}, cache={os.environ.get('HF_HOME', 'default')})...")
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            if hasattr(self.processor, "tokenizer"):
                self.processor.tokenizer.padding_side = "left"
            if hasattr(self.processor, "image_processor"):
                ip = self.processor.image_processor
                if hasattr(ip, "do_image_splitting"):
                    ip.do_image_splitting = False
                if hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
                    ip.size["longest_edge"] = 512
                if hasattr(ip, "max_image_size") and isinstance(ip.max_image_size, dict) and "longest_edge" in ip.max_image_size:
                    ip.max_image_size["longest_edge"] = 512
            self.model = _VLMAutoModel.from_pretrained(self.model_id, torch_dtype=self.dtype).to(self.device)
            self.model.eval()
            self._yes_ids = self._collect_token_ids(["Yes", "yes", "YES"])
            self._no_ids = self._collect_token_ids(["No", "no", "NO"])
            self._a_ids = self._collect_token_ids(["A", "a"])
            self._b_ids = self._collect_token_ids(["B", "b"])
            # Warmup single inference before arm connect
            dummy_crop = np.zeros((256, 256, 3), dtype=np.uint8)
            self.verify(dummy_crop, "bottle", log_shape=True)
            print("   ✅ SmolVLM2-500M ready & warmed up (debiased A/B + Yes/No logit gate)")
            return True
        except Exception as e:
            print(f"   ⚠️  SmolVLM2 load failed ({e}) — running without VLM gate")
            self.model = None
            return False

    def _collect_token_ids(self, words: List[str]) -> List[int]:
        ids = []
        tok = self.processor.tokenizer
        for w in words:
            for variant in (w, " " + w):
                enc = tok.encode(variant, add_special_tokens=False)
                if len(enc) == 1 and enc[0] not in ids:
                    ids.append(enc[0])
        return ids

    @staticmethod
    def _build_ends_zoom_crop(proc_crop: np.ndarray) -> np.ndarray:
        """
        Build a high-res close-up crop focusing on the bottle's cap / neck / ends
        so small (~25px) caps get ~20+ visual tokens in SmolVLM2 instead of <1 token.
        """
        h, w = proc_crop.shape[:2]
        if w > 1.35 * h and w >= 80:
            end_w = max(24, int(0.42 * w))
            left_end = proc_crop[:, :end_w]
            right_end = proc_crop[:, w - end_w:]
            sep = np.zeros((h, 8, 3), dtype=np.uint8)
            zoom = cv2.hconcat([left_end, sep, right_end])
        else:
            top_h = max(24, int(0.50 * h))
            zoom = proc_crop[:top_h, :]
        zh, zw = zoom.shape[:2]
        scale = 512.0 / float(max(zh, zw))
        new_w = max(32, int(round(zw * scale)))
        new_h = max(32, int(round(zh * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        return cv2.resize(zoom, (new_w, new_h), interpolation=interp)

    @staticmethod
    def _wrap_yes_no_question(question: str, use_dual: bool = False) -> str:
        if use_dual:
            return (
                "Image 1 shows the full object and Image 2 zooms into its top or ends "
                "(ignore any white robotic gripper). Look closely at Image 1. "
                f"{question} Answer with Yes or No."
            )
        return (
            "Ignore any white robotic gripper in the foreground. "
            f"Look closely at the target object. {question} Answer with Yes or No."
        )

    @staticmethod
    def _wrap_ab_choice(opt_a: str, opt_b: str, use_dual: bool = False) -> str:
        if use_dual:
            return (
                "Image 1 shows the full object and Image 2 zooms closely into its top or ends "
                "(ignore any white robotic gripper). Look carefully at Image 2 for whether a cap or lid is present. "
                f"Which statement is true? (A) {opt_a}. (B) {opt_b}. Reply with only A or B."
            )
        return (
            "Ignore any white robotic gripper in the foreground. "
            "Look carefully at the full shape and appearance of the target object. "
            f"Which statement is true? (A) {opt_a}. (B) {opt_b}. Reply with only A or B."
        )

    def verify(self, crop_bgr: np.ndarray, target_desc: str, log_shape: bool = False,
               describe: bool = False) -> Tuple[bool, Dict[str, Any]]:
        if self.model is None or self.processor is None:
            return True, {"status": "vlm_unavailable_passthrough"}

        from PIL import Image as PILImage
        _, checks = extract_base_object_and_checks(target_desc)
        needs_ends_zoom = any(
            any(k in (c or "").lower() for k in ("cap", "lid", "open neck", "uncapped", "rim"))
            for pair in checks for c in pair if c
        )

        orig_h, orig_w = crop_bgr.shape[:2]
        raw_luma = float(np.mean(crop_bgr))
        low_light_applied = raw_luma < 115.0
        proc_crop = _enhance_low_light(crop_bgr)
        ch, cw = proc_crop.shape[:2]
        if max(ch, cw) > 512:
            s = 512.0 / float(max(ch, cw))
            proc_crop = cv2.resize(proc_crop, (max(32, int(cw * s)), max(32, int(ch * s))), interpolation=cv2.INTER_AREA)
        vlm_h, vlm_w = proc_crop.shape[:2]
        pil_img = PILImage.fromarray(cv2.cvtColor(proc_crop, cv2.COLOR_BGR2RGB))

        if needs_ends_zoom:
            zoom_crop = self._build_ends_zoom_crop(proc_crop)
            zh, zw = zoom_crop.shape[:2]
            pil_zoom = PILImage.fromarray(cv2.cvtColor(zoom_crop, cv2.COLOR_BGR2RGB))
            row_images = [pil_img, pil_zoom]
        else:
            zoom_crop, zw, zh = None, 0, 0
            row_images = [pil_img]

        if not log_shape:
            mode_tag = "Dual-View" if needs_ends_zoom else "Full-Body"
            zoom_info = f", ends_zoom={zw}x{zh}" if needs_ends_zoom else ""
            print(
                f"\n🔎 [STEP: Stage 0 — SmolVLM2 {mode_tag} Verification] target='{target_desc}' | "
                f"crop={orig_w}x{orig_h} -> full={vlm_w}x{vlm_h}{zoom_info} | "
                f"luma={raw_luma:.1f} (low_light_boost={'ON' if low_light_applied else 'OFF'})"
            )

        # Optional uncapped free-text description for research data collection & error analysis
        description_text = None
        if needs_ends_zoom:
            describe_prompt_text = (
                "Image 1 shows the full object and Image 2 zooms into its top or ends (ignore any white robotic gripper). "
                "In one short sentence without repeating yourself, describe the main object's color, label, "
                "shape condition, and what is on its top end in Image 2."
            )
        else:
            describe_prompt_text = (
                "Ignore any white robotic gripper in the foreground. In one short sentence without repeating yourself, "
                "describe the main object's color, label, physical condition (intact vs crushed/deformed), and top end."
            )
        describe_ms = 0.0
        if describe and not log_shape:
            desc_content = [{"type": "image"} for _ in row_images] + [{"type": "text", "text": describe_prompt_text}]
            desc_msg = [{"role": "user", "content": desc_content}]
            desc_prompt = self.processor.apply_chat_template(desc_msg, add_generation_prompt=True)
            desc_raw = self.processor(text=desc_prompt, images=row_images, return_tensors="pt")
            desc_in = {
                k: (v.to(self.device, dtype=self.dtype) if torch.is_floating_point(v) else v.to(self.device))
                for k, v in desc_raw.items()
            }
            td0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = self.model.generate(**desc_in, max_new_tokens=512, do_sample=False)
            gen_ids = out_ids[:, desc_in["input_ids"].shape[1]:]
            description_text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            describe_ms = (time.perf_counter() - td0) * 1000.0
            print(f"   📍 [STEP: Stage 0a — Uncapped SmolVLM2 Description ({describe_ms:.0f} ms, max_new_tokens=512)]")
            print(f"      Prompt   : {describe_prompt_text}")
            print(f"      Response : {description_text}")

        flat_wrapped: List[str] = []
        check_spans: List[Tuple[int, Optional[int]]] = []
        for pos_claim, neg_claim in checks:
            if neg_claim is not None:
                # Position-debiased 2-way forced choice: Pass 1 puts pos in (A), Pass 2 swaps pos into (B)
                p1_idx = len(flat_wrapped)
                flat_wrapped.append(self._wrap_ab_choice(pos_claim, neg_claim, use_dual=needs_ends_zoom))
                p2_idx = len(flat_wrapped)
                flat_wrapped.append(self._wrap_ab_choice(neg_claim, pos_claim, use_dual=needs_ends_zoom))
                check_spans.append((p1_idx, p2_idx))
            else:
                idx = len(flat_wrapped)
                flat_wrapped.append(self._wrap_yes_no_question(pos_claim, use_dual=needs_ends_zoom))
                check_spans.append((idx, None))

        prompts = []
        for wrapped_q in flat_wrapped:
            msg_content = [{"type": "image"} for _ in row_images] + [{"type": "text", "text": wrapped_q}]
            messages = [{"role": "user", "content": msg_content}]
            prompts.append(self.processor.apply_chat_template(messages, add_generation_prompt=True))

        raw_inputs = self.processor(
            text=prompts,
            images=[row_images for _ in flat_wrapped],
            padding=True,
            return_tensors="pt",
        )
        inputs = {
            k: (v.to(self.device, dtype=self.dtype) if torch.is_floating_point(v) else v.to(self.device))
            for k, v in raw_inputs.items()
        }
        if log_shape and "pixel_values" in inputs:
            print(f"   📐 [Warmup] SmolVLM2 pixel_values shape: {tuple(inputs['pixel_values'].shape)}")

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**inputs)
        last_logits = outputs.logits[:, -1, :].float()  # (B, vocab)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        def _pair_stats(row_idx: int, pos_ids: List[int], neg_ids: List[int]) -> Tuple[float, float, float]:
            l_pos = float(torch.max(last_logits[row_idx, pos_ids]).item())
            l_neg = float(torch.max(last_logits[row_idx, neg_ids]).item())
            p_pos = float(torch.softmax(torch.tensor([l_pos, l_neg]), dim=0)[0].item())
            return p_pos, l_pos, l_neg

        verdicts = []
        parts = []
        check_scores = []
        min_ab_log_odds = 0.14  # >= 53.5% debiased confidence so ~50% coin-flips are rejected
        if not log_shape:
            mode_tag = "Dual-View" if needs_ends_zoom else "Full-Body"
            print(f"   📍 [STEP: Stage 0b — Batched Debiased {mode_tag} Logit Gate ({dt_ms:.0f} ms)]")
        for i, (idx1, idx2) in enumerate(check_spans):
            if idx2 is not None:
                # Pass 1: target claim is (A), opposite is (B)
                p_a1, la1, lb1 = _pair_stats(idx1, self._a_ids, self._b_ids)
                # Pass 2: opposite is (A), target claim is (B)
                p_b2, lb2, la2 = _pair_stats(idx2, self._b_ids, self._a_ids)
                # Symmetrized log-odds cancels both A/B token prior & slot-order bias
                debiased_log_odds = 0.5 * ((la1 - lb1) + (lb2 - la2))
                p_debiased = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, debiased_log_odds)))))
                ok = debiased_log_odds >= min_ab_log_odds
                verdicts.append(ok)
                parts.append(f"{i + 1}:{'YES' if ok else 'NO'} {p_debiased * 100:.0f}% (A={p_a1 * 100:.0f}%, B={p_b2 * 100:.0f}%)")
                if not log_shape:
                    print(f"      Check #{i + 1} [Counterbalanced A/B] Target=(+): {checks[i][0]}")
                    print(f"                                        Other =(-): {checks[i][1]}")
                    print(f"         Pass 1 Prompt : {flat_wrapped[idx1]}")
                    print(f"                Score  : P(A=target)={p_a1 * 100:.1f}% (logits: A={la1:+.2f}, B={lb1:+.2f})")
                    print(f"         Pass 2 Prompt : {flat_wrapped[idx2]}")
                    print(f"                Score  : P(B=target)={p_b2 * 100:.1f}% (logits: A={la2:+.2f}, B={lb2:+.2f})")
                    print(f"         => Debiased P(target)={p_debiased * 100:.1f}% (log-odds={debiased_log_odds:+.3f}) -> {'PASS' if ok else 'FAIL'} (need >= 53.5%, log-odds >= +{min_ab_log_odds:.2f})")
                check_scores.append({
                    "check": i + 1, "mode": "counterbalanced_ab",
                    "pos_claim": checks[i][0], "neg_claim": checks[i][1],
                    "pass1_prompt": flat_wrapped[idx1], "pass2_prompt": flat_wrapped[idx2],
                    "p_pass1_target_a": round(p_a1, 4), "pass1_a_logit": round(la1, 4), "pass1_b_logit": round(lb1, 4),
                    "p_pass2_target_b": round(p_b2, 4), "pass2_a_logit": round(la2, 4), "pass2_b_logit": round(lb2, 4),
                    "debiased_log_odds": round(debiased_log_odds, 4),
                    "p_pos": round(p_debiased, 4),
                    "passed": ok,
                })
            else:
                p_pos, pos_yl, pos_nl = _pair_stats(idx1, self._yes_ids, self._no_ids)
                thresh = 0.40 if i == 0 else 0.50
                ok = p_pos >= thresh
                verdicts.append(ok)
                parts.append(f"{i + 1}:{'YES' if ok else 'NO'} {p_pos * 100:.0f}%")
                if not log_shape:
                    print(f"      Check #{i + 1} [Yes/No] Prompt : {flat_wrapped[idx1]}")
                    print(f"                          Score  : P(Yes)={p_pos * 100:.1f}% (logits: yes={pos_yl:+.2f}, no={pos_nl:+.2f}) -> {'PASS' if ok else 'FAIL'} (need >= {thresh * 100:.0f}%)")
                check_scores.append({
                    "check": i + 1, "mode": "yes_no",
                    "pos_q": checks[i][0], "pos_prompt": flat_wrapped[idx1],
                    "neg_q": None, "neg_prompt": None,
                    "p_pos": round(p_pos, 4), "pos_yes_logit": round(pos_yl, 4), "pos_no_logit": round(pos_nl, 4),
                    "p_neg": None, "passed": ok,
                })

        summary = " | ".join(parts)
        tag = "[Warmup dummy] " if log_shape else ""
        print(f"   🧠 {tag}SmolVLM2 ({dt_ms:.0f} ms): [{summary}] -> {'ACCEPTED' if all(verdicts) else 'REJECTED'}")
        return all(verdicts), {
            "passed": all(verdicts),
            "summary": summary,
            "vlm_ms": round(dt_ms, 2),
            "describe_ms": round(describe_ms, 2),
            "describe_prompt": describe_prompt_text if (describe and not log_shape) else None,
            "description": description_text,
            "crop_orig_wh": [orig_w, orig_h],
            "crop_vlm_wh": [vlm_w, vlm_h],
            "crop_zoom_wh": [zw, zh],
            "crop_mean_luma": round(raw_luma, 2),
            "low_light_boost": low_light_applied,
            "checks": check_scores,
            "_vlm_input_bgr": proc_crop,
            "_vlm_zoom_bgr": zoom_crop,
        }

    def get_cascade_backend(self):
        if not _CASCADE_AVAILABLE or self.model is None or self.processor is None:
            return None
        return SmolVLM2CascadeBackend(self.model, self.processor, torch, device=self.device, dtype=self.dtype)


class ResearchTrialLogger:
    """Logs structured trial JSONL records and crop images for research paper analysis."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.trial_idx = 0
        self.run_id = time.strftime("%Y%m%d_%H%M%S")
        base_log = "/root/ros2_ws/logs" if os.path.exists("/root/ros2_ws/logs") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        self.out_dir = os.path.join(base_log, "research_data", self.run_id)
        self.crops_dir = os.path.join(self.out_dir, "crops")
        self.jsonl_path = os.path.join(self.out_dir, "trials.jsonl")
        if self.enabled:
            os.makedirs(self.crops_dir, exist_ok=True)
            print(f"📊 Research trial logging active: {self.jsonl_path}")

    def log_trial(self, record: Dict[str, Any], crop_bgr: Optional[np.ndarray] = None) -> None:
        if not self.enabled:
            return
        self.trial_idx += 1
        rec = dict(record)
        rec["trial_id"] = self.trial_idx
        rec["timestamp"] = time.time()
        vlm_in_bgr, vlm_zoom_bgr = None, None
        if isinstance(rec.get("vlm"), dict):
            vlm_clean = dict(rec["vlm"])
            vlm_in_bgr = vlm_clean.pop("_vlm_input_bgr", None)
            vlm_zoom_bgr = vlm_clean.pop("_vlm_zoom_bgr", None)
            rec["vlm"] = vlm_clean
        if crop_bgr is not None and crop_bgr.size > 0:
            crop_file = f"trial_{self.trial_idx:04d}.jpg"
            cv2.imwrite(os.path.join(self.crops_dir, crop_file), crop_bgr)
            rec["crop_file"] = crop_file
        if vlm_in_bgr is not None and vlm_in_bgr.size > 0:
            vlm_file = f"trial_{self.trial_idx:04d}_vlm.jpg"
            cv2.imwrite(os.path.join(self.crops_dir, vlm_file), vlm_in_bgr)
            rec["vlm_crop_file"] = vlm_file
        if vlm_zoom_bgr is not None and vlm_zoom_bgr.size > 0:
            zoom_file = f"trial_{self.trial_idx:04d}_zoom.jpg"
            cv2.imwrite(os.path.join(self.crops_dir, zoom_file), vlm_zoom_bgr)
            rec["vlm_zoom_file"] = zoom_file
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(f"   💾 [Research Log] Trial #{self.trial_idx} ({rec.get('outcome', '?')}) saved -> {rec.get('vlm_crop_file') or rec.get('crop_file', 'no_img')}")


def setup_smolvlm2():
    """Permanently download & cache SmolVLM2-500M-Video-Instruct on the Jetson."""
    print(f"📥 Downloading {SMOLVLM_MODEL_ID} to local HuggingFace cache...")
    v = SmolVLM2Verifier()
    if v.load():
        print("✅ SmolVLM2-500M permanently cached and verified!")
    else:
        print("❌ Failed to download/load SmolVLM2-500M.")


_VLM_VERIFIER: Optional[SmolVLM2Verifier] = None


def verify_target_attributes(crop_bgr: np.ndarray, target_desc: str, describe: bool = False) -> Tuple[bool, Dict[str, Any]]:
    """Stage 0 batched SmolVLM2-500M attribute verification."""
    if _VLM_VERIFIER is None:
        return True, {"passed": True, "status": "vlm_disabled"}
    return _VLM_VERIFIER.verify(crop_bgr, target_desc, describe=describe)


# ═══════════════════════════════════════════════════════════════════════════════
# 3-Stage Zero-Shot 6-DoF AnyGrasp Pipeline (Stage 1, Stage 2, Stage 3)
# ═══════════════════════════════════════════════════════════════════════════════
class SemanticConfirmationGate:
    """Stage 1: Dense Affordance Masking, Depth Deprojection & RANSAC Table Plane Fit."""

    def __init__(self,
                 engine_path: Optional[str] = None,
                 conf_threshold: float = 0.75,
                 device: str = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"):
        self.conf_threshold = conf_threshold
        self.device = device
        self.engine_path = engine_path
        self.trt_engine = None
        self.yolo_model = None
        self._init_segmentation_backend()

    def _init_segmentation_backend(self):
        if self.engine_path and os.path.exists(self.engine_path) and self.engine_path.endswith(".engine"):
            try:
                import tensorrt as trt  # noqa: F401
                logger.info(f"Loading TensorRT segmentation engine: {self.engine_path}")
                self.trt_engine = self.engine_path
            except ImportError:
                logger.warning("tensorrt module not found. Falling back to PyTorch/YOLO.")

        if self.trt_engine is None and YOLO is not None:
            for w in ("yolo11n-seg.pt", "yolov8n-seg.pt", "yolo11s-seg.pt"):
                w_resolved = resolve_repo_model_path(w) if _CASCADE_AVAILABLE else (w if os.path.exists(w) else None)
                if w_resolved and os.path.exists(w_resolved):
                    try:
                        self.yolo_model = YOLO(w_resolved)
                        if self.device == "cuda" and torch is not None:
                            self.yolo_model.to(self.device).half()
                        logger.info(f"Loaded YOLO segmentation model: {w_resolved} ({self.device})")
                        break
                    except Exception as e:
                        logger.warning(f"Failed loading {w_resolved}: {e}")

    @profile_stage("Stage 1: Semantic Confirmation & Dense Masking", target_ms=350.0)
    def segment_and_confirm(self,
                            color_img: np.ndarray,
                            bbox: Tuple[int, int, int, int],
                            target_label: str = "bottle",
                            precomputed_mask: Optional[np.ndarray] = None) -> Tuple[bool, Optional[np.ndarray], float, Dict[str, Any]]:
        h_img, w_img = color_img.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))

        if x2 - x1 < 10 or y2 - y1 < 10:
            logger.warning("BBox dimensions too small for segmentation.")
            return False, None, 0.0, {}

        mask = np.zeros((h_img, w_img), dtype=np.uint8)
        conf = 0.0

        if precomputed_mask is not None and np.any(precomputed_mask > 0):
            mask = (precomputed_mask > 0).astype(np.uint8) * 255
            conf = 0.95
        elif self.yolo_model is not None:
            roi = color_img[y1:y2, x1:x2]
            results = self.yolo_model(roi, verbose=False, conf=0.35)
            if len(results) > 0 and results[0].masks is not None:
                r = results[0]
                conf = float(r.boxes.conf[0].cpu().numpy()) if len(r.boxes) > 0 else 0.85
                m_roi = r.masks.data[0].cpu().numpy()
                mask[y1:y2, x1:x2] = cv2.resize((m_roi * 255).astype(np.uint8), (x2 - x1, y2 - y1))
            else:
                conf = 0.80
                mask[y1:y2, x1:x2] = 255
        else:
            roi = color_img[y1:y2, x1:x2]
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, binary_roi = cv2.threshold(gray_roi.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mask[y1:y2, x1:x2] = binary_roi
            conf = 0.88

        if conf < self.conf_threshold:
            logger.warning(f"Semantic confirmation FAILED: conf={conf:.2f} < tau={self.conf_threshold:.2f}")
            return False, None, conf, {}

        meta = {
            "bbox": (x1, y1, x2, y2),
            "label": target_label,
            "conf": conf,
            "mask_pixel_count": int(np.sum(mask > 0)),
        }
        y_indices, _ = np.where(mask > 0)
        if len(y_indices) > 0:
            top_y, bottom_y = np.min(y_indices), np.max(y_indices)
            obj_height_px = bottom_y - top_y
            meta["cap_limit_y_px"] = top_y + 0.20 * obj_height_px
            meta["obj_height_px"] = obj_height_px
            meta["top_y_px"] = top_y
            meta["bottom_y_px"] = bottom_y

        return True, mask, conf, meta

    @profile_stage("Stage 1.3: Deprojection & Table Plane Fit", target_ms=35.0)
    def deproject_and_fit_table(self,
                                depth_img: np.ndarray,
                                mask: np.ndarray,
                                intrinsics: Dict[str, float],
                                q_joints: Dict[str, float],
                                T_cam_wrist: np.ndarray,
                                depth_scale: float = 0.001) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        fx, fy, cx, cy = intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]
        depth_mm = depth_img.astype(np.float32) * (depth_scale * 1000.0 if depth_scale < 0.1 else 1.0)
        valid_range = (depth_mm >= D405_MIN_RANGE_MM) & (depth_mm <= D405_MAX_RANGE_MM)

        v_obj, u_obj = np.where((mask > 0) & valid_range)
        if len(v_obj) < 30:
            raise ValueError(f"Insufficient valid depth points in object mask ({len(v_obj)} points)")

        z_raw_obj = depth_mm[v_obj, u_obj]
        valid_obj_depths = z_raw_obj[z_raw_obj >= 120.0]
        med_z = float(np.median(valid_obj_depths)) if len(valid_obj_depths) >= 20 else float(np.median(z_raw_obj))

        front_shell = (z_raw_obj >= med_z - 45.0) & (z_raw_obj <= med_z + 45.0)
        if np.sum(front_shell) >= 20:
            v_obj, u_obj = v_obj[front_shell], u_obj[front_shell]

        z_obj = depth_mm[v_obj, u_obj]
        P_obj_cam = np.stack([(u_obj - cx) * z_obj / fx, (v_obj - cy) * z_obj / fy, z_obj], axis=-1)

        h_img, w_img = mask.shape[:2]
        pad = 25
        y1_roi, y2_roi = max(0, np.min(v_obj) - pad), min(h_img, np.max(v_obj) + pad)
        x1_roi, x2_roi = max(0, np.min(u_obj) - pad), min(w_img, np.max(u_obj) + pad)
        mask_roi = (mask[y1_roi:y2_roi, x1_roi:x2_roi] > 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        bg_roi = (cv2.dilate(mask_roi, kernel) > 0) & (mask_roi == 0)

        bg_ring_full = np.zeros_like(mask, dtype=bool)
        bg_ring_full[y1_roi:y2_roi, x1_roi:x2_roi] = bg_roi
        v_bg, u_bg = np.where(bg_ring_full & valid_range)
        if len(v_bg) > 20:
            z_bg = depth_mm[v_bg, u_bg]
            P_bg_cam = np.stack([(u_bg - cx) * z_bg / fx, (v_bg - cy) * z_bg / fy, z_bg], axis=-1)
        else:
            P_bg_cam = P_obj_cam.copy()

        T_base_cam = forward_kinematics(q_joints) @ T_cam_wrist
        P_obj_base = (T_base_cam @ np.hstack([P_obj_cam, np.ones((P_obj_cam.shape[0], 1), dtype=np.float32)]).T).T[:, :3]
        P_bg_base = (T_base_cam @ np.hstack([P_bg_cam, np.ones((P_bg_cam.shape[0], 1), dtype=np.float32)]).T).T[:, :3]

        if ENABLE_AZIMUTH_ALIGN_OVERRIDE and "shoulder_pan.pos" in q_joints and len(P_obj_base) > 0:
            q1_servo = math.radians(-q_joints["shoulder_pan.pos"] - PAN_ZERO_OFFSET_DEG)
            u_center = float(np.mean(u_obj)) if len(u_obj) > 0 else cx
            q1_true = q1_servo - (u_center - cx) / fx
            delta_q1 = q1_true - float(np.arctan2(np.mean(P_obj_base[:, 1]), np.mean(P_obj_base[:, 0])))
            c_corr, s_corr = math.cos(delta_q1), math.sin(delta_q1)
            R_corr = np.array([[c_corr, -s_corr, 0.0], [s_corr, c_corr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            P_obj_base = P_obj_base @ R_corr.T
            P_bg_base = P_bg_base @ R_corr.T

        Z_table, n_table = self._fit_table_plane_ransac(P_bg_base, P_obj_base)
        return P_obj_base, P_bg_base, Z_table, n_table

    def _fit_table_plane_ransac(self,
                                P_bg_base: np.ndarray,
                                P_obj_base: np.ndarray,
                                num_iterations: int = 80,
                                inlier_thresh_mm: float = 6.0) -> Tuple[float, np.ndarray]:
        N = P_bg_base.shape[0]
        if N < 10:
            return float(np.min(P_obj_base[:, 2])) - 5.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)

        pts = P_bg_base[np.random.choice(N, 600, replace=False)] if N > 600 else P_bg_base
        M = pts.shape[0]
        p1 = pts[np.random.randint(0, M, size=num_iterations)]
        p2 = pts[np.random.randint(0, M, size=num_iterations)]
        p3 = pts[np.random.randint(0, M, size=num_iterations)]

        normals = np.cross(p2 - p1, p3 - p1)
        normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
        normals[normals[:, 2] < 0] *= -1.0

        valid_planes = normals[:, 2] > 0.85
        if not np.any(valid_planes):
            return float(np.min(P_obj_base[:, 2])) - 5.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)

        normals, p1 = normals[valid_planes], p1[valid_planes]
        d_vals = -np.sum(normals * p1, axis=1)
        dist_matrix = np.abs(pts @ normals.T + d_vals)
        best_idx = np.argmax(np.sum(dist_matrix < inlier_thresh_mm, axis=0))
        best_normal, best_d = normals[best_idx], d_vals[best_idx]
        inlier_pts = pts[dist_matrix[:, best_idx] < inlier_thresh_mm]

        if len(inlier_pts) > 5:
            z_table = float(np.median(inlier_pts[:, 2]))
        else:
            obj_com = np.mean(P_obj_base, axis=0)
            z_table = float((-best_d - best_normal[0] * obj_com[0] - best_normal[1] * obj_com[1]) / (best_normal[2] + 1e-6))

        z_obj_min = float(np.percentile(P_obj_base[:, 2], 5))
        if z_table > (z_obj_min - 2.0):
            z_table = z_obj_min - 5.0
        z_table = float(np.clip(z_table, -215.0, -80.0))
        return z_table, best_normal


def classify_object_geometry(P_obj_base: np.ndarray,
                             target_label: str = "bottle",
                             Z_table: Optional[float] = None) -> Dict[str, Any]:
    com = np.mean(P_obj_base, axis=0)
    cov = np.cov((P_obj_base - com).T)
    evals, evecs = np.linalg.eigh(cov)
    dims = 4.0 * np.sqrt(np.maximum(evals, 1e-6))
    L_major, W_inter, T_minor = float(dims[2]), float(dims[1]), float(dims[0])
    aspect_ratio = L_major / max(W_inter, 1.0)

    v_main = evecs[:, -1].copy()
    if v_main[2] < 0:
        v_main *= -1.0

    z_span_obj = float(np.ptp(P_obj_base[:, 2]))
    tbl_ref = Z_table if Z_table is not None else float(np.min(P_obj_base[:, 2]) - 5.0)
    h_above_table = float(np.max(P_obj_base[:, 2]) - tbl_ref)
    is_cylinder_name = any(kw in str(target_label).lower() for kw in ["bottle", "can", "flask", "cup", "mug"])

    if is_cylinder_name:
        # A standing cylinder has its long axis vertical (|v_main[2]| >= 0.50)
        # and meaningful vertical span (>= 65mm). Relying on z_span_obj avoids
        # misclassifying standing bottles as lying when table Z varies.
        is_standing_cylinder = (abs(v_main[2]) >= 0.50) and (z_span_obj >= 65.0)
        is_flat_lying = not is_standing_cylinder
    else:
        is_standing_cylinder = False
        is_flat_lying = (abs(v_main[2]) < 0.45) or (z_span_obj < 35.0 and h_above_table < 45.0)

    is_standing_or_tilted = (abs(v_main[2]) > 0.35) or (z_span_obj >= 35.0) or is_standing_cylinder
    is_tall_elongated = is_standing_cylinder or (is_standing_or_tilted and not is_flat_lying and (aspect_ratio >= 1.25) and (L_major >= 50.0))
    is_compact = is_standing_or_tilted and not is_tall_elongated and not is_flat_lying

    return {
        "is_standing_cylinder": is_standing_cylinder,
        "is_flat_lying": is_flat_lying,
        "is_compact": is_compact,
        "is_tall_elongated": is_tall_elongated,
        "v_main": v_main,
        "L_major": L_major,
        "W_inter": W_inter,
        "T_minor": T_minor,
        "aspect_ratio": aspect_ratio,
        "z_span_obj": z_span_obj,
        "tbl_ref": tbl_ref,
        "h_above_table": h_above_table,
        "com": com,
    }


class PretrainedGraspEngine:
    """Stage 2: Contact-GraspNet / TensorRT / Antipodal 6-DoF Point-Cloud Grasp Synthesis."""

    def __init__(self,
                 engine_path: Optional[str] = None,
                 num_samples: int = 100,
                 device: str = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"):
        self.engine_path = engine_path
        self.num_samples = num_samples
        self.device = device
        self.trt_session = None
        self.cgn_model = None
        self._init_grasp_network()

    def _init_grasp_network(self):
        if self.engine_path and os.path.exists(self.engine_path) and (self.engine_path.endswith(".onnx") or self.engine_path.endswith(".engine")):
            try:
                import onnxruntime as ort
                self.trt_session = ort.InferenceSession(
                    self.engine_path,
                    providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                logger.info(f"Loaded Contact-GraspNet ONNX/TRT session: {self.engine_path}")
                return
            except Exception as e:
                logger.warning(f"Could not load ONNX/TRT session: {e}")

        ws_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(ws_dir)
        cgn_candidates = [
            self.engine_path,
            os.path.join(ws_dir, "checkpoints", "current.pth"),
            os.path.join(parent_dir, "checkpoints", "current.pth"),
            os.path.join(ws_dir, "models", "current.pth"),
            os.path.join(parent_dir, "models", "current.pth"),
            os.path.join(ws_dir, "cgn_pytorch", "checkpoints", "current.pth"),
            os.path.join(parent_dir, "cgn_pytorch", "checkpoints", "current.pth"),
            "/root/ros2_ws/checkpoints/current.pth",
            "checkpoints/current.pth",
            "models/current.pth",
            "cgn_pytorch/checkpoints/current.pth",
        ]
        cgn_ckpt = next((p for p in cgn_candidates if p and os.path.exists(p) and str(p).endswith(".pth")), None)
        if cgn_ckpt and torch is not None:
            try:
                for d in (ws_dir, parent_dir):
                    if d not in sys.path:
                        sys.path.insert(0, d)
                cgn_root = os.path.abspath(os.path.join(os.path.dirname(cgn_ckpt), "..", ".."))
                if cgn_root not in sys.path:
                    sys.path.insert(0, cgn_root)
                import cgn_pytorch
                logger.info(f"Loading Contact-GraspNet PyTorch model from: {cgn_ckpt}")
                model, _, _ = cgn_pytorch.from_pretrained(cpu=(self.device == "cpu"), checkpoint_path=cgn_ckpt)
                model.eval()
                self.cgn_model = model
                logger.info("✅ Successfully initialized Contact-GraspNet PyTorch engine!")
            except Exception as e:
                logger.warning(f"Could not load Contact-GraspNet PyTorch model: {e}")

    @staticmethod
    def downsample_point_cloud(points: np.ndarray, num_points: int = 2048) -> np.ndarray:
        N = points.shape[0]
        if N <= num_points:
            return points[np.random.choice(N, num_points, replace=True)]
        step = N / float(num_points)
        return points[(np.arange(num_points) * step).astype(np.int32)]

    @profile_stage("Stage 2: 6-DoF Point-Cloud Grasp Synthesis", target_ms=180.0)
    def synthesize_6dof_grasps(self,
                               P_obj_base: np.ndarray,
                               P_bg_base: Optional[np.ndarray] = None,
                               target_label: str = "bottle",
                               Z_table: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        combined_pts = P_obj_base if P_bg_base is None else np.vstack([P_obj_base, P_bg_base[:400]])
        cloud_k = self.downsample_point_cloud(combined_pts, num_points=2048)

        if self.trt_session is not None:
            input_name = self.trt_session.get_inputs()[0].name
            pts_m = (cloud_k / 1000.0).astype(np.float32)[np.newaxis, ...]
            outputs = self.trt_session.run(None, {input_name: pts_m})
            T_grasps = outputs[0]
            T_grasps[:, :3, 3] *= 1000.0
            return T_grasps[:self.num_samples], outputs[1][:self.num_samples], (outputs[2] * 1000.0)[:self.num_samples]

        if self.cgn_model is not None and torch is not None:
            try:
                com = np.mean(cloud_k, axis=0)
                pts_m = ((cloud_k - com) / 1000.0).astype(np.float32)
                pcd = torch.tensor(pts_m, dtype=torch.float32, device=self.device)
                batch = torch.zeros(pcd.shape[0], dtype=torch.int64, device=self.device)
                idx = torch.arange(pcd.shape[0], dtype=torch.int64, device=self.device)

                with torch.no_grad():
                    points, pred_grasps, confidence, pred_widths, _, _ = self.cgn_model(
                        pcd[:, 3:], pos=pcd[:, :3], batch=batch, idx=idx
                    )

                conf = torch.sigmoid(confidence).reshape(-1).cpu().numpy()
                T_grasps = torch.flatten(pred_grasps, start_dim=0, end_dim=1).cpu().numpy()
                contact_pts = torch.flatten(points, start_dim=0, end_dim=1).cpu().numpy()
                T_grasps[:, :3, 3] = contact_pts * 1000.0 + com
                raw_w = torch.flatten(pred_widths, start_dim=0, end_dim=1).cpu().numpy() * 1000.0
                widths_mm = np.where(raw_w < 10.0, 40.0, np.clip(raw_w, 20.0, 70.0))

                p_cand = T_grasps[:, :3, 3]
                q1_cand = np.arctan2(p_cand[:, 1], p_cand[:, 0])
                u_rad = np.stack([np.cos(q1_cand), np.sin(q1_cand), np.zeros(len(p_cand))], axis=-1)
                z_cand = T_grasps[:, :3, 2]
                z_rad = np.sum(z_cand * u_rad, axis=-1)
                z_vert = z_cand[:, 2]

                flip_all = (z_vert > 0.0) | ((z_rad < 0.0) & (z_vert >= -0.35))
                T_grasps[flip_all, :, 1] *= -1.0
                T_grasps[flip_all, :, 2] *= -1.0

                z_cand = T_grasps[:, :3, 2]
                z_vert = z_cand[:, 2]
                n_cand = np.stack([-np.sin(q1_cand), np.cos(q1_cand), np.zeros(len(p_cand))], axis=-1)
                dot_n = np.sum(z_cand * n_cand, axis=-1, keepdims=True)
                z_proj = z_cand - dot_n * n_cand
                z_proj_hat = z_proj / (np.linalg.norm(z_proj, axis=-1, keepdims=True) + 1e-8)
                cos_dev = np.clip(np.sum(z_cand * z_proj_hat, axis=-1), -1.0, 1.0)
                s_5dof = conf * (cos_dev ** 4)
                s_5dof = np.where(cos_dev >= np.cos(np.radians(15.0)), s_5dof, s_5dof * 0.001)

                geom = classify_object_geometry(P_obj_base, target_label=target_label, Z_table=Z_table)
                if geom["is_standing_cylinder"]:
                    s_5dof = np.where(z_vert < -0.35, s_5dof * 1e-6, s_5dof)
                elif not geom["is_flat_lying"] and geom["z_span_obj"] >= 90.0:
                    s_5dof = np.where(z_vert < -0.5, s_5dof * 0.01, s_5dof)

                sort_idx = np.argsort(-s_5dof)
                top_T = T_grasps[sort_idx][:self.num_samples]
                top_s = s_5dof[sort_idx][:self.num_samples]
                top_w = widths_mm[sort_idx][:self.num_samples]
                if geom["is_standing_cylinder"] or geom["is_flat_lying"]:
                    T_syn, s_syn, w_syn = self._vectorized_antipodal_synthesis(
                        P_obj_base, self.num_samples, target_label=target_label, Z_table=Z_table
                    )
                    top_T = np.concatenate([top_T, T_syn], axis=0)
                    top_s = np.concatenate([top_s, s_syn], axis=0)
                    top_w = np.concatenate([top_w, w_syn], axis=0)
                return top_T, top_s, top_w
            except Exception as e:
                logger.warning(f"Error during Contact-GraspNet inference: {e}. Falling back to antipodal synthesis.")

        return self._vectorized_antipodal_synthesis(P_obj_base, self.num_samples, target_label=target_label, Z_table=Z_table)

    def _vectorized_antipodal_synthesis(self,
                                        P_obj: np.ndarray,
                                        num_grasps: int,
                                        target_label: str = "bottle",
                                        Z_table: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = P_obj.shape[0]
        com = np.mean(P_obj, axis=0)
        R_obj = math.hypot(com[0], com[1])
        q1_obj = np.arctan2(com[1], com[0])
        theta_asym = float(np.arcsin(np.clip(GRAB_LATERAL_OFFSET_STANDING_MM / max(R_obj, 100.0), -0.85, 0.85)))

        geom = classify_object_geometry(P_obj, target_label=target_label, Z_table=Z_table)
        is_standing_cylinder = geom["is_standing_cylinder"]
        is_flat_lying = geom["is_flat_lying"]
        is_compact = geom["is_compact"]
        v_main = geom["v_main"]
        W_inter = geom["W_inter"]
        tbl_ref = geom["tbl_ref"]

        sample_indices = np.random.choice(N, size=num_grasps, replace=(N < num_grasps))
        pinch_centers = P_obj[sample_indices].copy()
        T_grasps = np.tile(np.eye(4, dtype=np.float64), (num_grasps, 1, 1))

        if is_standing_cylinder:
            z_top = float(np.percentile(P_obj[:, 2], 95))
            z_bot = float(np.min(P_obj[:, 2]))
            h_span = max(10.0, z_top - z_bot)
            waist_z = float(z_bot + 0.48 * h_span)
            min_z = float(tbl_ref + 40.0)
            max_z = float(z_top - max(40.0, 0.40 * h_span))
            pinch_centers[:, 2] = float(np.clip(waist_z, min_z, max(min_z, max_z)))

            pitches = np.linspace(np.radians(0.0), np.radians(-12.0), num_grasps)
            np.random.shuffle(pitches)
            u_rx, u_ry = np.cos(q1_obj), np.sin(q1_obj)
            u_tx, u_ty = -np.sin(q1_obj), np.cos(q1_obj)
            z_approach = np.stack([np.cos(pitches) * u_rx, np.cos(pitches) * u_ry, np.sin(pitches)], axis=-1)
            x_closing = np.tile(np.array([u_tx, u_ty, 0.0]), (num_grasps, 1))
            y_thickness = np.cross(z_approach, x_closing)

        elif is_flat_lying:
            pts_xy = P_obj[:, :2]
            if pts_xy.shape[0] >= 3:
                cov_xy = np.cov((pts_xy - com[:2]).T)
                _, ev_xy = np.linalg.eigh(cov_xy)
                u_maj_xy = ev_xy[:, -1]
            else:
                u_maj_xy = np.array([math.cos(q1_obj), math.sin(q1_obj)], dtype=np.float64)
            u_maj_xy = u_maj_xy / max(1e-6, float(np.linalg.norm(u_maj_xy)))

            s_proj = (pts_xy - com[:2]) @ u_maj_xy
            s_span = float(np.percentile(s_proj, 90) - np.percentile(s_proj, 10))
            half_len = min(40.0, 0.25 * max(20.0, s_span))
            stations = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64) * half_len
            st_offsets = np.resize(stations, num_grasps)
            np.random.shuffle(st_offsets)

            pinch_centers[:, 0] = com[0] + st_offsets * u_maj_xy[0]
            pinch_centers[:, 1] = com[1] + st_offsets * u_maj_xy[1]
            pinch_centers[:, 2] = float(np.clip(np.median(P_obj[:, 2]), tbl_ref + 25.0, tbl_ref + 38.0))

            cos_limit = float(np.clip((R_obj - 245.0) / 149.0, 0.0, 1.0))
            steepest_pitch_rad = -math.acos(cos_limit) if cos_limit > 0.0 else np.radians(-85.0)
            shallowest_pitch_rad = np.radians(-15.0) if R_obj >= 300.0 else np.radians(-30.0)
            pitches = np.linspace(steepest_pitch_rad, shallowest_pitch_rad, num_grasps)
            np.random.shuffle(pitches)

            close_rad_0 = float(np.arctan2(u_maj_xy[1], u_maj_xy[0])) + math.pi / 2.0
            roll_offsets = np.radians([0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0, 90.0])
            roll_jitters = np.resize(roll_offsets, num_grasps)
            np.random.shuffle(roll_jitters)
            close_rads = close_rad_0 + roll_jitters
            x_close_base = np.stack([np.cos(close_rads), np.sin(close_rads), np.zeros(num_grasps)], axis=-1)

            q1_cands = np.arctan2(pinch_centers[:, 1], pinch_centers[:, 0])
            u_rad = np.stack([np.cos(q1_cands), np.sin(q1_cands), np.zeros(num_grasps)], axis=-1)
            z_approach = np.stack([np.cos(pitches) * u_rad[:, 0], np.cos(pitches) * u_rad[:, 1], np.sin(pitches)], axis=-1)
            x_closing = x_close_base - np.sum(z_approach * x_close_base, axis=-1, keepdims=True) * z_approach
            x_closing /= (np.linalg.norm(x_closing, axis=-1, keepdims=True) + 1e-8)
            y_thickness = np.cross(z_approach, x_closing)

        elif is_compact:
            half = num_grasps // 2
            azimuths = np.concatenate([
                np.linspace(q1_obj + 0.50 * theta_asym, q1_obj + 1.10 * theta_asym, half),
                np.linspace(q1_obj - 1.10 * theta_asym, q1_obj - 0.50 * theta_asym, num_grasps - half),
            ])
            np.random.shuffle(azimuths)
            pitches = np.linspace(np.radians(-25.0), np.radians(-60.0), num_grasps)
            np.random.shuffle(pitches)
            z_approach = np.stack([np.cos(pitches) * np.cos(azimuths), np.cos(pitches) * np.sin(azimuths), np.sin(pitches)], axis=-1)
            x_closing = np.stack([-np.sin(azimuths), np.cos(azimuths), np.zeros(num_grasps)], axis=-1)
            y_thickness = np.cross(z_approach, x_closing)

        else:
            z_top, z_bot = float(np.max(P_obj[:, 2])), float(np.min(P_obj[:, 2]))
            h_span = max(10.0, z_top - z_bot)
            pinch_centers[:, 2] = float(np.clip(z_bot + 0.50 * h_span, tbl_ref + 8.0, z_top))
            pitches = np.linspace(np.radians(-30.0), np.radians(-55.0), num_grasps) if R_obj >= 250.0 else np.linspace(np.radians(-88.0), np.radians(-70.0), num_grasps)
            np.random.shuffle(pitches)

            if any(kw in str(target_label).lower() for kw in ["bottle", "can", "flask", "cup", "mug"]) or geom["z_span_obj"] >= 35.0:
                x_close_base = np.array([-np.sin(q1_obj), np.cos(q1_obj), 0.0])
            else:
                close_rad = np.arctan2(v_main[1], v_main[0]) + math.pi / 2.0
                x_close_base = np.array([np.cos(close_rad), np.sin(close_rad), 0.0])

            u_rad = np.array([np.cos(q1_obj), np.sin(q1_obj), 0.0])
            z_approach = np.stack([np.cos(pitches) * u_rad[0], np.cos(pitches) * u_rad[1], np.sin(pitches)], axis=-1)
            x_closing = x_close_base - np.sum(z_approach * x_close_base, axis=-1, keepdims=True) * z_approach
            x_closing /= (np.linalg.norm(x_closing, axis=-1, keepdims=True) + 1e-8)
            y_thickness = np.cross(z_approach, x_closing)

        T_grasps[:, :3, 0] = x_closing
        T_grasps[:, :3, 1] = y_thickness
        T_grasps[:, :3, 2] = z_approach
        T_grasps[:, :3, 3] = pinch_centers

        base_width = float(np.clip(W_inter, 20.0, 60.0))
        widths = np.clip(np.random.normal(loc=base_width, scale=4.0, size=num_grasps), 15.0, 70.0)
        scores = np.clip(np.random.normal(loc=0.88, scale=0.05, size=num_grasps), 0.70, 0.99)
        return T_grasps, scores, widths


class VectorizedSO101GraspSolver:
    """Stage 3: Vectorized Local Asymmetric Gripper Transform & 5-DoF Analytical IK."""

    def __init__(self,
                 table_z_margin_mm: float = TABLETOP_CLEARANCE_GUARD_MM,
                 max_angular_dev_deg: float = 15.0):
        self.table_z_margin_mm = table_z_margin_mm
        self.max_angular_dev_rad = math.radians(max_angular_dev_deg)

    @profile_stage("Stage 3: Local Asymmetric Transform & 5-DoF IK", target_ms=20.0)
    def solve_pipeline(self,
                       T_grasps: np.ndarray,
                       scores: np.ndarray,
                       widths: np.ndarray,
                       P_obj_base: np.ndarray,
                       Z_table: float,
                       q_current: Dict[str, float],
                       target_label: str = "bottle") -> Tuple[int, Dict[str, Any]]:
        N = T_grasps.shape[0]
        T_grasps = T_grasps.copy()
        geom = classify_object_geometry(P_obj_base, target_label=target_label, Z_table=Z_table)
        is_flat_lying = geom["is_flat_lying"]

        if is_flat_lying:
            xy_min = np.min(P_obj_base[:, :2], axis=0)
            xy_max = np.max(P_obj_base[:, :2], axis=0)
            T_grasps[:, 0, 3] = np.clip(T_grasps[:, 0, 3], xy_min[0], xy_max[0])
            T_grasps[:, 1, 3] = np.clip(T_grasps[:, 1, 3], xy_min[1], xy_max[1])
            T_grasps[:, 2, 3] = np.clip(T_grasps[:, 2, 3], Z_table + 25.0, Z_table + 42.0)

        ik_prov, _ = self.project_6dof_to_5dof_and_solve_ik(
            T_grasps, Z_table, widths=widths, is_flat_lying=is_flat_lying
        )
        slice_widths, straddle_ok, delta_lats, T_wrist_targets = self._evaluate_straddle_and_offset(
            T_grasps=T_grasps,
            ik_prov=ik_prov,
            P_obj_base=P_obj_base,
            widths=widths,
            is_flat_lying=is_flat_lying,
        )
        ik_results, valid_mask = self.project_6dof_to_5dof_and_solve_ik(
            T_wrist_targets, Z_table, widths=widths, is_flat_lying=is_flat_lying
        )
        if np.any(valid_mask & straddle_ok):
            valid_mask = valid_mask & straddle_ok
        elif np.any(valid_mask):
            min_w_ok = float(np.min(slice_widths[valid_mask]))
            valid_mask = valid_mask & (slice_widths <= min_w_ok + 8.0)

        best_idx, composite_scores, score_breakdown = self.score_and_select_optimal_grasp(
            ik_results=ik_results,
            T_grasps=T_grasps,
            scores=scores,
            P_obj_base=P_obj_base,
            q_current=q_current,
            valid_mask=valid_mask,
            target_label=target_label,
            Z_table=Z_table,
            slice_widths=slice_widths,
        )

        best_joint_dict = {
            "shoulder_pan.pos":  float(ik_results["pan"][best_idx]),
            "shoulder_lift.pos": float(ik_results["lift"][best_idx]),
            "elbow_flex.pos":    float(ik_results["elbow"][best_idx]),
            "wrist_flex.pos":    float(ik_results["wrist"][best_idx]),
            "wrist_roll.pos":    float(ik_results["roll"][best_idx]),
            "gripper.pos":       float(np.clip(widths[best_idx] * 1.2, 30.0, 95.0)),
        }

        result = {
            "best_index": int(best_idx),
            "target_joints": best_joint_dict,
            "standoff_joints": None,
            "best_grasp_pose": T_grasps[best_idx],
            "best_wrist_pose": T_wrist_targets[best_idx],
            "composite_score": float(composite_scores[best_idx]),
            "score_breakdown": {k: float(v[best_idx]) for k, v in score_breakdown.items()},
            "delta_lat_mm": float(delta_lats[best_idx]),
            "slice_width_mm": float(slice_widths[best_idx]),
            "delta_phi_deg": float(math.degrees(ik_results["delta_phi"][best_idx])),
            "pitch_deg": float(math.degrees(ik_results["theta_pitch"][best_idx])),
            "valid_candidate_count": int(np.sum(valid_mask)),
            "total_candidate_count": N,
        }
        return best_idx, result

    @staticmethod
    def _evaluate_straddle_and_offset(
        T_grasps: np.ndarray,
        ik_prov: Dict[str, np.ndarray],
        P_obj_base: np.ndarray,
        widths: Optional[np.ndarray],
        is_flat_lying: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Measure actual 3D object slice width across open jaws, filter poking slices, and center pocket."""
        N = T_grasps.shape[0]
        q1 = np.radians(-ik_prov["pan"] - PAN_ZERO_OFFSET_DEG)
        p_rad = ik_prov["theta_pitch"]
        u_rad = np.stack([np.cos(q1), np.sin(q1), np.zeros(N)], axis=-1)
        n_plane = np.stack([-np.sin(q1), np.cos(q1), np.zeros(N)], axis=-1)
        z_proj = np.cos(p_rad)[:, None] * u_rad
        z_proj[:, 2] = np.sin(p_rad)
        y_fk = np.cross(n_plane, z_proj)
        d_roll = np.radians(ik_prov["roll"] - HARDWARE_NEUTRAL_ROLL_DEG)

        # True physical direction moving jaw swings open relative to static horn in base frame
        J_mov = np.cos(d_roll)[:, None] * n_plane + np.sin(d_roll)[:, None] * y_fk
        J_mov_xy = J_mov[:, :2]
        j_norm = np.linalg.norm(J_mov_xy, axis=-1, keepdims=True)
        J_mov_xy = np.where(j_norm > 1e-4, J_mov_xy / np.maximum(j_norm, 1e-6), n_plane[:, :2])
        Y_blade_xy = np.stack([-J_mov_xy[:, 1], J_mov_xy[:, 0]], axis=-1)

        w_arr = np.broadcast_to(np.asarray(widths if widths is not None else 40.0, dtype=np.float64), (N,)).copy()
        slice_widths = w_arr.copy()
        slice_mids = np.zeros(N, dtype=np.float64)
        pt_cnt = np.zeros(N, dtype=np.int32)

        M_all = P_obj_base.shape[0]
        if M_all >= 1:
            step = max(1, M_all // 400)
            P_xy = (P_obj_base[::step, :2] if M_all > 400 else P_obj_base[:, :2]).astype(np.float64)
            dx = P_xy[None, :, 0] - T_grasps[:, 0, 3][:, None]
            dy = P_xy[None, :, 1] - T_grasps[:, 1, 3][:, None]
            s_mov = dx * J_mov_xy[:, 0][:, None] + dy * J_mov_xy[:, 1][:, None]
            s_bld = dx * Y_blade_xy[:, 0][:, None] + dy * Y_blade_xy[:, 1][:, None]
            in_corridor = (np.abs(s_bld) <= 24.0) & (np.abs(s_mov) <= 85.0)
            pt_cnt = np.sum(in_corridor, axis=1).astype(np.int32)
            for i in range(N):
                if pt_cnt[i] >= 5:
                    pts_i = s_mov[i, in_corridor[i]]
                    s_lo, s_hi = np.percentile(pts_i, [5.0, 95.0])
                    slice_widths[i] = float(s_hi - s_lo)
                    slice_mids[i] = float(0.5 * (s_lo + s_hi))

        min_req_pts = min(5, max(1, M_all // 2))
        has_pts = (pt_cnt >= min_req_pts) if M_all >= 1 else np.ones(N, dtype=bool)
        straddle_ok = has_pts & (slice_widths <= 68.0) & (np.abs(slice_mids) <= 35.0)

        # Asymmetric pocket centering along +J_mov_xy: keeps stationary horn clear of object surface
        is_steep_or_flat = is_flat_lying | (p_rad <= np.radians(-25.0))
        flat_shift = slice_mids + np.clip(0.5 * slice_widths + 2.0, 15.0, 24.0)
        stand_shift = np.clip(w_arr / 2.0 + 2.0, 15.0, 18.0)
        delta_lats = np.where(is_steep_or_flat, flat_shift, stand_shift)

        T_wrist_targets = T_grasps.copy()
        T_wrist_targets[:, 0, 3] += delta_lats * J_mov_xy[:, 0]
        T_wrist_targets[:, 1, 3] += delta_lats * J_mov_xy[:, 1]
        return slice_widths, straddle_ok, delta_lats, T_wrist_targets

    def apply_local_asymmetric_offset(self,
                                      T_grasps: np.ndarray,
                                      widths: np.ndarray,
                                      Z_table: Optional[float] = None,
                                      is_flat_lying: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = T_grasps.shape[0]
        z_tbl = Z_table if Z_table is not None else -150.0
        theta_pitch = np.arcsin(np.clip(T_grasps[:, 2, 2], -1.0, 1.0))

        w_val = widths if widths is not None else 40.0
        if is_flat_lying:
            delta_lat = np.zeros(N, dtype=np.float64)
        else:
            delta_lat = np.where(theta_pitch > np.radians(-25.0), np.clip(w_val / 2.0 + 2.0, 15.0, 18.0), 0.0)

        pullbacks = np.zeros(N, dtype=np.float64)
        v_stat_1 = np.stack([w_val / 2.0, np.zeros(N), pullbacks, np.ones(N)], axis=-1)
        v_stat_2 = np.stack([-w_val / 2.0, np.zeros(N), pullbacks, np.ones(N)], axis=-1)

        P_stat_base_1 = np.einsum("nij,nj->ni", T_grasps, v_stat_1)[:, :3]
        P_stat_base_2 = np.einsum("nij,nj->ni", T_grasps, v_stat_2)[:, :3]
        clearance_1 = P_stat_base_1[:, 2] - z_tbl
        clearance_2 = P_stat_base_2[:, 2] - z_tbl

        T_asym_1 = np.tile(np.eye(4, dtype=np.float64), (N, 1, 1))
        T_asym_1[:, 0, 3] = delta_lat
        T_asym_1[:, 2, 3] = pullbacks
        T_w_1 = np.matmul(T_grasps, T_asym_1)

        T_asym_2 = np.tile(np.eye(4, dtype=np.float64), (N, 1, 1))
        T_asym_2[:, 0, 0] = -1.0
        T_asym_2[:, 1, 1] = -1.0
        T_asym_2[:, 0, 3] = -delta_lat
        T_asym_2[:, 2, 3] = pullbacks
        T_w_2 = np.matmul(T_grasps, T_asym_2)

        use_hyp2 = (clearance_2 - clearance_1) > 12.0
        chosen_hypotheses = np.where(use_hyp2, 2, 1)
        T_wrist_targets = np.where(use_hyp2[:, None, None], T_w_2, T_w_1)
        return T_wrist_targets, delta_lat, chosen_hypotheses

    def project_6dof_to_5dof_and_solve_ik(self,
                                         T_wrist_targets: np.ndarray,
                                         Z_table: float,
                                         widths: Optional[np.ndarray] = None,
                                         is_flat_lying: bool = False) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        N = T_wrist_targets.shape[0]
        xw, yw, zw = T_wrist_targets[:, 0, 3], T_wrist_targets[:, 1, 3], T_wrist_targets[:, 2, 3]

        q1_rad = np.arctan2(yw, xw)
        pan_deg = -(np.degrees(q1_rad) + PAN_ZERO_OFFSET_DEG)
        u_rad = np.stack([np.cos(q1_rad), np.sin(q1_rad), np.zeros(N)], axis=-1)
        n_plane = np.stack([-np.sin(q1_rad), np.cos(q1_rad), np.zeros(N)], axis=-1)

        z_approach = T_wrist_targets[:, :3, 2]
        z_proj = z_approach - np.sum(z_approach * n_plane, axis=-1, keepdims=True) * n_plane
        z_proj_hat = z_proj / (np.linalg.norm(z_proj, axis=-1, keepdims=True) + 1e-8)
        delta_phi = np.arccos(np.clip(np.sum(z_approach * z_proj_hat, axis=-1), -1.0, 1.0))

        theta_pitch = np.arctan2(z_proj_hat[:, 2], np.sum(z_proj_hat * u_rad, axis=-1))
        rho_tip = np.sqrt(xw**2 + yw**2)

        is_level = np.abs(np.degrees(theta_pitch)) <= 15.0
        droop_comp = np.where(is_level & (rho_tip > 275.0), np.clip(4.0 * (rho_tip - 275.0) / 45.0, 0.0, 5.0), 0.0)
        zw_comp = zw + droop_comp

        rho_pivot = rho_tip - IK_L3 * np.cos(theta_pitch)
        z_pivot = zw_comp - IK_L3 * np.sin(theta_pitch)

        D_max = IK_L1 + IK_L2 - 1.0
        D_min = abs(IK_L1 - IK_L2) + 1.0
        orig_rho_pivot = rho_pivot.copy()
        max_rho = np.sqrt(np.maximum(0.0, (D_max - 2.0)**2 - z_pivot**2))
        reach_valid = orig_rho_pivot <= (max_rho + 2.0)
        rho_pivot = np.minimum(rho_pivot, max_rho)

        D_sq = rho_pivot**2 + z_pivot**2
        D = np.sqrt(D_sq)
        reach_mask = (D >= D_min) & (D <= D_max) & reach_valid

        cos_t2 = np.clip((D_sq - IK_L1**2 - IK_L2**2) / (2.0 * IK_L1 * IK_L2), -1.0, 1.0)
        t2 = -np.arccos(cos_t2)
        t1 = np.arctan2(z_pivot, rho_pivot) - np.arctan2(IK_L2 * np.sin(t2), IK_L1 + IK_L2 * np.cos(t2))

        lift_deg = 90.0 - np.degrees(t1)
        elbow_deg = -np.degrees(t2) - 81.0
        wrist_deg = np.degrees(t1 + t2 - theta_pitch) - 5.0

        x_closing = T_wrist_targets[:, :3, 0]
        y_tool_ref = np.cross(z_proj_hat, n_plane)
        roll_rad = np.arctan2(np.sum(x_closing * y_tool_ref, axis=-1), np.sum(x_closing * n_plane, axis=-1))
        norm_roll_deg = ((-np.degrees(roll_rad) + 90.0) % 180.0) - 90.0
        roll_deg = np.clip(HARDWARE_NEUTRAL_ROLL_DEG + norm_roll_deg, WRIST_ROLL_MIN_DEG, WRIST_ROLL_MAX_DEG)

        y_thickness = T_wrist_targets[:, :3, 1]
        w_val = widths if widths is not None else 40.0
        lowest_finger_z = zw + 15.0 * z_proj_hat[:, 2] - 0.5 * w_val * np.abs(x_closing[:, 2]) - 8.0 * np.abs(y_thickness[:, 2])
        margin = -25.0 if is_flat_lying else self.table_z_margin_mm
        hub_clearance = (zw >= (Z_table + 10.0)) if is_flat_lying else True
        table_clearance_mask = (lowest_finger_z >= (Z_table + margin)) & hub_clearance

        valid_mask = (
            reach_mask
            & table_clearance_mask
            & (pan_deg >= PAN_MIN_DEG) & (pan_deg <= PAN_MAX_DEG)
            & (lift_deg >= LIFT_MIN_DEG) & (lift_deg <= LIFT_MAX_DEG)
            & (elbow_deg >= ELBOW_MIN_DEG) & (elbow_deg <= ELBOW_MAX_DEG)
            & (wrist_deg >= WRIST_FLEX_MIN_DEG) & (wrist_deg <= WRIST_FLEX_MAX_DEG)
            & (roll_deg >= WRIST_ROLL_MIN_DEG) & (roll_deg <= WRIST_ROLL_MAX_DEG)
            & (delta_phi <= self.max_angular_dev_rad)
            & (w_val >= 10.0) & (w_val <= 75.0)
        )

        ik_results = {
            "pan": pan_deg, "lift": lift_deg, "elbow": elbow_deg, "wrist": wrist_deg,
            "roll": roll_deg, "theta_pitch": theta_pitch, "delta_phi": delta_phi,
            "lowest_finger_z": lowest_finger_z, "D_reach": D,
        }
        return ik_results, valid_mask

    def score_and_select_optimal_grasp(self,
                                       ik_results: Dict[str, np.ndarray],
                                       T_grasps: np.ndarray,
                                       scores: np.ndarray,
                                       P_obj_base: np.ndarray,
                                       q_current: Dict[str, float],
                                       valid_mask: np.ndarray,
                                       target_label: str = "bottle",
                                       Z_table: Optional[float] = None,
                                       slice_widths: Optional[np.ndarray] = None) -> Tuple[int, np.ndarray, Dict[str, np.ndarray]]:
        N = T_grasps.shape[0]
        pinch_centers = T_grasps[:, :3, 3]
        geom = classify_object_geometry(P_obj_base, target_label=target_label, Z_table=Z_table)
        com, v_main = geom["com"], geom["v_main"]
        is_standing_cylinder, is_flat_lying, is_compact = geom["is_standing_cylinder"], geom["is_flat_lying"], geom["is_compact"]
        tbl_ref, z_span_obj = geom["tbl_ref"], geom["z_span_obj"]

        h_pts = np.sum((P_obj_base - com) * v_main, axis=-1)
        h_min, h_max = np.min(h_pts), np.max(h_pts)
        total_height = max(1.0, h_max - h_min)

        h_grasps = np.sum((pinch_centers - com) * v_main, axis=-1)
        h_rel = np.clip((h_grasps - h_min) / total_height, 0.0, 1.0)
        dist_from_top_cap_mm = h_max - h_grasps
        theta_pitch_deg = np.degrees(ik_results["theta_pitch"])
        R_obj = math.hypot(com[0], com[1])

        if is_standing_cylinder:
            S_height_com = np.exp(-((h_rel - 0.52) ** 2) / (2.0 * (0.12 ** 2)))
            cap_guard_dist = max(25.0, 0.25 * total_height)
            S_height_com[(dist_from_top_cap_mm < cap_guard_dist) | (h_rel > 0.75)] = -10.0
            S_height_com[pinch_centers[:, 2] < (tbl_ref + 35.0)] = -10.0
            S_height_com[theta_pitch_deg < -25.0] = -10.0
        elif is_flat_lying:
            dist_to_com = np.linalg.norm(pinch_centers - com, axis=-1)
            S_com_xy = np.exp(-(dist_to_com ** 2) / (2.0 * (45.0 ** 2)))
            if slice_widths is not None:
                S_straddle = np.exp(-((np.maximum(0.0, slice_widths - 28.0) / 28.0) ** 2))
                S_height_com = 0.50 * S_com_xy + 0.50 * S_straddle
            else:
                S_height_com = S_com_xy
            if R_obj < 280.0:
                S_height_com[theta_pitch_deg > -35.0] = -1e9
            else:
                S_height_com[theta_pitch_deg > -8.0] = -5.0
        elif is_compact:
            S_height_com = np.exp(-((h_rel - 0.50) ** 2) / (2.0 * (0.12 ** 2)))
            S_height_com[(dist_from_top_cap_mm < 0.05 * total_height) & (theta_pitch_deg > -70.0)] = -0.5
        else:
            if z_span_obj >= 35.0:
                if R_obj < 250.0:
                    target_z = min(float(np.max(P_obj_base[:, 2]) - 15.0), float(np.min(P_obj_base[:, 2]) + 0.82 * total_height))
                    S_height_com = np.exp(-(np.abs(pinch_centers[:, 2] - target_z) ** 2) / (2.0 * (15.0 ** 2)))
                else:
                    z_top, z_bot = float(np.max(P_obj_base[:, 2])), float(np.min(P_obj_base[:, 2]))
                    target_z = float(z_bot + 0.80 * (z_top - z_bot)) if (z_top - z_bot) > 30.0 else float(z_top - 20.0)
                    S_height_com = np.exp(-(np.abs(pinch_centers[:, 2] - target_z) ** 2) / (2.0 * (15.0 ** 2)))
                    S_height_com[theta_pitch_deg < -45.0] = -10.0
            else:
                S_height_com = np.exp(-(np.linalg.norm(pinch_centers - com, axis=-1) ** 2) / (2.0 * (15.0 ** 2)))

        S_projection = np.cos(ik_results["delta_phi"])
        cur_q_arr = np.array([q_current.get(k, 0.0) for k in ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos")])
        cand_q_arr = np.stack([ik_results[k] for k in ("pan", "lift", "elbow", "wrist", "roll")], axis=-1)
        S_dist = np.exp(-np.linalg.norm(cand_q_arr - cur_q_arr[np.newaxis, :], axis=-1) / 40.0)

        q_mins = np.array([PAN_MIN_DEG, LIFT_MIN_DEG, ELBOW_MIN_DEG, WRIST_FLEX_MIN_DEG, WRIST_ROLL_MIN_DEG])
        q_maxs = np.array([PAN_MAX_DEG, LIFT_MAX_DEG, ELBOW_MAX_DEG, WRIST_FLEX_MAX_DEG, WRIST_ROLL_MAX_DEG])
        max_norm_offset = np.max(np.abs(cand_q_arr - 0.5 * (q_mins + q_maxs)) / (0.5 * (q_maxs - q_mins)), axis=-1)
        S_joint = 0.60 * S_dist + 0.40 * np.clip(1.0 - (max_norm_offset ** 2), 0.0, 1.0)

        if is_flat_lying:
            cos_lim = float(np.clip((R_obj - 245.0) / 149.0, 0.0, 1.0))
            best_lying_pitch = max(-62.0, min(-15.0, -math.degrees(math.acos(cos_lim)) if cos_lim > 0.0 else -62.0))
            S_level = np.exp(-((theta_pitch_deg - best_lying_pitch) ** 2) / (2.0 * (18.0 ** 2)))
        elif is_standing_cylinder:
            S_level = np.exp(-((theta_pitch_deg - (-5.0)) ** 2) / (2.0 * (12.0 ** 2)))
        else:
            S_level = np.ones(N, dtype=np.float64) if R_obj < 250.0 else np.exp(-(theta_pitch_deg ** 2) / (2.0 * (8.0 ** 2)))

        composite_score = 0.35 * scores + 0.25 * S_height_com + 0.15 * S_projection + 0.15 * S_joint + 0.10 * S_level
        composite_score[~valid_mask] = -1e9
        if is_standing_cylinder:
            composite_score[theta_pitch_deg < -20.0] = -1e9
        if is_flat_lying and R_obj < 280.0:
            composite_score[theta_pitch_deg > -35.0] = -1e9

        best_idx = int(np.argmax(composite_score))
        breakdown = {
            "score_anygrasp": scores, "score_height_com": S_height_com, "score_projection": S_projection,
            "score_joint": S_joint, "score_level": S_level, "dist_from_top_cap_mm": dist_from_top_cap_mm,
            "height_percent": h_rel * 100.0,
        }
        return best_idx, composite_score, breakdown


class ThreeStageAnyGraspPipeline:
    """Unified Sub-3-Second Zero-Shot 3D Grasp Pipeline Orchestrator."""

    def __init__(self, calib_path: Optional[str] = None, seg_engine_path: Optional[str] = None, grasp_engine_path: Optional[str] = None):
        self.T_cam_wrist = load_hand_eye_calibration(calib_path)
        self.stage1_gate = SemanticConfirmationGate(engine_path=seg_engine_path)
        self.stage2_engine = PretrainedGraspEngine(engine_path=grasp_engine_path)
        self.stage3_solver = VectorizedSO101GraspSolver()
        self.profiler = GLOBAL_PROFILER

    def process_target(self,
                       color_img: np.ndarray,
                       depth_img: np.ndarray,
                       locked_bbox: Tuple[int, int, int, int],
                       intrinsics: Dict[str, float],
                       q_current: Dict[str, float],
                       target_label: str = "bottle",
                       depth_scale: float = 0.001,
                       seg_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        self.profiler.start_run()
        t_total_start = time.perf_counter()

        confirmed, mask, sem_conf, _ = self.stage1_gate.segment_and_confirm(
            color_img=color_img, bbox=locked_bbox, target_label=target_label, precomputed_mask=seg_mask
        )
        if not confirmed or mask is None:
            self.profiler.record("Total Grasp Pipeline", (time.perf_counter() - t_total_start) * 1000.0)
            return {"success": False, "status": "ABORT_SEMANTIC_CONFIRMATION", "semantic_confidence": sem_conf, "latencies_ms": dict(self.profiler.stage_timings)}

        P_obj_base, P_bg_base, Z_table, n_table = self.stage1_gate.deproject_and_fit_table(
            depth_img=depth_img, mask=mask, intrinsics=intrinsics, q_joints=q_current, T_cam_wrist=self.T_cam_wrist, depth_scale=depth_scale
        )
        T_grasps, scores, widths = self.stage2_engine.synthesize_6dof_grasps(
            P_obj_base=P_obj_base, P_bg_base=P_bg_base, target_label=target_label, Z_table=Z_table
        )
        _, solver_result = self.stage3_solver.solve_pipeline(
            T_grasps=T_grasps, scores=scores, widths=widths, P_obj_base=P_obj_base, Z_table=Z_table, q_current=q_current, target_label=target_label
        )

        self.profiler.record("Total Grasp Pipeline", (time.perf_counter() - t_total_start) * 1000.0)
        self.profiler.end_run()

        success = solver_result["valid_candidate_count"] > 0 and solver_result["composite_score"] > -100.0
        return {
            "success": success,
            "status": "SUCCESS" if success else "IK_REJECT_UNREACHABLE",
            "best_joints": solver_result["target_joints"],
            "standoff_joints": solver_result.get("standoff_joints"),
            "best_grasp_pose": solver_result["best_grasp_pose"],
            "best_wrist_pose": solver_result["best_wrist_pose"],
            "composite_score": solver_result["composite_score"],
            "score_breakdown": solver_result["score_breakdown"],
            "Z_table_elevation_mm": Z_table,
            "table_normal": n_table,
            "delta_lat_mm": solver_result["delta_lat_mm"],
            "slice_width_mm": solver_result["slice_width_mm"],
            "delta_phi_deg": solver_result["delta_phi_deg"],
            "pitch_deg": solver_result["pitch_deg"],
            "valid_candidates": solver_result["valid_candidate_count"],
            "total_candidates": solver_result["total_candidate_count"],
            "latencies_ms": dict(self.profiler.stage_timings),
        }


_GLOBAL_PIPELINE_INSTANCE: Optional[ThreeStageAnyGraspPipeline] = None


def get_global_pipeline() -> ThreeStageAnyGraspPipeline:
    global _GLOBAL_PIPELINE_INSTANCE
    if _GLOBAL_PIPELINE_INSTANCE is None:
        _GLOBAL_PIPELINE_INSTANCE = ThreeStageAnyGraspPipeline()
    return _GLOBAL_PIPELINE_INSTANCE


def execute_tier2_anygrasp(robot,
                           cap,
                           locked_bbox: Tuple[int, int, int, int],
                           target_desc: str = "bottle",
                           seg_mask: Optional[np.ndarray] = None) -> Tuple[Optional[Dict[str, float]], Dict[str, Any]]:
    """Run the 3-Stage AnyGrasp Pipeline directly using local get_pos() and D405 stream."""
    pipeline = get_global_pipeline()
    color_img, has_depth, _ = cap.read() if hasattr(cap, "read") else (None, False, None)
    if color_img is None or not has_depth:
        return None, {"success": False, "status": "CAMERA_READ_FAILED"}

    with cap._lock if hasattr(cap, "_lock") else contextlib.nullcontext():
        depth_img = getattr(cap, "_depth_img", None)
        intr = getattr(cap, "_intrinsics", None)
        scale = getattr(cap, "_depth_scale", 0.001)

    if depth_img is None or intr is None:
        return None, {"success": False, "status": "DEPTH_UNAVAILABLE"}

    intrinsics_dict = {
        "fx": float(getattr(intr, "fx", 385.0)),
        "fy": float(getattr(intr, "fy", 385.0)),
        "cx": float(getattr(intr, "ppx", 320.0)),
        "cy": float(getattr(intr, "ppy", 240.0)),
    }
    q_current = get_pos(robot)

    print(f"\n[TIER 2 ANYGRASP] Synthesizing 6-DoF Zero-Shot Grasp for '{target_desc}'...")
    plan = pipeline.process_target(
        color_img=color_img, depth_img=depth_img, locked_bbox=locked_bbox,
        intrinsics=intrinsics_dict, q_current=q_current, target_label=target_desc,
        depth_scale=scale, seg_mask=seg_mask,
    )
    pipeline.profiler.print_summary()

    if plan["success"]:
        best_j = plan["best_joints"]
        print(f"\n>> OPTIMAL 5-DoF GRASP SOLUTION ({plan['valid_candidates']}/{plan['total_candidates']} feasible):")
        print(f"   Pan={best_j['shoulder_pan.pos']:+.1f}° Lift={best_j['shoulder_lift.pos']:+.1f}° "
              f"Elb={best_j['elbow_flex.pos']:+.1f}° Wst={best_j['wrist_flex.pos']:+.1f}° "
              f"Roll={best_j['wrist_roll.pos']:+.1f}° Pitch={plan['pitch_deg']:+.1f}° "
              f"SliceW={plan.get('slice_width_mm', 0.0):.0f}mm Lat={plan['delta_lat_mm']:+.0f}mm")
        return best_j, plan
    print(f"\n[TIER 2 REJECT] {plan['status']}\n")
    return None, plan


# ═══════════════════════════════════════════════════════════════════════════════
# Vision Helpers & Legacy Tier 2 Fallback (Preserved for Option 4 Parity)
# ═══════════════════════════════════════════════════════════════════════════════
def canny_centre(frame: np.ndarray, x1, y1, x2, y2):
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return (x1 + x2) // 2, (y1 + y2) // 2
    edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 40, 120)
    M = cv2.moments(edges)
    if M["m00"] > 0:
        return x1 + int(M["m10"] / M["m00"]), y1 + int(M["m01"] / M["m00"])
    return (x1 + x2) // 2, (y1 + y2) // 2


def size_up_object(frame: Optional[np.ndarray],
                   seg_mask: Optional[np.ndarray],
                   bbox: Tuple[int, int, int, int],
                   depth_mm: float = 280.0,
                   target_desc: str = "bottle",
                   fx: float = 452.5,
                   depth_frame: Optional[np.ndarray] = None,
                   depth_scale: float = 0.001) -> dict:
    x1, y1, x2, y2 = bbox
    w_box, h_box = max(10, x2 - x1), max(10, y2 - y1)
    scale = depth_mm / fx
    default_cx, default_cy = (x1 + x2) // 2, (y1 + y2) // 2
    is_bottle_like = any(w in target_desc.lower() for w in ["bottle", "flask", "can", "cup", "drink", "container", "mug"])

    crop_mask = None
    if seg_mask is not None and np.sum(seg_mask == 255) >= 30:
        crop_mask = seg_mask[y1:y2, x1:x2].copy()
    elif depth_frame is not None and depth_frame.size > 0:
        try:
            depth_crop = depth_frame[y1:y2, x1:x2].astype(np.float32) * depth_scale
            valid_d = depth_crop[(depth_crop > 0.05) & (depth_crop < 1.5)]
            if valid_d.size >= 100:
                table_depth_est = float(np.percentile(valid_d, 85))
                obj_elev = (depth_crop > 0.05) & (depth_crop < table_depth_est - 0.008)
                if np.sum(obj_elev) >= 50:
                    crop_mask = cv2.morphologyEx((obj_elev * 255).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        except Exception:
            crop_mask = None

    if crop_mask is None and frame is not None and frame.size > 0:
        blur = cv2.GaussianBlur(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(blur, 25, 90)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if (float(thresh[0, 0]) + float(thresh[0, -1]) + float(thresh[-1, 0]) + float(thresh[-1, -1])) / 4.0 > 128.0:
            thresh = cv2.bitwise_not(thresh)
        crop_mask = cv2.morphologyEx(cv2.bitwise_or(edges, thresh), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    base_roll = _BASE.get("wrist_roll.pos", 29.27)
    tilt_deg, recommended_roll, recommended_pitch = 0.0, base_roll, PREFERRED_GRAB_PITCH_DEG
    thinnest_width_mm, body_width_mm, grasp_width_mm = 30.0, float(w_box * scale), 30.0
    h_calc = float(np.clip(h_box * scale, 80.0, 280.0))

    if is_bottle_like:
        if h_box >= int(w_box * 1.15):
            opt_x, opt_y, height_pct, recommended_pitch = default_cx, int(y1 + 0.25 * h_box), 75.0, 0.0
        else:
            opt_x, opt_y, height_pct, recommended_pitch = int(x1 + 0.25 * w_box), default_cy, 50.0, -85.0
    else:
        opt_x, opt_y, height_pct = default_cx, y1 + max(5, int(h_box * 0.08)), 90.0

    nz_y, nz_x = np.where(crop_mask > 0) if (crop_mask is not None and crop_mask.size > 0) else ([], [])
    if len(nz_y) >= 35:
        pts_crop = np.column_stack((nz_x, nz_y)).astype(np.float32)
        mean, eigenvectors = cv2.PCACompute(pts_crop, mean=None)
        c_x, c_y = float(mean[0][0]), float(mean[0][1])
        v_maj, v_min = eigenvectors[0], eigenvectors[1]
        if v_maj[1] < 0:
            v_maj, v_min = -v_maj, -v_min

        tilt_deg = math.degrees(math.atan2(v_maj[1], v_maj[0])) - 90.0
        s = (pts_crop[:, 0] - c_x) * v_maj[0] + (pts_crop[:, 1] - c_y) * v_maj[1]
        t = (pts_crop[:, 0] - c_x) * v_min[0] + (pts_crop[:, 1] - c_y) * v_min[1]
        s_min, s_max = float(np.min(s)), float(np.max(s))
        L_px = s_max - s_min
        h_calc = float(np.clip(L_px * scale / max(0.85, abs(math.cos(math.radians(tilt_deg)))), 80.0, 290.0))

        n_bins = 30
        bin_edges = np.linspace(s_min, s_max, n_bins + 1)
        widths_px, mid_ts, bin_centers = [], [], []
        for i in range(n_bins):
            in_b = (s >= bin_edges[i]) & (s < bin_edges[i + 1])
            if np.sum(in_b) >= 3:
                t_b = t[in_b]
                w_fill = float(len(t_b)) / max(1.0, bin_edges[i + 1] - bin_edges[i])
                w_val = min((np.percentile(t_b, 85) - np.percentile(t_b, 15)) / 0.70, w_fill) if (len(t_b) >= 6 and w_fill > 3.0) else ((np.percentile(t_b, 85) - np.percentile(t_b, 15)) / 0.70 if len(t_b) >= 6 else w_fill)
                widths_px.append(float(w_val))
                mid_ts.append(float(np.median(t_b)))
            else:
                widths_px.append(0.0)
                mid_ts.append(0.0)
            bin_centers.append(float((bin_edges[i] + bin_edges[i + 1]) / 2.0))

        raw_mm = np.array(widths_px, dtype=np.float32) * scale
        widths_mm = np.copy(raw_mm)
        for i in range(1, n_bins - 1):
            widths_mm[i] = float(np.median(raw_mm[max(0, i - 1):min(n_bins, i + 2)]))
        valid_ws = [w for w in widths_mm if w > 5.0]
        body_width_mm = float(np.percentile(valid_ws, 80)) if valid_ws else float(w_box * scale)

        if is_bottle_like:
            cands1 = [(widths_mm[i], bin_centers[i], mid_ts[i], i) for i in range(4, 10) if widths_mm[i] >= 12.0]
            cands2 = [(widths_mm[i], bin_centers[i], mid_ts[i], i) for i in range(20, 26) if widths_mm[i] >= 12.0]
            min_w1 = min(c[0] for c in cands1) if cands1 else 999.0
            min_w2 = min(c[0] for c in cands2) if cands2 else 999.0
            med_w1 = float(np.median([c[0] for c in cands1])) if cands1 else body_width_mm
            med_w2 = float(np.median([c[0] for c in cands2])) if cands2 else body_width_mm

            is_upright_posture = (h_box >= int(w_box * 1.15) or abs(tilt_deg) <= 25.0)
            if is_upright_posture:
                cap_is_end1 = True
            elif min_w1 <= 45.0 and min_w2 > 45.0:
                cap_is_end1 = True
            elif min_w2 <= 45.0 and min_w1 > 45.0:
                cap_is_end1 = False
            elif min_w1 <= 45.0 and min_w2 <= 45.0:
                cap_is_end1 = (min_w1 <= min_w2)
            elif abs(med_w1 - med_w2) < 0.15 * max(med_w1, med_w2):
                cap_is_end1 = (y1 + c_y + s_min * v_maj[1]) <= (y1 + c_y + s_max * v_maj[1])
            else:
                cap_is_end1 = (med_w1 <= med_w2)

            recommended_pitch, height_pct = (0.0, 80.0) if is_upright_posture else (-85.0, 50.0)
            if cap_is_end1:
                neck_cands = [(widths_mm[i], bin_centers[i], mid_ts[i]) for i in range(4, 9) if widths_mm[i] >= 16.0]
                if neck_cands:
                    thinnest_width_mm, s_grasp, mid_t_grasp = min(neck_cands, key=lambda x: abs(x[0] - 28.0) if x[0] <= 45.0 else x[0])
                    s_grasp += 0.03 * L_px
                else:
                    thinnest_width_mm, s_grasp, mid_t_grasp = med_w1, s_min + 0.18 * L_px, 0.0
            else:
                neck_cands = [(widths_mm[i], bin_centers[i], mid_ts[i]) for i in range(21, 26) if widths_mm[i] >= 16.0]
                if neck_cands:
                    thinnest_width_mm, s_grasp, mid_t_grasp = min(neck_cands, key=lambda x: abs(x[0] - 28.0) if x[0] <= 45.0 else x[0])
                    s_grasp -= 0.03 * L_px
                else:
                    thinnest_width_mm, s_grasp, mid_t_grasp = med_w2, s_max - 0.18 * L_px, 0.0

            grasp_width_mm = thinnest_width_mm
            opt_x = int(np.clip(x1 + c_x + s_grasp * v_maj[0] + mid_t_grasp * v_min[0], x1 + 2, x2 - 2))
            opt_y = int(np.clip(y1 + c_y + s_grasp * v_maj[1] + mid_t_grasp * v_min[1], y1 + 2, y2 - 2))
        else:
            opt_x, opt_y = int(x1 + c_x), int(y1 + c_y)
            grasp_width_mm = thinnest_width_mm = body_width_mm
            height_pct = 50.0
            recommended_pitch = 0.0 if abs(tilt_deg) <= 25.0 else -85.0

        recommended_roll = base_roll - tilt_deg
        if recommended_roll < 0.0 and (recommended_roll + 180.0) <= 165.0:
            recommended_roll += 180.0
        elif recommended_roll > 165.0 and (recommended_roll - 180.0) >= -10.0:
            recommended_roll -= 180.0
        recommended_roll = float(np.clip(recommended_roll, -170.0, 170.0))

    delta_roll_val = recommended_roll - base_roll
    return {
        "body_width_mm": round(body_width_mm, 1),
        "thinnest_width_mm": round(thinnest_width_mm, 1),
        "grasp_width_mm": round(grasp_width_mm, 1),
        "height_mm": round(h_calc, 1),
        "height_pct": round(height_pct, 1),
        "fits_gripper": (thinnest_width_mm <= GRIPPER_SAFE_CLEARANCE_MM),
        "opt_px": (int(opt_x), int(opt_y)),
        "z_target_est": round(-130.0 + h_calc * (height_pct / 100.0) - 5.0, 1),
        "tilt_deg": round(tilt_deg, 1),
        "recommended_pitch_deg": round(recommended_pitch, 1),
        "recommended_roll_deg": round(recommended_roll, 1),
        "delta_roll_deg": round(delta_roll_val, 1),
    }


def find_optimal_grasp_point(seg_mask: Optional[np.ndarray],
                             bbox: Tuple[int, int, int, int],
                             target_desc: str = "bottle",
                             frame: Optional[np.ndarray] = None,
                             depth_frame: Optional[np.ndarray] = None,
                             depth_scale: float = 0.001) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    try:
        return size_up_object(frame, seg_mask, bbox, 280.0, target_desc, depth_frame=depth_frame, depth_scale=depth_scale)["opt_px"]
    except Exception:
        pass
    if seg_mask is not None and np.sum(seg_mask == 255) >= 30:
        contours, _ = cv2.findContours(seg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            M = cv2.moments(max(contours, key=cv2.contourArea))
            if M["m00"] > 0:
                return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
    if frame is not None:
        return canny_centre(frame, x1, y1, x2, y2)
    return (x1 + x2) // 2, (y1 + y2) // 2


def compute_wrist_basis(pan_deg: float, pitch_deg: float):
    pan, pitch = math.radians(pan_deg), math.radians(pitch_deg)
    X_wrist = np.array([math.cos(pitch) * math.cos(pan), math.cos(pitch) * math.sin(pan), math.sin(pitch)], dtype=np.float64)
    Z_wrist = np.array([-math.sin(pan), math.cos(pan), 0.0], dtype=np.float64)
    Y_wrist = np.cross(Z_wrist, X_wrist)
    return X_wrist, Y_wrist, Z_wrist


def depth_to_arm_target(xyz_cam: Tuple[float, float, float],
                        robot,
                        penetration_mm: Optional[float] = None,
                        verbose: bool = True) -> Optional[Tuple[float, float, float]]:
    x_cam, y_cam, z_cam = xyz_cam
    if z_cam < D405_MIN_RANGE_MM + 10.0:
        if verbose:
            print(f"   ⚠️  Object inside D405 blind zone ({z_cam:.0f} mm) — skipping")
        return None
    pen = penetration_mm if penetration_mm is not None else GRASP_PENETRATION_MM
    approach_z = max(D405_MIN_RANGE_MM, z_cam + pen)
    t_mat = T_CAM_WRIST if T_CAM_WRIST is not None else load_hand_eye_calibration()
    P_wrist = t_mat @ np.array([x_cam, y_cam, approach_z, 1.0])
    P_base = forward_kinematics(get_pos(robot)) @ P_wrist
    return float(P_base[0]), float(P_base[1]), float(P_base[2])


def solve_ik(x_mm: float, y_mm: float, z_mm: float,
             end_pitch_deg: Optional[float] = None,
             current_joints: Optional[dict] = None,
             wrist_roll_deg: float = 29.27) -> Optional[dict]:
    pan_deg = -(math.degrees(math.atan2(y_mm, x_mm)) + PAN_ZERO_OFFSET_DEG)
    if pan_deg < PAN_MIN_DEG or pan_deg > PAN_MAX_DEG:
        return None
    rho = math.sqrt(x_mm**2 + y_mm**2)
    preferred_pitch = float(np.clip(math.degrees(math.atan2(z_mm, rho)), -85.0, -5.0)) if end_pitch_deg is None else end_pitch_deg

    pitch_candidates = [preferred_pitch]
    if end_pitch_deg is not None:
        if abs(preferred_pitch) < 1e-3:
            for offset in [0.0, 2.5, -2.5, 5.0, -5.0]:
                c = round(preferred_pitch + offset, 1)
                if c not in pitch_candidates:
                    pitch_candidates.append(c)
            for dp in range(-10, -90, -5):
                if float(dp) not in pitch_candidates:
                    pitch_candidates.append(float(dp))
        elif preferred_pitch <= -80.0:
            for offset in [0.0, 2.5, -2.5, 5.0, -5.0, 7.5, -7.5]:
                c = round(preferred_pitch + offset, 1)
                if -90.0 <= c <= -70.0 and c not in pitch_candidates:
                    pitch_candidates.append(c)
            for dp in range(-65, 5, 5):
                if float(dp) not in pitch_candidates:
                    pitch_candidates.append(float(dp))
        else:
            for offset in [0.0, 2.5, -2.5, 5.0, -5.0, 7.5, -7.5, 10.0, -10.0, -15.0, 15.0, -20.0, 20.0, -25.0, 25.0, -30.0, -35.0, -40.0, -45.0, -50.0, -55.0, -60.0, -65.0, -70.0, -75.0, -80.0]:
                c = round(preferred_pitch + offset, 1)
                if -90.0 <= c <= 30.0 and c not in pitch_candidates:
                    pitch_candidates.append(c)
    else:
        p = preferred_pitch - 5.0
        while p >= -90.0:
            pitch_candidates.append(p)
            p -= 5.0

    best_solution, best_cost = None, float("inf")
    D_max, D_min = IK_L1 + IK_L2 - 1.0, abs(IK_L1 - IK_L2) + 1.0

    for test_pitch in pitch_candidates:
        pitch_rad = math.radians(test_pitch)
        droop_comp_z = float(np.clip(4.0 * (rho - 275.0) / 45.0, 0.0, 5.0)) if (abs(test_pitch) <= 15.0 and rho > 275.0) else 0.0
        wrist_x = rho - IK_L3 * math.cos(pitch_rad)
        wrist_z = (z_mm + droop_comp_z) - IK_L3 * math.sin(pitch_rad)
        D = math.sqrt(wrist_x**2 + wrist_z**2)
        if D > (D_max - 2.0):
            wrist_x = min(wrist_x, math.sqrt(max(0.0, (D_max - 2.0)**2 - wrist_z**2)))
            D = math.sqrt(wrist_x**2 + wrist_z**2)
        if D > D_max or D < D_min:
            continue

        cos_theta2 = float(np.clip((D**2 - IK_L1**2 - IK_L2**2) / (2.0 * IK_L1 * IK_L2), -1.0, 1.0))
        alpha = math.atan2(wrist_z, wrist_x)
        valid_candidates = []
        for sign in (-1.0, +1.0):
            t2 = sign * math.acos(cos_theta2)
            t1 = alpha - math.atan2(IK_L2 * math.sin(t2), IK_L1 + IK_L2 * math.cos(t2))
            m_lift, m_elbow, m_wrist = 90.0 - math.degrees(t1), -math.degrees(t2) - 81.0, math.degrees(t1 + t2 - pitch_rad) - 5.0
            if not (-90.0 <= m_lift <= 150.0) or not (-120.0 <= m_elbow <= 90.0) or not (-135.0 <= m_wrist <= 135.0):
                continue
            valid_candidates.append({
                "shoulder_pan.pos": pan_deg, "shoulder_lift.pos": m_lift,
                "elbow_flex.pos": m_elbow, "wrist_flex.pos": m_wrist,
                "wrist_roll.pos": wrist_roll_deg, "gripper.pos": 60.0,
            })

        for c in valid_candidates:
            if current_joints is None:
                return c
            fold_pen = 100.0 if c["elbow_flex.pos"] > 20.0 else 0.0
            cost = (
                3.0 * abs(c["shoulder_lift.pos"] - current_joints.get("shoulder_lift.pos", 0.0))
                + 1.5 * abs(c["elbow_flex.pos"] - current_joints.get("elbow_flex.pos", 0.0))
                + 1.0 * abs(c["wrist_flex.pos"] - current_joints.get("wrist_flex.pos", 0.0))
                + fold_pen
            )
            if cost < best_cost:
                best_cost, best_solution = cost, c
        if best_solution is not None:
            return best_solution
    return None


def analyze_3d_orientation(cap, robot, bbox: Tuple[int, int, int, int],
                           seg_mask: Optional[np.ndarray] = None,
                           sizing: Optional[dict] = None) -> dict:
    x1, y1, x2, y2 = bbox
    w_box, h_box = max(10, x2 - x1), max(10, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    base_roll = _BASE.get("wrist_roll.pos", 29.27)
    default_pitch = sizing.get("recommended_pitch_deg", PREFERRED_GRAB_PITCH_DEG) if sizing else PREFERRED_GRAB_PITCH_DEG
    default_roll = sizing.get("recommended_roll_deg", base_roll) if sizing else base_roll
    default_delta = sizing.get("delta_roll_deg", 0.0) if sizing else 0.0

    tilt_deg = sizing.get("tilt_deg", 0.0) if sizing else 0.0
    theta_rad = math.radians(tilt_deg + 90.0)
    ux, uy, L_px = math.cos(theta_rad), math.sin(theta_rad), math.hypot(w_box, h_box) * 0.42

    valid_samples = []
    for f in (-0.35, -0.26, -0.18, -0.09, 0.0, 0.09, 0.18, 0.26, 0.35):
        px = int(np.clip(cx + f * L_px * ux, x1 + 2, x2 - 2))
        py = int(np.clip(cy + f * L_px * uy, y1 + 2, y2 - 2))
        if seg_mask is not None and seg_mask.size > 0 and seg_mask[py, px] == 0:
            y_lo, y_hi = max(0, py - 7), min(seg_mask.shape[0], py + 8)
            x_lo, x_hi = max(0, px - 7), min(seg_mask.shape[1], px + 8)
            my, mx = np.where(seg_mask[y_lo:y_hi, x_lo:x_hi] == 255)
            if len(my) > 0:
                px, py = x_lo + int(mx[len(mx) // 2]), y_lo + int(my[len(my) // 2])
        xyz_c = cap.get_xyz(px, py, search_w=16, search_h=16)
        if xyz_c is not None and 70.0 < xyz_c[2] <= MAX_GRAB_DEPTH_MM:
            pt_b = depth_to_arm_target(xyz_c, robot, penetration_mm=0.0, verbose=False)
            if pt_b is not None:
                valid_samples.append((px, py, xyz_c, pt_b))

    if len(valid_samples) < 2:
        return {
            "is_lying_flat": False, "is_3d_diagonal": False, "is_upright": True,
            "target_pitch_deg": default_pitch, "target_roll_deg": default_roll,
            "delta_roll_deg": default_delta, "midpoint_base": None, "midpoint_cam": None,
            "confidence": "insufficient_3d_samples",
        }

    pts_b = np.array([s[3] for s in valid_samples], dtype=np.float64)
    midpoint_b = np.mean(pts_b, axis=0)
    mid_x_b, mid_y_b = float(midpoint_b[0]), float(midpoint_b[1])
    if len(pts_b) >= 3:
        _, evecs = np.linalg.eigh(np.cov(pts_b - midpoint_b, rowvar=False))
        V = evecs[:, -1]
    else:
        diff = pts_b[-1] - pts_b[0]
        V = diff / max(1e-4, np.linalg.norm(diff))
    if V[2] < -1e-4 or (abs(V[2]) < 0.05 and V[0] < 0):
        V = -V

    h_span = math.hypot(float(np.ptp(pts_b[:, 0])), float(np.ptp(pts_b[:, 1])))
    v_span = float(np.ptp(pts_b[:, 2]))
    elev_deg = math.degrees(math.atan2(abs(V[2]), math.hypot(V[0], V[1])))

    cur_j = get_pos(robot) if robot is not None else None
    wst_cur = cur_j.get("wrist_flex.pos", 32.53) if cur_j else 32.53
    lift_cur = cur_j.get("shoulder_lift.pos", -104.92) if cur_j else -104.92
    is_upright = (v_span >= 100.0 and v_span >= h_span * 1.2 and elev_deg >= 50.0) or (h_box >= int(w_box * 1.5) and abs(tilt_deg) <= 22.0 and (wst_cur < 18.0 or lift_cur > -92.0))
    is_lying_flat = (not is_upright) and ((v_span <= 90.0) or (elev_deg <= 40.0) or (h_span >= v_span * 0.95) or (abs(tilt_deg) >= 40.0) or (w_box >= int(h_box * 1.15)))
    is_3d_diagonal = (not is_upright) and (not is_lying_flat) and (v_span > 90.0 and 40.0 < elev_deg < 65.0)
    if not is_upright and not is_3d_diagonal:
        is_lying_flat = True

    if is_lying_flat:
        r_est = math.hypot(mid_x_b, mid_y_b)
        target_pitch = -68.0 if r_est >= 300.0 else (-72.0 if r_est >= 265.0 else -85.0)
    elif is_3d_diagonal:
        target_pitch = -float(np.clip(90.0 - elev_deg, 45.0, 85.0))
    else:
        target_pitch = 0.0

    if is_upright:
        target_roll = base_roll
    else:
        target_roll = base_roll + float(np.clip(-tilt_deg, -95.0, 95.0))
        if target_roll < 0.0 and (target_roll + 180.0) <= 165.0:
            target_roll += 180.0
        elif target_roll > 165.0 and (target_roll - 180.0) >= -10.0:
            target_roll -= 180.0

    target_px, target_py = sizing["opt_px"] if (is_upright and sizing and "opt_px" in sizing) else (cx, cy)
    xyz_opt = cap.get_xyz(target_px, target_py, search_w=20, search_h=20)
    closest_sample = min(valid_samples, key=lambda s: math.hypot(s[0] - target_px, s[1] - target_py))
    midpoint_cam = xyz_opt if (xyz_opt is not None and 70.0 < xyz_opt[2] <= MAX_GRAB_DEPTH_MM) else closest_sample[2]

    z_15pct = float(np.percentile(pts_b[:, 2], 15)) if len(pts_b) >= 10 else float(np.min(pts_b[:, 2]))
    live_table_z = float(np.clip(z_15pct - 5.0, -208.0, -80.0))

    if is_upright:
        h_bottle = float(np.clip(sizing.get("height_mm", 210.0) if sizing else 210.0, 140.0, 290.0))
        safe_z_b = float(np.clip(max(live_table_z + max(h_bottle - 84.0, 0.50 * h_bottle), live_table_z + 46.0), live_table_z + 40.0, WS_Z_MAX_MM - 20.0))
        midpoint_base = (mid_x_b, mid_y_b, safe_z_b)
    else:
        safe_z_b = float(np.clip(live_table_z + 32.0, -176.0, -50.0))
        midpoint_base = (mid_x_b, mid_y_b, safe_z_b)

    return {
        "is_lying_flat": is_lying_flat, "is_3d_diagonal": is_3d_diagonal, "is_upright": is_upright,
        "target_pitch_deg": round(target_pitch, 1), "target_roll_deg": round(target_roll, 1),
        "delta_roll_deg": round(target_roll - base_roll, 1), "midpoint_base": midpoint_base,
        "midpoint_cam": midpoint_cam, "live_table_z": round(live_table_z, 1), "confidence": "high_3d_span",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Rotation-Invariant YOLO Inference, ObjectTracker & Visual Servoing
# ═══════════════════════════════════════════════════════════════════════════════
class DetectionBox:
    def __init__(self, xyxy, cls_id, conf=0.8):
        self.xyxy = np.array([xyxy], dtype=np.float32)
        self.cls = np.array([cls_id], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)


class DetectionMasks:
    def __init__(self, polygons):
        self.xy = [np.array(p, dtype=np.float32) for p in polygons]


class DetectionResult:
    def __init__(self, boxes, masks=None):
        self.boxes = boxes
        self.masks = masks


def derotate_detections(raw_result, rot_type: str, orig_w: int, orig_h: int) -> DetectionResult:
    if raw_result is None or not hasattr(raw_result, "boxes") or raw_result.boxes is None or len(raw_result.boxes) == 0:
        return DetectionResult([])

    new_boxes, new_masks_xy = [], []
    has_masks = hasattr(raw_result, "masks") and raw_result.masks is not None and hasattr(raw_result.masks, "xy")

    for i, box in enumerate(raw_result.boxes):
        bx1, by1, bx2, by2 = map(float, box.xyxy[0].tolist())
        cls_id = int(box.cls[0].item())
        conf_val = float(box.conf[0].item()) if hasattr(box, "conf") and len(box.conf) > 0 else 0.8
        poly = np.array(raw_result.masks.xy[i], dtype=np.float32) if (has_masks and i < len(raw_result.masks.xy)) else None

        if rot_type == "rot90_cw":
            pts = np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.float32)
            ox, oy = pts[:, 1], (orig_h - 1) - pts[:, 0]
            nx1, ny1, nx2, ny2 = float(np.min(ox)), float(np.min(oy)), float(np.max(ox)), float(np.max(oy))
            if poly is not None and len(poly) > 0:
                new_masks_xy.append(np.column_stack([poly[:, 1], (orig_h - 1) - poly[:, 0]]))
        elif rot_type == "rot180":
            nx1, ny1, nx2, ny2 = float((orig_w - 1) - bx2), float((orig_h - 1) - by2), float((orig_w - 1) - bx1), float((orig_h - 1) - by1)
            if poly is not None and len(poly) > 0:
                new_masks_xy.append(np.column_stack([(orig_w - 1) - poly[:, 0], (orig_h - 1) - poly[:, 1]]))
        elif rot_type == "rot90_ccw":
            pts = np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.float32)
            ox, oy = (orig_w - 1) - pts[:, 1], pts[:, 0]
            nx1, ny1, nx2, ny2 = float(np.min(ox)), float(np.min(oy)), float(np.max(ox)), float(np.max(oy))
            if poly is not None and len(poly) > 0:
                new_masks_xy.append(np.column_stack([(orig_w - 1) - poly[:, 1], poly[:, 0]]))
        elif rot_type in ("rot45", "rot_neg45"):
            angle = 45.0 if rot_type == "rot45" else -45.0
            M_inv = cv2.getRotationMatrix2D((orig_w / 2.0, orig_h / 2.0), -angle, 1.0)
            if poly is not None and len(poly) > 0:
                derot_poly = cv2.transform(poly.reshape(1, -1, 2), M_inv)[0]
                new_masks_xy.append(derot_poly)
                nx1 = float(np.clip(np.min(derot_poly[:, 0]), 0, orig_w - 1))
                ny1 = float(np.clip(np.min(derot_poly[:, 1]), 0, orig_h - 1))
                nx2 = float(np.clip(np.max(derot_poly[:, 0]), 0, orig_w - 1))
                ny2 = float(np.clip(np.max(derot_poly[:, 1]), 0, orig_h - 1))
            else:
                pts = np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.float32)
                orig_pts = cv2.transform(pts.reshape(1, -1, 2), M_inv)[0]
                cx_p, cy_p = float(np.mean(orig_pts[:, 0])), float(np.mean(orig_pts[:, 1]))
                hw_p = 0.78 * 0.5 * float(np.max(orig_pts[:, 0]) - np.min(orig_pts[:, 0]))
                hh_p = 0.78 * 0.5 * float(np.max(orig_pts[:, 1]) - np.min(orig_pts[:, 1]))
                nx1, ny1 = float(np.clip(cx_p - hw_p, 0, orig_w - 1)), float(np.clip(cy_p - hh_p, 0, orig_h - 1))
                nx2, ny2 = float(np.clip(cx_p + hw_p, 0, orig_w - 1)), float(np.clip(cy_p + hh_p, 0, orig_h - 1))
        else:
            nx1, ny1, nx2, ny2 = bx1, by1, bx2, by2
            if poly is not None:
                new_masks_xy.append(poly)
        new_boxes.append(DetectionBox([nx1, ny1, nx2, ny2], cls_id, conf_val))

    return DetectionResult(new_boxes, DetectionMasks(new_masks_xy) if has_masks and len(new_masks_xy) > 0 else None)


_ROT_CYCLE_IDX = 0


_GAMMA_LUT_14 = np.array([min(255, int(((i / 255.0) ** (1.0 / 1.45)) * 255.0)) for i in range(256)], dtype=np.uint8)


def _enhance_low_light(frame: np.ndarray) -> np.ndarray:
    """Brighten dim indoor D405 frames via gamma lift + LAB CLAHE (35th pct resists bright borders)."""
    if float(np.percentile(frame, 35)) >= 115.0:
        return frame
    lifted = cv2.LUT(frame, _GAMMA_LUT_14)
    lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def detect_with_rotation(model, frame: np.ndarray, conf: float = 0.20, iou: float = 0.45,
                         target_class_ids=None, cycle_one_rotation: bool = False,
                         merge_rotated: bool = False):
    global _ROT_CYCLE_IDX
    if model is None or frame is None or frame.size == 0:
        return [DetectionResult([])]

    proc_frame = _enhance_low_light(frame)
    ctx = torch.inference_mode() if torch is not None else contextlib.nullcontext()
    with ctx:
        results = model(proc_frame, verbose=False, conf=conf, iou=iou, agnostic_nms=True)

    upright_boxes = []
    if results is not None and len(results) > 0 and results[0].boxes is not None:
        upright_boxes = list(results[0].boxes)
    upright_target_count = sum(
        1 for b in upright_boxes
        if target_class_ids is None or int(b.cls[0].item()) in target_class_ids
    )
    has_upright_hit = upright_target_count > 0
    if has_upright_hit and not merge_rotated:
        return results
    if merge_rotated and upright_target_count >= 2:
        return results

    orig_h, orig_w = proc_frame.shape[:2]
    rotations = [
        ("rot90_cw", lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)),
        ("rot90_ccw", lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ("rot180", lambda img: cv2.rotate(img, cv2.ROTATE_180)),
        ("rot45", lambda img: cv2.warpAffine(img, cv2.getRotationMatrix2D((orig_w / 2.0, orig_h / 2.0), 45.0, 1.0), (orig_w, orig_h))),
        ("rot_neg45", lambda img: cv2.warpAffine(img, cv2.getRotationMatrix2D((orig_w / 2.0, orig_h / 2.0), -45.0, 1.0), (orig_w, orig_h))),
    ]
    if merge_rotated and upright_target_count <= 1:
        # Probe horizontal and +/-45-deg diagonal orientations together so a single upright
        # object never prevents finding an adjacent lying/crushed object before Tier 3 runs.
        to_try = [rotations[0], rotations[3], rotations[4]]
    elif cycle_one_rotation:
        to_try = [rotations[_ROT_CYCLE_IDX % len(rotations)]]
        _ROT_CYCLE_IDX += 1
    else:
        to_try = rotations

    combined_boxes = list(upright_boxes)
    known_xyxy = [tuple(map(float, b.xyxy[0].tolist())) for b in upright_boxes]
    found_any_rot = False
    for rot_name, rot_fn in to_try:
        with ctx:
            res_rot = model(rot_fn(proc_frame), verbose=False, conf=conf, iou=iou, agnostic_nms=True)
        if res_rot and len(res_rot) > 0 and res_rot[0].boxes is not None and len(res_rot[0].boxes) > 0:
            if target_class_ids is None or any(int(b.cls[0].item()) in target_class_ids for b in res_rot[0].boxes):
                derot = derotate_detections(res_rot[0], rot_name, orig_w, orig_h)
                if not merge_rotated and not has_upright_hit:
                    return [derot]
                found_any_rot = True
                for rb in derot.boxes:
                    rc = int(rb.cls[0].item())
                    if target_class_ids is not None and rc not in target_class_ids:
                        continue
                    rbox = tuple(map(float, rb.xyxy[0].tolist()))
                    if all(compute_iou(rbox, kbox) < 0.30 for kbox in known_xyxy):
                        combined_boxes.append(rb)
                        known_xyxy.append(rbox)
    if found_any_rot or combined_boxes:
        return [DetectionResult(combined_boxes)] if combined_boxes else results
    return results


def _detect_with_rotation_merged(model, frame: np.ndarray, conf: float = 0.20, iou: float = 0.45,
                                 target_class_ids=None, cycle_one_rotation: bool = True):
    return detect_with_rotation(
        model, frame, conf=conf, iou=iou, target_class_ids=target_class_ids,
        cycle_one_rotation=cycle_one_rotation, merge_rotated=True,
    )


def merge_nearby_boxes(boxes: List[Tuple[int, int, int, int]], gap_px: int = 18) -> List[Tuple[int, int, int, int]]:
    """Merge fragmented/overlapping parts of the same object; never merge two distinct full objects side-by-side."""
    if len(boxes) <= 1:
        return boxes
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            ax1, ay1, ax2, ay2 = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2 = merged[j]
                aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
                bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                area_a, area_b = aw * ah, bw * bh
                ix = max(0, min(ax2, bx2) - max(ax1, bx1))
                iy = max(0, min(ay2, by2) - max(ay1, by1))
                inter = ix * iy
                iou = inter / float(max(1, area_a + area_b - inter))
                contain = inter / float(max(1, min(area_a, area_b)))
                small_frag = min(area_a, area_b) < 0.55 * max(area_a, area_b)
                vert_gap = max(0, max(ay1, by1) - min(ay2, by2))
                horiz_gap = max(0, max(ax1, bx1) - min(ax2, bx2))
                x_ov_frac = ix / float(max(1, min(aw, bw)))
                y_ov_frac = iy / float(max(1, min(ah, bh)))
                should_merge = (
                    (iou >= 0.15)
                    or (contain >= 0.40)
                    or (small_frag and x_ov_frac >= 0.55 and vert_gap <= gap_px)
                    or (small_frag and y_ov_frac >= 0.55 and horiz_gap <= gap_px)
                )
                if should_merge:
                    ax1, ay1 = min(ax1, bx1), min(ay1, by1)
                    ax2, ay2 = max(ax2, bx2), max(ay2, by2)
                    used[j] = True
                    changed = True
            out.append((ax1, ay1, ax2, ay2))
        merged = out
    return merged


def compute_iou(boxA, boxB) -> float:
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0.0, float(xB - xA)) * max(0.0, float(yB - yA))
    areaA = max(1.0, float((boxA[2] - boxA[0]) * (boxA[3] - boxA[1])))
    areaB = max(1.0, float((boxB[2] - boxB[0]) * (boxB[3] - boxB[1])))
    return inter / float(areaA + areaB - inter)


class ObjectTracker:
    def __init__(self, ema_alpha: float = 0.50, max_memory_frames: int = 10):
        self.smooth_box = None
        self.smooth_center = None
        self.last_box = None
        self.last_center = None
        self.last_area = None
        self.last_mask_polygon = None
        self.target_centroid_base = None
        self.target_half_extents = (45.0, 45.0, 75.0)
        self.locked = False
        self.lost_frames = 0
        self.ema_alpha = ema_alpha
        self.max_memory_frames = max_memory_frames
        self.confirmed_frames = 0

    def lock_on(self, frame, x1, y1, x2, y2,
                centroid_base_mm: Optional[Tuple[float, float, float]] = None,
                extent_mm: Optional[Tuple[float, float, float]] = None):
        fh, fw = frame.shape[:2]
        self.smooth_box = [float(x1), float(y1), float(x2), float(y2)]
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        self.smooth_center = (cx, cy)
        self.last_box = (int(x1), int(y1), int(x2), int(y2))
        self.last_center = (cx, cy)
        self.last_area = ((x2 - x1) / fw) * ((y2 - y1) / fh)
        self.last_mask_polygon = None
        self.target_centroid_base = tuple(float(v) for v in centroid_base_mm) if centroid_base_mm is not None else None
        if extent_mm is not None:
            self.target_half_extents = (
                min(60.0, max(25.0, 0.55 * float(extent_mm[0]))),
                min(60.0, max(25.0, 0.55 * float(extent_mm[1]))),
                min(85.0, max(30.0, 0.60 * float(extent_mm[2]))),
            )
        else:
            self.target_half_extents = (45.0, 45.0, 75.0)
        self.locked = True
        self.lost_frames = 0
        self.confirmed_frames = 1
        print(f"   🔒 Tracker locked on target: box=({x1},{y1},{x2},{y2}) stable_center={self.smooth_center}")

    def detect(self, frame, yolo_results, model_class_id, cap=None, robot=None):
        fh, fw = frame.shape[:2]
        raw_rects = []
        raw_polys = []
        if yolo_results is not None and len(yolo_results) > 0 and yolo_results[0].boxes is not None:
            has_masks = hasattr(yolo_results[0], "masks") and yolo_results[0].masks is not None and hasattr(yolo_results[0].masks, "xy")
            for box_idx, box in enumerate(yolo_results[0].boxes):
                cls_id = int(box.cls[0].item())
                if isinstance(model_class_id, (list, tuple, set)):
                    if cls_id not in model_class_id:
                        continue
                elif cls_id != model_class_id:
                    continue

                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                bx1, by1, bx2, by2 = max(0, bx1), max(0, by1), min(fw, bx2), min(fh, by2)
                raw_rects.append((bx1, by1, bx2, by2))
                poly = yolo_results[0].masks.xy[box_idx] if (has_masks and box_idx < len(yolo_results[0].masks.xy)) else None
                raw_polys.append(poly)

        # Merge fragmented/overlapping sub-detections of the same instance; keep neighboring objects separate
        merged_rects = merge_nearby_boxes(raw_rects, gap_px=18)
        valid_candidates = []
        for bx1, by1, bx2, by2 in merged_rects:
            cand_box = [float(bx1), float(by1), float(bx2), float(by2)]
            cand_cx, cand_cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            cand_area = ((bx2 - bx1) / fw) * ((by2 - by1) / fh)
            poly = None
            if len(raw_rects) == 1:
                poly = raw_polys[0]
            else:
                for (rx1, ry1, rx2, ry2), rp in zip(raw_rects, raw_polys):
                    if rp is not None and rx1 >= bx1 and ry1 >= by1 and rx2 <= bx2 and ry2 <= by2:
                        r_area = (rx2 - rx1) * (ry2 - ry1)
                        m_area = max(1, (bx2 - bx1) * (by2 - by1))
                        if r_area >= 0.40 * m_area:
                            poly = rp
                            break

            # Strict 3D centroid proximity guard against jumping onto adjacent distractors in multi-object scenes
            dist_3d_ok = True
            dist_3d_bonus = 0.0
            if self.target_centroid_base is not None and cap is not None and robot is not None:
                c_xyz = cap.get_xyz(int(cand_cx), int(cand_cy), search_w=max(10, (bx2 - bx1) // 3), search_h=max(10, (by2 - by1) // 3))
                if c_xyz is not None:
                    c_base = depth_to_arm_target(c_xyz, robot, penetration_mm=0.0, verbose=False)
                    if c_base is not None:
                        d3 = math.sqrt(
                            (c_base[0] - self.target_centroid_base[0]) ** 2
                            + (c_base[1] - self.target_centroid_base[1]) ** 2
                            + (c_base[2] - self.target_centroid_base[2]) ** 2
                        )
                        hx, hy, hz = self.target_half_extents
                        norm_d2 = (
                            ((c_base[0] - self.target_centroid_base[0]) / max(15.0, hx)) ** 2
                            + ((c_base[1] - self.target_centroid_base[1]) / max(15.0, hy)) ** 2
                            + ((c_base[2] - self.target_centroid_base[2]) / max(20.0, hz)) ** 2
                        )
                        if d3 > 65.0 or norm_d2 > 1.35:
                            dist_3d_ok = False
                        else:
                            dist_3d_bonus = 0.25 * max(0.0, 1.0 - (d3 / 65.0))

            if not dist_3d_ok:
                continue

            if self.smooth_box is not None:
                iou = compute_iou(self.smooth_box, cand_box)
                dist = math.hypot(cand_cx - (self.smooth_box[0] + self.smooth_box[2]) / 2.0, cand_cy - (self.smooth_box[1] + self.smooth_box[3]) / 2.0)
                if iou >= 0.20 or dist < 75.0:
                    score = iou * 0.70 + max(0.0, 1.0 - (dist / float(fw))) * 0.20 + dist_3d_bonus
                    valid_candidates.append((score, cand_box, cand_area, poly))
            else:
                valid_candidates.append((1.0, cand_box, cand_area, poly))

        if valid_candidates:
            valid_candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_box, best_area, best_poly = valid_candidates[0]
            if best_poly is not None:
                self.last_mask_polygon = best_poly
            if self.smooth_box is not None:
                a = self.ema_alpha
                self.smooth_box = [a * best_box[k] + (1.0 - a) * self.smooth_box[k] for k in range(4)]
            else:
                self.smooth_box = list(best_box)
            cx, cy = int((self.smooth_box[0] + self.smooth_box[2]) / 2.0), int((self.smooth_box[1] + self.smooth_box[3]) / 2.0)
            self.smooth_center = (cx, cy)
            self.last_box = tuple(int(round(v)) for v in self.smooth_box)
            self.last_center = (cx, cy)
            self.last_area = best_area
            self.lost_frames = 0
            self.confirmed_frames += 1
            return True, self.smooth_center, self.last_area, "yolo"

        if self.locked and self.smooth_box is not None and self.lost_frames < self.max_memory_frames:
            self.lost_frames += 1
            cx, cy = int((self.smooth_box[0] + self.smooth_box[2]) / 2.0), int((self.smooth_box[1] + self.smooth_box[3]) / 2.0)
            self.smooth_center = self.last_center = (cx, cy)
            return True, self.smooth_center, self.last_area, "hold"

        self.lost_frames += 1
        return False, self.smooth_center, self.last_area, "lost"


_CASCADE_PALETTE = [(0, 220, 0), (255, 180, 0), (0, 220, 255), (255, 80, 220), (80, 180, 255)]


def _draw_candidate_overlays(
    frame_bgr: np.ndarray,
    candidates: List[Any],
    winner_id: Optional[int] = None,
    tier3_scores: Optional[Dict[int, float]] = None,
    cached_ids: Optional[set] = None,
    banner_text: str = "",
) -> np.ndarray:
    """Render translucent masks (alpha=0.35), contours, bboxes, and Tier 3 scores onto frame_bgr."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    cached_set = cached_ids or set()
    scores_map = tier3_scores or {}

    for c in candidates:
        bx1, by1, bx2, by2 = c.bbox
        is_cached = c.candidate_id in cached_set
        is_winner = (winner_id is not None and c.candidate_id == winner_id)
        col_bgr = (0, 128, 255) if is_cached else ((0, 255, 80) if is_winner else _CASCADE_PALETTE[c.candidate_id % len(_CASCADE_PALETTE)])
        if c.mask is not None and c.mask.shape[:2] == (h, w):
            rx1, ry1 = max(0, bx1), max(0, by1)
            rx2, ry2 = min(w, bx2), min(h, by2)
            if rx2 > rx1 and ry2 > ry1:
                m_roi = c.mask[ry1:ry2, rx1:rx2]
                m_bool = m_roi > 0
                if np.any(m_bool):
                    vis_roi = vis[ry1:ry2, rx1:rx2]
                    overlay = np.full_like(vis_roi, col_bgr, dtype=np.uint8)
                    blended = cv2.addWeighted(vis_roi, 0.65, overlay, 0.35, 0.0)
                    vis_roi[m_bool] = blended[m_bool]
                    cnts, _ = cv2.findContours(m_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis_roi, cnts, -1, col_bgr, 3 if is_winner else 2)
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), col_bgr, 3 if is_winner else 2)
        if is_cached:
            lbl = f"#{c.candidate_id} CACHED"
        else:
            lbl = f"#{c.candidate_id} {c.raw_class} {c.confidence:.2f} [{c.mask_source}]"
            if c.candidate_id in scores_map:
                lbl += f" lo={scores_map[c.candidate_id]:+.2f}"
            if is_winner:
                lbl = "WINNER " + lbl
        cv2.putText(vis, lbl, (bx1, max(18, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col_bgr, 2)

    if banner_text:
        cv2.putText(vis, banner_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)
    return vis


def align_arm(robot, cap: RealSenseStream, model, tracker: ObjectTracker,
              max_frames: Optional[int] = None,
              target_class_ids: Optional[List[int]] = None,
              overlay_mask: Optional[np.ndarray] = None,
              overlay_label: str = "",
              conf_thresh: Optional[float] = None) -> Tuple[bool, Optional[Tuple[int, int]]]:
    centred_streak, lost_streak = 0, 0
    last_obj_pixel = None
    effective_max = max_frames if max_frames is not None else ALIGN_MAX_FRAMES
    align_conf = float(conf_thresh) if conf_thresh is not None else max(0.09, YOLO_CONF * 0.65)
    cls_ids = target_class_ids if target_class_ids is not None else TARGET_CLASS_IDS

    initial_pos = get_pos(robot)
    start_pan = initial_pos.get("shoulder_pan.pos", 0.0)
    start_lift = initial_pos.get("shoulder_lift.pos", 0.0)
    start_elb = initial_pos.get("elbow_flex.pos", 0.0)
    start_wst = initial_pos.get("wrist_flex.pos", 0.0)
    start_grp = initial_pos.get("gripper.pos", 60.0)

    for frame_idx in range(effective_max):
        color, _, _ = cap.read(wait_new=True, timeout=0.05)
        h, w = color.shape[:2]
        frame_cx, frame_cy = (w // 2) + ALIGN_PAN_OFFSET, h // 2

        results = detect_with_rotation(model, color, conf=align_conf, iou=0.45, target_class_ids=cls_ids, cycle_one_rotation=True)
        has_hit = (
            results is not None and len(results) > 0 and results[0].boxes is not None
            and any(int(b.cls[0].item()) in cls_ids for b in results[0].boxes)
        )
        if not has_hit:
            results = detect_with_rotation(model, color, conf=align_conf, iou=0.45, target_class_ids=cls_ids, cycle_one_rotation=False)
        found, center, _, src = tracker.detect(color, results, cls_ids, cap=cap, robot=robot)

        # If full-frame detection missed the locked target (e.g. only saw an adjacent distractor),
        # crop a generous ROI around tracker.last_box so the target has higher resolution & distractors are excluded.
        if (not found or src == "hold") and tracker.last_box is not None:
            lbx1, lby1, lbx2, lby2 = tracker.last_box
            pad_px = 90
            rx1, ry1 = max(0, lbx1 - pad_px), max(0, lby1 - pad_px)
            rx2, ry2 = min(w, lbx2 + pad_px), min(h, lby2 + pad_px)
            if (rx2 - rx1) >= 24 and (ry2 - ry1) >= 24:
                roi_img = color[ry1:ry2, rx1:rx2]
                roi_conf = min(align_conf, max(0.04, align_conf * 0.75))
                roi_res = detect_with_rotation(model, roi_img, conf=roi_conf, iou=0.45, target_class_ids=cls_ids, cycle_one_rotation=False)
                mapped_boxes = []
                if roi_res and len(roi_res) > 0 and roi_res[0].boxes is not None:
                    for b in roi_res[0].boxes:
                        bx1, by1, bx2, by2 = map(float, b.xyxy[0].tolist())
                        mapped_boxes.append(
                            DetectionBox(
                                [bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1],
                                int(b.cls[0].item()),
                                float(b.conf[0].item()) if getattr(b, "conf", None) is not None else roi_conf,
                            )
                        )
                if mapped_boxes:
                    f_roi, c_roi, _, s_roi = tracker.detect(color, [DetectionResult(mapped_boxes)], cls_ids, cap=cap, robot=robot)
                    if f_roi and s_roi == "yolo":
                        found, center, src = f_roi, c_roi, s_roi

        display = color.copy()
        if overlay_mask is not None and overlay_mask.shape[:2] == (h, w):
            draw_m = overlay_mask
            if found and src == "yolo" and tracker.last_box is not None and _CASCADE_AVAILABLE:
                # Re-segment live inside tracker.last_box so the overlay mask stays locked onto
                # the actual object pixels as the wrist moves (never lags as a static bitmap).
                d_live_al, ds_live_al = cap.get_raw_depth()
                lbx1, lby1, lbx2, lby2 = tracker.last_box
                lbx1, lby1 = max(0, lbx1), max(0, lby1)
                lbx2, lby2 = min(w, lbx2), min(h, lby2)
                if (lbx2 - lbx1) >= 12 and (lby2 - lby1) >= 12:
                    live_m, _, _ = extract_hybrid_mask(
                        rgb_bgr=color,
                        depth_raw=d_live_al,
                        depth_scale=ds_live_al,
                        bbox=(lbx1, lby1, lbx2, lby2),
                        height_thresh_mm=8.0,
                        mask_backend="hybrid",
                    )
                    if np.any(live_m > 0):
                        draw_m = live_m
                        overlay_mask = live_m
            nz_y, nz_x = np.where(draw_m > 0)
            if len(nz_y) > 0:
                my1, my2 = int(np.min(nz_y)), int(np.max(nz_y)) + 1
                mx1, mx2 = int(np.min(nz_x)), int(np.max(nz_x)) + 1
                d_roi = display[my1:my2, mx1:mx2]
                m_roi_b = draw_m[my1:my2, mx1:mx2] > 0
                ov_roi = np.full_like(d_roi, (0, 255, 80), dtype=np.uint8)
                d_roi[m_roi_b] = cv2.addWeighted(d_roi, 0.65, ov_roi, 0.35, 0.0)[m_roi_b]
                cnts_a, _ = cv2.findContours(draw_m[my1:my2, mx1:mx2], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(d_roi, cnts_a, -1, (0, 255, 80), 2)
        if overlay_label:
            cv2.putText(display, overlay_label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 80), 2)
        cv2.line(display, (frame_cx - 20, frame_cy), (frame_cx + 20, frame_cy), (0, 0, 255), 1)
        cv2.line(display, (frame_cx, frame_cy - 20), (frame_cx, frame_cy + 20), (0, 0, 255), 1)
        cv2.circle(display, (frame_cx, frame_cy), 6, (0, 0, 255), -1)

        if not found:
            lost_streak += 1
            cv2.putText(display, f"ALIGNING - lost ({lost_streak}/{ALIGN_LOST_GRACE})", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)
            _show_frame("Picker Vision", display)
            if lost_streak >= ALIGN_LOST_GRACE:
                if last_obj_pixel is not None and abs(last_obj_pixel[0] - frame_cx) <= 100 and abs(last_obj_pixel[1] - frame_cy) <= 115:
                    print(f"   ✅ Keeping locked target inside D405 FOV at {last_obj_pixel} after {frame_idx + 1} frames")
                    return True, last_obj_pixel
                print(f"   ❌ Lost too long ({frame_idx + 1} frames) — restarting search")
                return False, None
            time.sleep(0.03)
            continue

        lost_streak = 0
        obj_px, obj_py = center
        last_obj_pixel = (obj_px, obj_py)
        pan_err, lift_err = obj_px - frame_cx, obj_py - frame_cy

        # Never blindly slew the arm on stale 'hold' predictions (prevents pushing target off-frame)
        if src == "hold":
            centred_streak = 0
            cv2.putText(display, f"ALIGNING - holding target", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
            cv2.circle(display, (obj_px, obj_py), 7, (0, 255, 255), -1)
            _show_frame("Picker Vision", display)
            time.sleep(0.025)
            continue

        decay = float(np.clip(math.hypot(pan_err, lift_err) / 30.0, 0.35, 1.0))

        pan_cmd = float(np.clip(pan_err * ALIGN_PAN_K * decay, -ALIGN_MAX_PAN_DEG, ALIGN_MAX_PAN_DEG))
        wrist_cmd = float(np.clip(lift_err * ALIGN_WRIST_K * decay, -ALIGN_MAX_WRIST_DEG, ALIGN_MAX_WRIST_DEG))
        lift_cmd = float(np.clip(-lift_err * ALIGN_LIFT_K * decay, -ALIGN_MAX_LIFT_DEG, ALIGN_MAX_LIFT_DEG))

        cur = get_pos(robot)
        next_pan = float(np.clip(cur.get("shoulder_pan.pos", start_pan) + pan_cmd, PAN_MIN_DEG, PAN_MAX_DEG))
        next_wst = float(np.clip(cur.get("wrist_flex.pos", start_wst) + wrist_cmd, -35.0, 55.0))
        next_lift = float(np.clip(cur.get("shoulder_lift.pos", start_lift) + lift_cmd, start_lift - 5.0, start_lift + 22.0))

        centred = abs(pan_err) < ALIGN_THRESHOLD and abs(lift_err) < ALIGN_THRESHOLD
        if centred:
            centred_streak += 1
            if centred_streak >= ALIGN_CENTRED_NEED:
                print(f"   ✅ Aligned in {frame_idx + 1} frames (pan={pan_err:+d}px, lift={lift_err:+d}px)")
                return True, last_obj_pixel
        else:
            centred_streak = 0

        robot.send_action({
            "shoulder_pan.pos": next_pan,
            "shoulder_lift.pos": next_lift,
            "elbow_flex.pos": start_elb,
            "wrist_flex.pos": next_wst,
            "gripper.pos": start_grp,
        })

        cv2.circle(display, (obj_px, obj_py), 7, (0, 255, 0), -1)
        cv2.line(display, (frame_cx, frame_cy), (obj_px, obj_py), (0, 255, 255), 1)
        _show_frame("Picker Vision", display)

    if last_obj_pixel is not None:
        return True, last_obj_pixel
    return False, None


# ═══════════════════════════════════════════════════════════════════════════════
# Self-Test & Synthetic Benchmark Suite
# ═══════════════════════════════════════════════════════════════════════════════
def generate_synthetic_scene(scenario: str = "standing") -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int], Dict[str, float]]:
    H, W = 480, 640
    color = np.zeros((H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 230.0, dtype=np.float32)
    intrinsics = {"fx": 385.0, "fy": 385.0, "cx": 320.0, "cy": 240.0}

    if scenario == "standing":
        x1, y1, x2, y2 = 270, 80, 370, 360
        color[y1:y2, x1:x2], depth[y1:y2, x1:x2] = [40, 200, 40], 170.0
    elif scenario == "tilted":
        x1, y1, x2, y2 = 240, 120, 400, 320
        color[y1:y2, x1:x2] = [200, 40, 40]
        for y in range(y1, y2):
            for x in range(x1, x2):
                if abs((x - 240) - (y - 120)) < 35:
                    depth[y, x] = 175.0 + (x - 240) * 0.15
    elif scenario == "flat":
        x1, y1, x2, y2 = 220, 240, 420, 320
        color[y1:y2, x1:x2], depth[y1:y2, x1:x2] = [40, 40, 200], 190.0
    elif scenario == "ball":
        x1, y1, x2, y2 = 280, 180, 360, 260
        color[y1:y2, x1:x2] = [30, 220, 220]
        cy, cx, r_max = (y1 + y2) // 2, (x1 + x2) // 2, 38.0
        for y in range(y1, y2):
            for x in range(x1, x2):
                r = math.hypot(x - cx, y - cy)
                if r <= r_max:
                    depth[y, x] = 180.0 - math.sqrt(max(0.0, r_max**2 - r**2)) * 0.4
    else:
        x1, y1, x2, y2 = 270, 150, 370, 280
        color[y1:y2, x1:x2], depth[y1:y2, x1:x2] = [180, 50, 180], 175.0
    return color, depth, (x1, y1, x2, y2), intrinsics


def run_unit_tests():
    print("\n" + "=" * 75)
    print(" [UNIT TEST SUITE] VERIFYING MATHEMATICAL & KINEMATIC INVARIANTS")
    print("=" * 75)
    test_q = {"shoulder_pan.pos": -25.0, "shoulder_lift.pos": 45.0, "elbow_flex.pos": -35.0, "wrist_flex.pos": 60.0, "wrist_roll.pos": 20.0}
    T_w = forward_kinematics(test_q)
    ax, ay, az = T_w[:3, 0]
    T_target = np.eye(4)
    T_target[:3, 0] = T_w[:3, 2]
    T_target[:3, 2] = T_w[:3, 0]
    T_target[:3, 3] = [T_w[0, 3] + IK_L3 * ax, T_w[1, 3] + IK_L3 * ay, T_w[2, 3] + IK_L3 * az]

    solver = VectorizedSO101GraspSolver()
    ik_res, valid = solver.project_6dof_to_5dof_and_solve_ik(T_target[np.newaxis, ...], Z_table=-250.0)
    assert valid[0], "IK should be valid for known reachable FK configuration"
    errs = [
        abs(test_q["shoulder_pan.pos"] - ik_res["pan"][0]),
        abs(test_q["shoulder_lift.pos"] - ik_res["lift"][0]),
        abs(test_q["elbow_flex.pos"] - ik_res["elbow"][0]),
        abs(test_q["wrist_flex.pos"] - ik_res["wrist"][0]),
    ]
    print(f"   Max Joint Round-Trip Error: {max(errs):.4f} deg")
    assert max(errs) < 1e-2, "Analytical IK roundtrip error exceeded 0.01 deg"
    print("   [PASS] 5-DoF Analytical IK round-trip verified.")
    print("=" * 75 + "\n")


def run_benchmark():
    print("\n" + "#" * 75)
    print(" EXECUTING SUB-3-SECOND ZERO-SHOT PIPELINE BENCHMARK")
    print("#" * 75)
    pipeline = get_global_pipeline()
    test_scan_posture = {"shoulder_pan.pos": -11.60, "shoulder_lift.pos": -104.92, "elbow_flex.pos": 96.09, "wrist_flex.pos": 32.53, "wrist_roll.pos": 29.27}
    for sc, label in [("standing", "tall bottle"), ("tilted", "tilted flask"), ("flat", "smartphone"), ("ball", "tennis ball"), ("mug", "coffee mug")]:
        color, depth, bbox, intr = generate_synthetic_scene(sc)
        plan = pipeline.process_target(color_img=color, depth_img=depth, locked_bbox=bbox, intrinsics=intr, q_current=test_scan_posture, target_label=label)
        pipeline.profiler.print_summary()
        assert plan["success"], f"Pipeline failed on scenario {sc}"
        print(f"  [OK] '{sc}' ('{label}'): Valid={plan['valid_candidates']}/{plan['total_candidates']} | Pitch={plan['pitch_deg']:+.1f} deg")


# ═══════════════════════════════════════════════════════════════════════════════
# Automatic Option 4 Pick-and-Place Loop
# ═══════════════════════════════════════════════════════════════════════════════
def _default_llm_parse_call(prompt: str) -> str:
    """Startup-only optional local Ollama call (before CUDA perception models allocate VRAM)."""
    import urllib.request
    payload = json.dumps({"model": "llama3.2", "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request("http://localhost:11434/api/generate", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("response", ""))


def run_pick_loop(
    target_arg: Optional[str] = None,
    calib_path: Optional[str] = None,
    use_vlm: bool = True,
    headless: bool = False,
    describe: bool = False,
    pipeline_mode: str = "cascade",
    policy: str = "disambiguation",
    mask_backend: str = "hybrid",
    vlm_batch_size: int = 4,
    parser_mode: str = "rule",
    distractors_arg: str = "",
    enable_tier2: bool = False,
    debug_caption: bool = False,
    record_trial: bool = False,
    tier3_min_log_odds: float = 0.20,
    tier3_min_margin: float = 0.15,
    tier3_single_min_log_odds: float = 0.28,
    no_legacy_fallback: bool = False,
):
    global T_CAM_WRIST, TARGET_DESC, YOLO_CLASS_ID, TARGET_CLASS_IDS, _VLM_VERIFIER, HEADLESS

    if pipeline_mode == "cascade" and not _CASCADE_AVAILABLE:
        raise RuntimeError(f"perception_cascade unavailable: {_CASCADE_IMPORT_ERROR}")

    if headless:
        HEADLESS = True
    else:
        _init_display_mode()
    print(f"🚀 Initialising SO-ARM101 Pick-and-Place Pipeline [mode={pipeline_mode}, policy={policy}, mask={mask_backend}]...")

    T_CAM_WRIST = load_hand_eye_calibration(calib_path, strict=False)

    if target_arg and target_arg.strip():
        TARGET_DESC = target_arg.strip()
    else:
        try:
            import readline  # noqa: F401  # Enables clean backspace across long lines on Linux
        except ImportError:
            pass
        print(f"\n🎯 Enter object query (e.g. 'deformed item', 'blue crumpled target') [default '{TARGET_DESC}']:")
        target_in = input("   > ").strip()
        if target_in:
            TARGET_DESC = target_in

    # Startup-only target compilation (before CUDA models load VRAM)
    target_spec = None
    cli_distractors = [d.strip() for d in distractors_arg.split(",") if d.strip()] if distractors_arg else []
    if pipeline_mode == "cascade":
        cache_dir = "/root/ros2_ws/logs" if os.path.exists("/root/ros2_ws/logs") else os.path.join(_SELF_SCRIPTS_DIR, "logs")
        cache_file = os.path.join(cache_dir, "parsed_queries_cache.json")
        target_spec = parse_query(
            TARGET_DESC,
            distractors=cli_distractors,
            parser_mode=parser_mode,
            llm_fn=_default_llm_parse_call if parser_mode == "llm" else None,
            cache_path=cache_file,
        )
        print(f"   🧩 TargetSpec compiled [{target_spec.parser_mode}]: base_noun='{target_spec.base_noun}', distractors={target_spec.distractors}")
        for f in target_spec.filters:
            print(f"      - Filter [Tier {f.tier} | {f.kind} | {f.scope}]: {f.name}")

    if YOLO is None:
        raise RuntimeError("ultralytics package is not installed.")

    chosen_path = None
    for cand_name in ("yolov8s-worldv2.pt", "yolov8n-seg.pt", "yolo11n-seg.pt"):
        resolved = resolve_repo_model_path(cand_name) if _CASCADE_AVAILABLE else None
        if resolved and os.path.exists(resolved):
            chosen_path = resolved
            break
    if chosen_path is None:
        chosen_path = "/root/ros2_ws/models/yolov8s-worldv2.pt"
    print(f"Loading YOLO model: {chosen_path}...")
    model = YOLO(chosen_path)

    mobilesam_model = None
    if pipeline_mode == "cascade" and mask_backend == "mobilesam":
        msam_path = resolve_repo_model_path("mobile_sam.pt")
        if msam_path and os.path.exists(msam_path):
            print(f"Loading MobileSAM backend: {msam_path}...")
            mobilesam_model = YOLO(msam_path)
        else:
            print("   ⚠️  mobile_sam.pt not found in repo models/; falling back automatically to hybrid mask backend.")

    for attr_target in (getattr(model, "model", None), model):
        if attr_target is not None:
            try:
                attr_target.is_fused = lambda: True
                attr_target.fuse = lambda *args, **kwargs: attr_target
            except Exception:
                pass

    if pipeline_mode == "cascade":
        if "world" in chosen_path.lower() or hasattr(model, "set_classes"):
            target_prompts = [target_spec.base_noun]
            raw_q_clean = target_spec.raw_query.strip()
            if raw_q_clean and raw_q_clean.lower() != target_spec.base_noun.strip().lower():
                target_prompts.append(raw_q_clean)
            distractor_prompts = [d for d in target_spec.distractors if d.lower() not in {t.lower() for t in target_prompts}]
            cascade_classes = target_prompts + distractor_prompts
            model.set_classes(cascade_classes)
            try:
                setattr(model, "_cascade_prompt_classes", list(cascade_classes))
            except Exception:
                pass
            TARGET_CLASS_IDS = list(range(len(target_prompts)))
            YOLO_CLASS_ID = 0
            print(f"   🌍 Cascade YOLO-World classes={cascade_classes} (keeping target ids {TARGET_CLASS_IDS})")
        else:
            TARGET_CLASS_IDS = [YOLO_CLASS_ID]
            print(f"   🎯 Standard YOLO targeting class {YOLO_CLASS_ID} ('{target_spec.base_noun}')")
    elif "world" in chosen_path.lower() or hasattr(model, "set_classes"):
        base_noun, vlm_checks = extract_base_object_and_checks(TARGET_DESC)
        VOCAB_SYNONYMS = {
            "phone": ["cell phone", "smartphone", "phone", "mobile phone"],
            "smartphone": ["cell phone", "smartphone", "phone", "mobile phone"],
            "bottle": ["bottle", "water bottle", "plastic bottle", "crushed bottle", "flask"],
            "cup": ["cup", "mug", "coffee mug"],
            "mug": ["mug", "cup", "coffee mug"],
            "can": ["can", "aluminum can", "soda can", "tin"],
            "ball": ["ball", "tennis ball", "sports ball"],
            "box": ["box", "carton", "cube"],
        }
        query_variants = VOCAB_SYNONYMS.get(base_noun, [base_noun])
        model.set_classes(query_variants)
        TARGET_CLASS_IDS = list(range(len(query_variants)))
        YOLO_CLASS_ID = 0
        print(f"   🌍 Legacy YOLO-World base='{base_noun}' synonyms={query_variants} | SmolVLM2 checks={len(vlm_checks)}")
        for ci, (pq, nq) in enumerate(vlm_checks, 1):
            print(f"      Check #{ci} (+) : {pq}")
            if nq is not None:
                print(f"      Check #{ci} (-) : {nq}")
    else:
        TARGET_CLASS_IDS = [YOLO_CLASS_ID]
        print(f"   🎯 Standard YOLO targeting class {YOLO_CLASS_ID} ('{TARGET_DESC}')")

    # Warm up YOLO + Contact-GraspNet on GPU BEFORE connecting arm servos
    print("   🔥 Warming up YOLO model on GPU...")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()
    try:
        model(np.zeros((480, 640, 3), dtype=np.uint8), verbose=False, conf=YOLO_CONF)
    except Exception as e:
        print(f"   ⚠️ YOLO warmup note: {e}")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
    print("   ✅ YOLO warmup complete")

    if USE_TIER2_ANYGRASP:
        print("   🔥 Warming up Contact-GraspNet 6-DoF Pipeline on GPU...")
        try:
            _cgn_pipe = get_global_pipeline()
            _dummy_pts = np.random.uniform(-100.0, 100.0, (500, 3)).astype(np.float32)
            _cgn_pipe.stage2_engine.synthesize_6dof_grasps(_dummy_pts, _dummy_pts, target_label="warmup")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
            print("   ✅ Contact-GraspNet 6-DoF warmup complete")
        except Exception as e:
            print(f"   ⚠️ Contact-GraspNet warmup note: {e}")

    cascade_vlm_backend = None
    cascade_clip_backend = None
    if use_vlm:
        _VLM_VERIFIER = SmolVLM2Verifier()
        if not _VLM_VERIFIER.load():
            if pipeline_mode == "legacy":
                _, _chk = extract_base_object_and_checks(TARGET_DESC)
                if len(_chk) > 1:
                    print(f"⛔ Aborting: '{TARGET_DESC}' requires SmolVLM2 attribute verification, which failed to load.")
                    print("   Fix transformers version first or pass --no-vlm to bypass attribute checks.")
                    return
            elif any(f.tier >= 3 for f in target_spec.filters):
                print("   ⚠️ SmolVLM2 failed to load; cascade will run Tier 1/2 only.")
        else:
            cascade_vlm_backend = _VLM_VERIFIER.get_cascade_backend()

    if pipeline_mode == "cascade" and enable_tier2:
        try:
            cascade_clip_backend = CLIPTier2Backend()
            print("   ✅ Tier 2 CLIP encoder ready (ViT-B/32)")
        except Exception as e:
            print(f"   ⚠️ Tier 2 CLIP unavailable ({e}); Tier 2 filters will defer to Tier 3.")

    try:
        robot = connect_robot()
    except Exception as e:
        print(f"❌ Arm connection / health check failed: {e}")
        return

    _load_reference_poses()
    START_POS = dict(_BASE)
    STOW = dict(_STOW_BASE)
    print(f"📍 Start Position : Pan={START_POS.get('shoulder_pan.pos', 0):+.1f}° Lift={START_POS.get('shoulder_lift.pos', 0):+.1f}° Elb={START_POS.get('elbow_flex.pos', 0):+.1f}°")
    print(f"📍 Stow Position  : Pan={STOW.get('shoulder_pan.pos', 0):+.1f}° Lift={STOW.get('shoulder_lift.pos', 0):+.1f}° Elb={STOW.get('elbow_flex.pos', 0):+.1f}°")

    _shutdown_requested = [False]

    def handle_exit(sig, frame):
        if not _shutdown_requested[0]:
            print("\n📍 Shutdown requested — stowing...")
            _shutdown_requested[0] = True
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_exit)

    print("📷 Connecting to RealSense D405...")
    cap = RealSenseStream()
    time.sleep(2.0)

    print("\n▶ Moving to Start Position (slow start)...")
    smooth_move(robot, START_POS, step_size=1.0, step_delay=0.05)
    time.sleep(1.0)

    last_yolo_t = 0.0
    _last_mask_log_t = 0.0
    _cached_only_backoff = False
    _last_vis_cands: List[Any] = []
    _last_cached_ids: set = set()
    STATE = "SEARCHING"
    sweep_dir = 1.0
    sweep_pan = START_POS["shoulder_pan.pos"]
    rejection_cache = RejectionCache3D(radius_mm=35.0, vacate_s=3.5, max_ttl_s=30.0)
    research_log = ResearchTrialLogger(enabled=True)
    trial_recorder = TrialRecorder(enabled=bool(record_trial and pipeline_mode == "cascade")) if _CASCADE_AVAILABLE else None
    _arm_is_stowed = [False]

    def _emergency_stow():
        if _arm_is_stowed[0]:
            return
        _arm_is_stowed[0] = True
        print("\n⚠️  Emergency stow triggered...")
        try:
            get_pos(robot)
            smooth_move(robot, STOW, step_size=0.8, step_delay=0.025)
            time.sleep(0.3)
        except Exception as e:
            print(f"   Stow skipped (arm unreachable): {e}")
        try:
            robot.disconnect()
        except Exception:
            pass
        try:
            cap.stop()
            _destroy_windows()
        except Exception:
            pass

    atexit.register(_emergency_stow)
    _last_fps_t, _fps_smoothed = [time.time()], [15.0]

    try:
        while True:
            color, has_depth, depth_colormap = cap.read(wait_new=True, timeout=0.04)
            if color is None or not has_depth:
                time.sleep(0.01)
                continue
            h, w = color.shape[:2]
            frame_cx, frame_cy = w // 2, h // 2

            display = color.copy()
            cv2.line(display, (frame_cx - 20, frame_cy), (frame_cx + 20, frame_cy), (0, 0, 255), 1)
            cv2.line(display, (frame_cx, frame_cy - 20), (frame_cx, frame_cy + 20), (0, 0, 255), 1)
            cv2.circle(display, (frame_cx, frame_cy), 6, (0, 0, 255), -1)
            if STATE == "SEARCHING":
                cv2.putText(display, f"STATE: {STATE} | YOLO: {TARGET_DESC}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                cv2.putText(display, f"[{STATE}]", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)

            xyz_centre = cap.get_xyz(frame_cx, frame_cy)
            if xyz_centre is not None:
                d_mm = xyz_centre[2]
                cv2.putText(display, f"depth: {d_mm:.0f}mm", (w - 160, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 200, 0) if d_mm > D405_MIN_RANGE_MM else (0, 0, 255), 2)

            t_now = time.time()
            dt = t_now - _last_fps_t[0]
            _last_fps_t[0] = t_now
            if dt > 0:
                _fps_smoothed[0] = 0.9 * _fps_smoothed[0] + 0.1 * (1.0 / dt)
            cv2.putText(display, f"FPS: {_fps_smoothed[0]:.1f}", (w - 160, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            if STATE == "SEARCHING":
                pass

            yolo_interval = 0.25 if _cached_only_backoff else 0.05
            if time.time() - last_yolo_t < yolo_interval:
                if _last_vis_cands:
                    display = _draw_candidate_overlays(display, _last_vis_cands, cached_ids=_last_cached_ids)
                _show_frame("Picker Vision", _make_vis(display, depth_colormap))
                continue

            if pipeline_mode == "cascade":
                depth_raw, d_scale = cap.get_raw_depth()
                intr_obj = getattr(cap, "_intrinsics", None)
                intr_dict = {
                    "fx": float(getattr(intr_obj, "fx", 385.0)),
                    "fy": float(getattr(intr_obj, "fy", 385.0)),
                    "cx": float(getattr(intr_obj, "ppx", w / 2.0)),
                    "cy": float(getattr(intr_obj, "ppy", h / 2.0)),
                    "width": int(w),
                    "height": int(h),
                }
                q_scan = get_pos(robot)
                t_ext0 = time.perf_counter()
                all_cands, funnel_init = extract_candidates(
                    rgb_bgr=color,
                    depth_raw=depth_raw,
                    depth_scale=d_scale,
                    intrinsics=intr_dict,
                    detector_model=model,
                    target_spec=target_spec,
                    conf_thresh=0.05,
                    iou_thresh=0.55,
                    mask_backend=mask_backend,
                    mobilesam_model=mobilesam_model,
                    height_thresh_mm=8.0,
                    detect_fn=_detect_with_rotation_merged,
                    cycle_one_rotation=True,
                    T_cam_wrist=T_CAM_WRIST,
                    q_joints=q_scan,
                    fk_fn=forward_kinematics,
                )
                extract_ms = (time.perf_counter() - t_ext0) * 1000.0
                last_yolo_t = time.time()
                scan_pan = q_scan.get("shoulder_pan.pos")

                active_cands = []
                cached_ids = set()
                for c in all_cands:
                    is_cached = rejection_cache.mark_seen_or_check(c.centroid_base_mm, bbox=c.bbox, pan_deg=scan_pan)
                    if is_cached:
                        cached_ids.add(c.candidate_id)
                    else:
                        active_cands.append(c)

                expired_n = rejection_cache.prune_vacated()
                # Whenever >=2 objects are visible and at least one needs evaluation, score all visible
                # candidates together so an un-expired neighbor cache never forces solo evaluation.
                if active_cands and len(all_cands) >= 2 and cached_ids:
                    active_cands = list(all_cands)
                    cached_ids = set()

                _last_vis_cands = list(all_cands)
                _last_cached_ids = set(cached_ids)
                display = _draw_candidate_overlays(display, all_cands, cached_ids=cached_ids)
                _cached_only_backoff = bool(all_cands) and (not active_cands)

                now_log_t = time.time()
                if all_cands and (active_cands or (now_log_t - _last_mask_log_t) >= 2.5):
                    _last_mask_log_t = now_log_t
                    for c in all_cands:
                        dv_pct = 0.0
                        if c.mask is not None and depth_raw is not None and depth_raw.shape[:2] == c.mask.shape[:2]:
                            m_fg = c.mask > 0
                            m_cnt = int(np.sum(m_fg))
                            if m_cnt > 0:
                                dv_pct = 100.0 * float(np.sum(m_fg & (depth_raw > 0))) / float(m_cnt)
                        print(f"   🎭 [Mask] #{c.candidate_id} {c.raw_class} conf={c.confidence:.2f} src={c.mask_source} cov={c.depth_coverage:.2f} depth_valid={dv_pct:.1f}% area={c.pixel_area}px box={c.bbox}")

                if not active_cands:
                    if STATE == "SEARCHING" and SWEEP_ON_SEARCH:
                        sweep_pan += sweep_dir * SEARCH_SWEEP_SPEED
                        pan_r, pan_l = START_POS["shoulder_pan.pos"] + SEARCH_SWEEP_RANGE, START_POS["shoulder_pan.pos"] - SEARCH_SWEEP_RANGE
                        if sweep_pan >= pan_r:
                            sweep_pan, sweep_dir = pan_r, -1.0
                        elif sweep_pan <= pan_l:
                            sweep_pan, sweep_dir = pan_l, 1.0
                        sweep_cmd = dict(START_POS)
                        sweep_cmd["shoulder_pan.pos"] = sweep_pan
                        robot.send_action(sweep_cmd)
                    _show_frame("Picker Vision", _make_vis(display, depth_colormap))
                    continue

                _show_frame("Picker Vision", _make_vis(display, depth_colormap))

                # Non-blocking worker thread for cascade filter so main X11 preview stays live
                use_dbg_cap = bool(debug_caption or describe)
                cas_out: Dict[str, Any] = {"sel": None, "err": None}
                vlm_t0 = time.perf_counter()

                def _run_cascade():
                    try:
                        cas_out["sel"] = filter_candidates(
                            candidates=active_cands,
                            target_spec=target_spec,
                            rgb_bgr=color,
                            vlm_backend=cascade_vlm_backend,
                            clip_backend=cascade_clip_backend,
                            policy=policy,
                            enable_tier2=enable_tier2,
                            vlm_batch_size=vlm_batch_size,
                            debug_caption=use_dbg_cap,
                            n_raw=funnel_init.get("N_raw", len(all_cands)),
                            min_log_odds=tier3_min_log_odds,
                            min_margin=tier3_min_margin,
                            single_min_log_odds=tier3_single_min_log_odds,
                        )
                    except Exception as exc:
                        cas_out["err"] = exc

                ct = threading.Thread(target=_run_cascade, daemon=True)
                ct.start()
                while ct.is_alive():
                    c_live, has_d_live, dmap_live = cap.read(wait_new=True, timeout=0.03)
                    if c_live is not None and has_d_live:
                        live_disp = _draw_candidate_overlays(
                            c_live,
                            active_cands,
                            banner_text=f"CASCADE [{policy}] N={len(active_cands)} ({time.perf_counter() - vlm_t0:.1f}s)",
                        )
                        _show_frame("Picker Vision", _make_vis(live_disp, dmap_live))
                    ct.join(timeout=0.01)
                if cas_out["err"] is not None:
                    raise cas_out["err"]
                sel = cas_out["sel"]
                rejection_cache.shift_timestamps(time.perf_counter() - vlm_t0)

                fc = sel.funnel_counts
                print(
                    f"\n🧭 [Cascade | policy={policy}] Funnel: raw={fc['N_raw']} -> base={fc['N_base']} -> "
                    f"T1={fc['N_tier1']} -> T2={fc['N_tier2']} -> T3={fc['N_tier3']} | "
                    f"status={sel.status} early_exit={sel.early_exit} total={sel.latencies_ms['total_semantic_ms']:.1f}ms"
                )
                for tl in sel.tier3_logits:
                    print(
                        f"   Tier3 cand#{tl.candidate_id} [{tl.filter_name}|{tl.scope}]: "
                        f"P1(A)={tl.p_pass1_a * 100:.1f}% P2(B)={tl.p_pass2_b * 100:.1f}% -> log_odds={tl.debiased_log_odds:+.3f}"
                    )
                if use_dbg_cap and sel.debug_captions:
                    for cid_k, cap_txt in sel.debug_captions.items():
                        print(f"   📝 [Debug Caption cand#{cid_k}]: {cap_txt}")

                if trial_recorder is not None:
                    trial_recorder.record_trial(
                        rgb_bgr=color,
                        depth_raw=depth_raw,
                        depth_scale=d_scale,
                        intrinsics=intr_dict,
                        q_current=q_scan,
                        T_cam_wrist=T_CAM_WRIST,
                        target_spec=target_spec,
                        candidates=active_cands,
                        selection=sel,
                        pipeline_mode="cascade",
                        extract_ms=extract_ms,
                    )

                if sel.winner is None:
                    max_lo = max((tl.debiased_log_odds for tl in sel.tier3_logits), default=-99.0)
                    if sel.status == "REJECTED_AMBIGUOUS":
                        rej_ttl = 2.5
                    elif max_lo >= 0.14:
                        rej_ttl = 4.0
                    else:
                        rej_ttl = None
                    for rej_c in active_cands:
                        rejection_cache.add(
                            rej_c.centroid_base_mm,
                            reason=target_spec.raw_query,
                            bbox=rej_c.bbox,
                            extent_mm=rej_c.extent_mm,
                            ttl_s=rej_ttl,
                            pan_deg=scan_pan,
                        )
                    _last_vis_cands = []
                    _last_cached_ids = set()
                    STATE = "SEARCHING"
                    continue

                # Solo 2-frame temporal confirmation: block 1-frame noise spikes when only 1 candidate is evaluated
                if len({tl.candidate_id for tl in sel.tier3_logits}) == 1 and sel.tier3_logits:
                    lo1 = float(sel.winner.tier_scores.get("tier3_total_log_odds", 0.0))
                    if lo1 < 0.55:
                        time.sleep(0.10)
                        c_conf, has_d_conf, _ = cap.read(wait_new=True, timeout=0.08)
                        if c_conf is None or not has_d_conf:
                            c_conf, has_d_conf, _ = cap.read(wait_new=False)
                        if c_conf is not None and has_d_conf:
                            d_conf, ds_conf = cap.get_raw_depth()
                            cands2, f2 = extract_candidates(
                                rgb_bgr=c_conf, depth_raw=d_conf, depth_scale=ds_conf, intrinsics=intr_dict,
                                detector_model=model, target_spec=target_spec, conf_thresh=0.05, iou_thresh=0.55,
                                mask_backend=mask_backend, mobilesam_model=mobilesam_model, height_thresh_mm=8.0,
                                detect_fn=_detect_with_rotation_merged, cycle_one_rotation=False,
                                T_cam_wrist=T_CAM_WRIST, q_joints=q_scan, fk_fn=forward_kinematics,
                            )
                            matched2 = next(
                                (c2 for c2 in cands2 if compute_iou(list(c2.bbox), list(sel.winner.bbox)) >= 0.35),
                                None,
                            )
                            if matched2 is None:
                                print(f"   🔁 [Solo Confirm] target not stably re-detected (frame1={lo1:+.3f}) — rejecting.")
                                rejection_cache.add(
                                    sel.winner.centroid_base_mm, reason=target_spec.raw_query,
                                    bbox=sel.winner.bbox, extent_mm=sel.winner.extent_mm, ttl_s=4.0, pan_deg=scan_pan,
                                )
                                STATE = "SEARCHING"
                                continue
                            sel2 = filter_candidates(
                                candidates=[matched2], target_spec=target_spec, rgb_bgr=c_conf,
                                vlm_backend=cascade_vlm_backend, clip_backend=cascade_clip_backend,
                                policy=policy, enable_tier2=enable_tier2, vlm_batch_size=vlm_batch_size,
                                debug_caption=False, n_raw=f2.get("N_raw", len(cands2)),
                                min_log_odds=tier3_min_log_odds, min_margin=tier3_min_margin,
                                single_min_log_odds=tier3_single_min_log_odds,
                            )
                            lo2 = float(sel2.tier3_logits[0].debiased_log_odds) if sel2.tier3_logits else -99.0
                            mean_lo = 0.5 * (lo1 + lo2)
                            print(f"   🔁 [Solo Confirm] frame1={lo1:+.3f} frame2={lo2:+.3f} mean={mean_lo:+.3f} (need >= {tier3_single_min_log_odds:.2f})")
                            if sel2.winner is None or lo2 < tier3_single_min_log_odds or mean_lo < tier3_single_min_log_odds:
                                rej_ttl = 4.0 if mean_lo >= 0.14 else None
                                rejection_cache.add(
                                    matched2.centroid_base_mm, reason=target_spec.raw_query,
                                    bbox=matched2.bbox, extent_mm=matched2.extent_mm, ttl_s=rej_ttl, pan_deg=scan_pan,
                                )
                                STATE = "SEARCHING"
                                continue
                            sel = sel2
                            active_cands = [matched2]
                            color = c_conf
                            depth_raw = d_conf
                            d_scale = ds_conf

                winner_mask, winner_box = build_target_mask(sel.winner, color.shape[:2])
                x1, y1, x2, y2 = winner_box
                crop = color[max(0, y1):min(h, y2), max(0, x1):min(w, x2)].copy()
                vlm_meta = sel.to_metrics_dict()
                tier3_scores_map = {
                    c.candidate_id: float(c.tier_scores["tier3_total_log_odds"])
                    for c in active_cands if "tier3_total_log_odds" in c.tier_scores
                }
                win_vis = _draw_candidate_overlays(
                    color,
                    active_cands,
                    winner_id=sel.winner.candidate_id,
                    tier3_scores=tier3_scores_map,
                    banner_text=f"SELECTED #{sel.winner.candidate_id} [{sel.status}]",
                )
                _show_frame("Picker Vision", _make_vis(win_vis, depth_colormap))
                if not HEADLESS:
                    cv2.waitKey(1)

                win_lo = tier3_scores_map.get(sel.winner.candidate_id)
                win_ov_lbl = f"ALIGNING #{sel.winner.candidate_id} {sel.winner.raw_class}" + (f" lo={win_lo:+.2f}" if win_lo is not None else "")
                align_conf_cas = min(0.08, max(0.05, float(sel.winner.confidence) * 0.70))
                win_cx = 0.5 * (x1 + x2)
                win_cy = 0.5 * (y1 + y2)
                well_framed = (
                    x1 >= 10 and x2 <= (w - 10) and y1 >= 8 and y2 <= h
                    and abs(win_cx - (w / 2.0)) <= (0.32 * float(w))
                    and abs(win_cy - (h / 2.0)) <= (0.35 * float(h))
                    and sel.winner.pixel_area >= 400
                )

                if well_framed:
                    print(f"\n🎯 [STEP: Stage 1 — Direct Lock] Winner cand#{sel.winner.candidate_id} already inside D405 FOV (box={winner_box}) — locking exact Cascade mask without arm slew.")
                    STATE = "GRABBING"
                    color_aligned = color.copy()
                    depth_al, d_scale_al = depth_raw, d_scale
                    x1_a, y1_a, x2_a, y2_a = winner_box
                    seg_mask = winner_mask
                    aligned_m_src = sel.winner.mask_source
                else:
                    print(f"\n🎯 [STEP: Stage 1 — Visual Servoing Alignment] Locking winner cand#{sel.winner.candidate_id} box={winner_box}...")
                    tracker = ObjectTracker(ema_alpha=0.85)
                    tracker.lock_on(
                        color, x1, y1, x2, y2,
                        centroid_base_mm=sel.winner.centroid_base_mm,
                        extent_mm=sel.winner.extent_mm,
                    )
                    aligned, final_pixel = align_arm(
                        robot, cap, model, tracker, target_class_ids=TARGET_CLASS_IDS,
                        overlay_mask=winner_mask, overlay_label=win_ov_lbl,
                        conf_thresh=align_conf_cas,
                    )
                    if not aligned or final_pixel is None:
                        print("❌ [STEP: Stage 1 Failed] Alignment failed — restarting search")
                        research_log.log_trial({
                            "target_desc": TARGET_DESC, "bbox": [x1, y1, x2, y2], "outcome": "ALIGN_FAILED",
                            "vlm": vlm_meta,
                        }, crop_bgr=crop)
                        smooth_move(robot, START_POS, step_size=2.0, step_delay=0.03)
                        STATE = "SEARCHING"
                        continue

                    STATE = "GRABBING"
                    time.sleep(0.15)
                    color_aligned = None
                    best_box = tracker.last_box if tracker.last_box is not None else winner_box
                    for _ in range(3):
                        c_snap, _, _ = cap.read(wait_new=True, timeout=0.04)
                        if c_snap is not None:
                            color_aligned = c_snap
                            res_snap = detect_with_rotation(model, color_aligned, conf=align_conf_cas, iou=0.45, target_class_ids=TARGET_CLASS_IDS)
                            found_snap, _, _, src_snap = tracker.detect(color_aligned, res_snap, TARGET_CLASS_IDS, cap=cap, robot=robot)
                            if found_snap and src_snap == "yolo" and tracker.last_box is not None:
                                best_box = tracker.last_box
                        time.sleep(0.02)

                    if color_aligned is None:
                        color_aligned, _, _ = cap.read()
                    depth_al, d_scale_al = cap.get_raw_depth()
                    h_a, w_a = color_aligned.shape[:2]
                    x1_a, y1_a = max(0, best_box[0]), max(0, best_box[1])
                    x2_a, y2_a = min(w_a, best_box[2]), min(h_a, best_box[3])
                    aligned_m, aligned_m_src, _ = extract_hybrid_mask(
                        rgb_bgr=color_aligned,
                        depth_raw=depth_al,
                        depth_scale=d_scale_al,
                        bbox=(x1_a, y1_a, x2_a, y2_a),
                        height_thresh_mm=8.0,
                        mask_backend=mask_backend,
                        mobilesam_model=mobilesam_model,
                    )
                    seg_mask, locked_clean = build_target_mask(
                        Candidate(candidate_id=sel.winner.candidate_id, bbox=(x1_a, y1_a, x2_a, y2_a), raw_class=target_spec.base_noun, class_id=0, confidence=sel.winner.confidence, mask=aligned_m, mask_source=aligned_m_src),
                        color_aligned.shape[:2],
                    )
                    x1_a, y1_a, x2_a, y2_a = locked_clean
                seg_mask, fg_diag = filter_foreground_depth_mask(seg_mask, depth_al, d_scale_al)
                print(
                    f"   📏 [MaskDepth] valid={fg_diag['valid_px_pct']:.1f}% "
                    f"p10={fg_diag['p10_mm']:.0f} p25={fg_diag['p25_mm']:.0f} "
                    f"p50={fg_diag['p50_mm']:.0f} p90={fg_diag['p90_mm']:.0f}mm "
                    f"stripped_bg={fg_diag['stripped_bg_px']}px clip_top={y1_a == 0}"
                )
                if fg_diag["near_field_warn"]:
                    print(f"   ⚠️ [WARN] D405 near-field/depth dropout inside mask (valid={fg_diag['valid_px_pct']:.1f}%, p25={fg_diag['p25_mm']:.1f}mm)")
                snap_cand = Candidate(
                    candidate_id=sel.winner.candidate_id,
                    bbox=(x1_a, y1_a, x2_a, y2_a),
                    raw_class=target_spec.base_noun,
                    class_id=0,
                    confidence=sel.winner.confidence,
                    mask=seg_mask,
                    mask_source=aligned_m_src,
                )
                snap_vis = _draw_candidate_overlays(
                    color_aligned, [snap_cand], winner_id=snap_cand.candidate_id,
                    banner_text=f"PRE-ANYGRASP #{snap_cand.candidate_id} valid={fg_diag['valid_px_pct']:.0f}%",
                )
                _show_frame("Picker Vision", _make_vis(snap_vis, depth_colormap))
                if not HEADLESS:
                    cv2.waitKey(1)
            else:
                last_yolo_t = time.time()
                results = detect_with_rotation(model, color, conf=YOLO_CONF, iou=0.55, target_class_ids=TARGET_CLASS_IDS, cycle_one_rotation=True)
                target_box, target_box_idx, target_base_xyz = None, -1, None

                raw_boxes = []
                for i, box in enumerate(results[0].boxes):
                    if int(box.cls[0].item()) in TARGET_CLASS_IDS:
                        bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                        raw_boxes.append((max(0, bx1), max(0, by1), min(w, bx2), min(h, by2), i, box))
                merged_rects = merge_nearby_boxes([(b[0], b[1], b[2], b[3]) for b in raw_boxes], gap_px=18)

                for bx1, by1, bx2, by2 in merged_rects:
                    cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
                    box_w, box_h = max(10, bx2 - bx1), max(10, by2 - by1)

                    depth_sample = cap.get_xyz(cx, cy, search_w=box_w // 2, search_h=box_h // 2)
                    if depth_sample is None:
                        for sx, sy in [
                            (bx1 + box_w // 4, by1 + box_h // 4), (bx1 + 3 * box_w // 4, by1 + box_h // 4),
                            (bx1 + box_w // 4, by1 + 3 * box_h // 4), (bx1 + 3 * box_w // 4, by1 + 3 * box_h // 4),
                            (bx1 + box_w // 2, by1 + box_h // 4), (bx1 + box_w // 2, by1 + 3 * box_h // 4),
                        ]:
                            depth_sample = cap.get_xyz(sx, sy, search_w=max(10, box_w // 3), search_h=max(10, box_h // 3))
                            if depth_sample is not None:
                                break
                    if depth_sample is None:
                        cv2.rectangle(display, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
                        cv2.putText(display, "OUT OF DEPTH FOV", (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                        continue

                    cand_base_xyz = depth_to_arm_target(depth_sample, robot, penetration_mm=0.0, verbose=False)
                    if rejection_cache.mark_seen_or_check(cand_base_xyz, bbox=(bx1, by1, bx2, by2)):
                        cv2.rectangle(display, (bx1, by1), (bx2, by2), (0, 128, 255), 2)
                        cv2.putText(display, "REJECTED (CACHED)", (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 255), 2)
                        continue

                    best_raw = next((b for b in raw_boxes if b[0] >= bx1 and b[1] >= by1 and b[2] <= bx2 and b[3] <= by2), None)
                    target_box = (bx1, by1, bx2, by2)
                    target_box_idx = best_raw[4] if best_raw is not None else -1
                    target_base_xyz = cand_base_xyz
                    cv2.rectangle(display, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                    cv2.putText(display, f"YOLO: {TARGET_DESC}", (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    break

                rejection_cache.prune_vacated()

                if target_box is None:
                    if STATE == "SEARCHING" and SWEEP_ON_SEARCH:
                        sweep_pan += sweep_dir * SEARCH_SWEEP_SPEED
                        pan_r, pan_l = START_POS["shoulder_pan.pos"] + SEARCH_SWEEP_RANGE, START_POS["shoulder_pan.pos"] - SEARCH_SWEEP_RANGE
                        if sweep_pan >= pan_r:
                            sweep_pan, sweep_dir = pan_r, -1.0
                        elif sweep_pan <= pan_l:
                            sweep_pan, sweep_dir = pan_l, 1.0
                        sweep_cmd = dict(START_POS)
                        sweep_cmd["shoulder_pan.pos"] = sweep_pan
                        robot.send_action(sweep_cmd)
                    _show_frame("Picker Vision", _make_vis(display, depth_colormap))
                    if not HEADLESS:
                        cv2.waitKey(1)
                    continue

                x1, y1, x2, y2 = target_box
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

                seg_mask = None
                if results[0].masks is not None and 0 <= target_box_idx < len(results[0].masks.xy):
                    seg_mask = np.zeros(color.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(seg_mask, [results[0].masks.xy[target_box_idx].astype(np.int32)], 255)
                obj_px, obj_py = find_optimal_grasp_point(seg_mask, (x1, y1, x2, y2), TARGET_DESC, frame=color)

                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.circle(display, (obj_px, obj_py), 6, (0, 255, 0), -1)
                cv2.putText(display, f"YOLO: {TARGET_DESC}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                bw, bh = (x2 - x1), (y2 - y1)
                pad_x = max(20, int(0.15 * bw)) if (bw >= 80 and bh >= 80) else max(70, int(0.50 * bw))
                pad_y = max(20, int(0.15 * bh)) if (bw >= 80 and bh >= 80) else max(70, int(0.50 * bh))
                vx1, vy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                vx2, vy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                _show_frame("Picker Vision", _make_vis(display, depth_colormap))
                if not HEADLESS:
                    cv2.waitKey(1)

                crop = color[vy1:vy2, vx1:vx2].copy()
                vlm_t0 = time.perf_counter()
                if crop.size == 0:
                    vlm_ok, vlm_meta = False, {"passed": False, "status": "empty_crop"}
                else:
                    vlm_out = {"res": None, "err": None}

                    def _run_vlm():
                        try:
                            vlm_out["res"] = verify_target_attributes(crop, TARGET_DESC, describe=bool(describe or debug_caption))
                        except Exception as exc:
                            vlm_out["err"] = exc

                    vt = threading.Thread(target=_run_vlm, daemon=True)
                    vt.start()
                    while vt.is_alive():
                        c_live, has_d_live, dmap_live = cap.read()
                        if c_live is not None and has_d_live:
                            live_disp = c_live.copy()
                            cv2.rectangle(live_disp, (x1, y1), (x2, y2), (255, 200, 0), 2)
                            cv2.putText(
                                live_disp,
                                f"VERIFYING (SmolVLM2)... {time.perf_counter() - vlm_t0:.1f}s",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2,
                            )
                            _show_frame("Picker Vision", _make_vis(live_disp, dmap_live))
                        if not HEADLESS:
                            cv2.waitKey(1)
                        vt.join(timeout=0.03)
                    if vlm_out["err"] is not None:
                        raise vlm_out["err"]
                    vlm_ok, vlm_meta = vlm_out["res"]
                rejection_cache.shift_timestamps(time.perf_counter() - vlm_t0)

                if not vlm_ok:
                    cache_xyz = target_base_xyz
                    if cache_xyz is None:
                        rej_cam = cap.get_xyz((x1 + x2) // 2, (y1 + y2) // 2, search_w=20, search_h=20)
                        cache_xyz = depth_to_arm_target(rej_cam, robot, penetration_mm=0.0, verbose=False) if rej_cam is not None else None
                    rejection_cache.add(cache_xyz, reason=TARGET_DESC, bbox=(x1, y1, x2, y2))
                    print("⛔ [STEP: Stage 0 Decision] REJECTED by SmolVLM2 — caching rejection & resuming live preview.")
                    research_log.log_trial({
                        "target_desc": TARGET_DESC, "bbox": [x1, y1, x2, y2], "outcome": "REJECTED_VLM",
                        "rej_base_mm": list(cache_xyz) if cache_xyz else None, "vlm": vlm_meta,
                    }, crop_bgr=crop)
                    STATE = "SEARCHING"
                    continue

                print(f"\n🎯 [STEP: Stage 1 — Visual Servoing Alignment] Aligning arm to '{TARGET_DESC}' (scan pose)...")
                tracker = ObjectTracker()
                tracker.lock_on(color, x1, y1, x2, y2, centroid_base_mm=target_base_xyz)
                aligned, final_pixel = align_arm(robot, cap, model, tracker)
                if not aligned or final_pixel is None:
                    print("❌ [STEP: Stage 1 Failed] Alignment failed — restarting search")
                    research_log.log_trial({
                        "target_desc": TARGET_DESC, "bbox": [x1, y1, x2, y2], "outcome": "ALIGN_FAILED",
                        "vlm": vlm_meta,
                    }, crop_bgr=crop)
                    smooth_move(robot, START_POS, step_size=2.0, step_delay=0.03)
                    STATE = "SEARCHING"
                    continue

                STATE = "GRABBING"
                time.sleep(0.15)

                color_aligned, seg_mask = None, None
                best_box = tracker.last_box if tracker.last_box is not None else (x1, y1, x2, y2)
                for _ in range(3):
                    c_snap, _, _ = cap.read()
                    if c_snap is not None:
                        color_aligned = c_snap
                        res_snap = detect_with_rotation(model, color_aligned, conf=YOLO_CONF, iou=0.45, target_class_ids=TARGET_CLASS_IDS)
                        found_snap, _, _, _ = tracker.detect(color_aligned, res_snap, TARGET_CLASS_IDS, cap=cap, robot=robot)
                        if found_snap and tracker.last_box is not None:
                            best_box = tracker.last_box
                            if tracker.last_mask_polygon is not None:
                                h_s, w_s = color_aligned.shape[:2]
                                m = np.zeros((h_s, w_s), dtype=np.uint8)
                                cv2.fillPoly(m, [tracker.last_mask_polygon.astype(np.int32)], 255)
                                if int(np.sum(m == 255)) <= int(h_s * w_s * 0.15):
                                    seg_mask = m
                    time.sleep(0.02)

                if color_aligned is None:
                    color_aligned, _, _ = cap.read()
                h_a, w_a = color_aligned.shape[:2]
                x1_a, y1_a = max(0, best_box[0]), max(0, best_box[1])
                x2_a, y2_a = min(w_a, best_box[2]), min(h_a, best_box[3])
            obj_px, obj_py = int((x1_a + x2_a) / 2), int((y1_a + y2_a) / 2)

            grab_pos, final_target = None, None
            target_pitch = PREFERRED_GRAB_PITCH_DEG
            target_roll = START_POS.get("wrist_roll.pos", 29.27)
            target_closed_grip = None

            # Tier 2: 3-Stage Zero-Shot 6-DoF AnyGrasp Pipeline
            if USE_TIER2_ANYGRASP:
                print("\n🧮 [STEP: Stage 2a — 6-DoF AnyGrasp Synthesis & Analytical IK]")
                try:
                    anygrasp_j, anygrasp_plan = execute_tier2_anygrasp(
                        robot=robot, cap=cap, locked_bbox=(x1_a, y1_a, x2_a, y2_a),
                        target_desc=(target_spec.base_noun if target_spec is not None else TARGET_DESC),
                        seg_mask=seg_mask,
                    )
                    if anygrasp_j is not None and anygrasp_plan.get("success"):
                        grab_pos = anygrasp_j
                        target_closed_grip = GRIPPER_CLOSED_POS_DEG
                        target_pitch = anygrasp_plan.get("pitch_deg", 0.0)
                        target_roll = anygrasp_j.get("wrist_roll.pos", target_roll)
                        best_g = anygrasp_plan.get("best_grasp_pose")
                        if best_g is not None:
                            final_target = (float(best_g[0, 3]), float(best_g[1, 3]), float(best_g[2, 3]), anygrasp_plan.get("delta_lat_mm", 0.0))
                        dur = anygrasp_plan["latencies_ms"].get("Total Grasp Pipeline", 0.0)
                        print(f"✅ [STEP: Stage 2a Solved] Optimal AnyGrasp pose solved in {dur:.1f} ms!")
                    else:
                        print("⚠️ [STEP: Stage 2b Fallback] AnyGrasp infeasible — falling back to Legacy Tier 2...")
                except Exception as e:
                    print(f"⚠️ [STEP: Stage 2b Fallback] AnyGrasp error: {e} — falling back to Legacy Tier 2...")

            # Legacy Tier 2 Fallback (only if AnyGrasp did not solve)
            if grab_pos is None:
                if USE_TIER2_ANYGRASP and no_legacy_fallback:
                    print("🛑 [STEP: Stage 2b Skipped] --no-legacy-fallback active — aborting grasp and returning to SEARCHING.")
                    smooth_move(robot, START_POS, step_size=2.0, step_delay=0.03)
                    STATE = "SEARCHING"
                    continue
                if not USE_TIER2_ANYGRASP:
                    print("\n🧮 [STEP: Stage 2b — Legacy Tier 2 Grasp Synthesis]")
                depth_raw, d_scale = cap.get_raw_depth()
                sizing = size_up_object(color_aligned, seg_mask, (x1_a, y1_a, x2_a, y2_a), depth_mm=280.0, target_desc=TARGET_DESC, depth_frame=depth_raw, depth_scale=d_scale)
                is_lying = abs(sizing.get("tilt_deg", 0.0)) >= 40.0
                obj_px, obj_py = sizing["opt_px"] if (not is_lying and "opt_px" in sizing) else ((x1_a + x2_a) // 2, (y1_a + y2_a) // 2)

                xyz = cap.get_xyz_from_mask(seg_mask, target_px=(obj_px, obj_py)) if seg_mask is not None else None
                if xyz is not None and xyz[2] > MAX_GRAB_DEPTH_MM:
                    xyz = None
                if xyz is None:
                    xyz_samples = []
                    c_bx, c_by = (x1_a + x2_a) // 2, (y1_a + y2_a) // 2
                    for pt in [(obj_px, obj_py), (c_bx, c_by), ((obj_px + c_bx) // 2, (obj_py + c_by) // 2)]:
                        for _ in range(2):
                            s = cap.get_xyz(pt[0], pt[1], search_w=14, search_h=14)
                            if s is not None and 70.0 < s[2] <= MAX_GRAB_DEPTH_MM:
                                xyz_samples.append(s)
                            time.sleep(0.015)
                    if not xyz_samples:
                        smooth_move(robot, START_POS, step_size=2.0, step_delay=0.03)
                        STATE = "SEARCHING"
                        continue
                    med_z = float(np.median([s[2] for s in xyz_samples]))
                    intr = cap._intrinsics
                    if intr is not None:
                        pt_3d = rs.rs2_deproject_pixel_to_point(intr, [float(obj_px), float(obj_py)], med_z / 1000.0)
                        xyz = (pt_3d[0] * 1000.0, pt_3d[1] * 1000.0, med_z)
                    else:
                        xyz = (float(np.median([s[0] for s in xyz_samples])), float(np.median([s[1] for s in xyz_samples])), med_z)

                if xyz[2] > MAX_GRAB_DEPTH_MM:
                    smooth_move(robot, START_POS, step_size=2.0, step_delay=0.03)
                    STATE = "SEARCHING"
                    continue

                sizing = size_up_object(color_aligned, seg_mask, (x1_a, y1_a, x2_a, y2_a), depth_mm=xyz[2], target_desc=TARGET_DESC, depth_frame=depth_raw, depth_scale=d_scale)
                orient_3d = analyze_3d_orientation(cap, robot, (x1_a, y1_a, x2_a, y2_a), seg_mask, sizing)

                if orient_3d.get("is_lying_flat") or orient_3d.get("is_3d_diagonal"):
                    penetration_candidates = [22.0, 18.0, 12.0, 6.0, 0.0]
                else:
                    mid_base = orient_3d.get("midpoint_base")
                    raw_dist = math.hypot(mid_base[0], mid_base[1]) if mid_base is not None else 280.0
                    if raw_dist >= 260.0:
                        tp = float(np.clip(18.0, 5.0, max(0.0, 316.0 - raw_dist)))
                        penetration_candidates = [tp, max(0.0, tp - 5.0), 0.0, 5.0]
                    else:
                        penetration_candidates = [15.0, 10.0, 5.0, 0.0]

                current_j = get_pos(robot)
                target_pitch = sizing.get("recommended_pitch_deg", PREFERRED_GRAB_PITCH_DEG)
                target_roll = sizing.get("recommended_roll_deg", target_roll)
                if orient_3d.get("confidence") == "high_3d_span":
                    target_pitch, target_roll = orient_3d["target_pitch_deg"], orient_3d["target_roll_deg"]
                    if orient_3d["is_lying_flat"] and orient_3d.get("midpoint_cam") is not None:
                        xyz = orient_3d["midpoint_cam"]

                for pen_mm in penetration_candidates:
                    if orient_3d.get("confidence") == "high_3d_span" and orient_3d.get("midpoint_base") is not None:
                        mid_x, mid_y, mid_z = orient_3d["midpoint_base"]
                        pan_rad = math.atan2(mid_y, mid_x)
                        arm_x, arm_y, arm_z = mid_x + pen_mm * math.cos(pan_rad), mid_y + pen_mm * math.sin(pan_rad), mid_z
                    else:
                        target = depth_to_arm_target(xyz, robot, penetration_mm=pen_mm)
                        if target is None:
                            continue
                        arm_x, arm_y, arm_z = target

                    grasp_w = sizing.get("grasp_width_mm", sizing.get("body_width_mm", 40.0))
                    lat_offset = float(np.clip(grasp_w / 2.0 + 2.0, 15.0, 18.0)) if (orient_3d.get("is_upright") and abs(target_pitch) < 45.0) else 0.0
                    if abs(lat_offset) > 0.01:
                        pan_t = math.atan2(arm_y, arm_x)
                        arm_x += -lat_offset * math.sin(pan_t)
                        arm_y += lat_offset * math.cos(pan_t)

                    live_tbl_z = orient_3d.get("live_table_z") if orient_3d.get("confidence") == "high_3d_span" else None
                    table_floor_z = float(np.clip(live_tbl_z if live_tbl_z is not None else TABLE_FLOOR_Z_MM, -208.0, -80.0))
                    jaw_droop_mm = 45.0 * abs(math.sin(math.radians(target_roll - START_POS.get("wrist_roll.pos", 29.27)))) * math.cos(math.radians(target_pitch))
                    min_safe_z = table_floor_z + jaw_droop_mm + 12.0
                    arm_z = max(arm_z, min_safe_z)

                    for trial_z in ([arm_z, arm_z - 10.0, arm_z + 10.0] if orient_3d.get("is_upright") else [arm_z]):
                        cur_z = max(trial_z, min_safe_z)
                        if not workspace_in_bounds(arm_x, arm_y, cur_z):
                            continue
                        sol = solve_ik(arm_x, arm_y, cur_z, end_pitch_deg=target_pitch, current_joints=current_j, wrist_roll_deg=target_roll)
                        if sol is not None:
                            grab_pos, final_target = sol, (arm_x, arm_y, cur_z, pen_mm)
                            break
                    if grab_pos is not None:
                        break

            if grab_pos is None:
                research_log.log_trial({
                    "target_desc": TARGET_DESC, "bbox": [x1_a, y1_a, x2_a, y2_a], "outcome": "IK_FAILED",
                    "vlm": vlm_meta,
                }, crop_bgr=crop)
                print("⚠️  IK: target outside reachable joint configuration — restarting search")
                smooth_move(robot, START_POS, step_size=2.0, step_delay=0.03)
                time.sleep(2.0)
                STATE = "SEARCHING"
                continue

            research_log.log_trial({
                "target_desc": TARGET_DESC, "bbox": [x1_a, y1_a, x2_a, y2_a], "outcome": "GRASP_PLANNED",
                "used_anygrasp": bool(USE_TIER2_ANYGRASP and target_closed_grip == GRIPPER_CLOSED_POS_DEG),
                "target_xyz_mm": list(final_target[:3]) if final_target else None,
                "pitch_deg": target_pitch, "roll_deg": target_roll,
                "vlm": vlm_meta,
            }, crop_bgr=crop)

            if final_target is not None:
                print(f"\n🎯 [STEP: Stage 3 — Arm Execution] Grasp Target: X={final_target[0]:+.0f}mm Y={final_target[1]:+.0f}mm Z={final_target[2]:+.0f}mm | Pitch={target_pitch:.1f}° Roll={target_roll:.1f}°")

            # Full Automatic Lunge & Grab
            print("\n🦾 APPROACHING (jaws wide open)...")
            grab_pos["gripper.pos"] = GRIPPER_OPEN_POS_DEG
            cartesian_approach(robot, grab_pos, step_size=1.0, step_delay=0.025)
            time.sleep(0.3)

            actual_closed_grip = target_closed_grip if target_closed_grip is not None else GRIPPER_CLOSED_POS_DEG
            print(f"✊ GRIPPING (closing jaws to {actual_closed_grip:.1f}°)...")
            grab_pos["gripper.pos"] = actual_closed_grip
            smooth_move(robot, grab_pos, step_size=2.0, step_delay=0.02,
                        hold_joints=["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos"])
            robot.send_action({"gripper.pos": actual_closed_grip})
            time.sleep(0.5)

            print("🏠 RETREATING back to position...")
            drop_pos = dict(START_POS)
            drop_pos["gripper.pos"] = actual_closed_grip
            drop_pos["wrist_roll.pos"] = grab_pos.get("wrist_roll.pos", target_roll)
            smooth_move(robot, drop_pos, step_size=2.0, step_delay=0.03, hold_joints=["gripper.pos"])
            time.sleep(0.6)

            print("🖐 DROPPING...")
            drop_pos["gripper.pos"] = 60.0
            smooth_move(robot, drop_pos, step_size=2.0, step_delay=0.03)
            time.sleep(1.2)

            print("🔄 Back to search position...")
            smooth_move(robot, START_POS, step_size=2.0, step_delay=0.03)
            time.sleep(0.5)
            STATE = "SEARCHING"
            print("\n🔍 Search loop resumed\n")

    except KeyboardInterrupt:
        print("\n⏹️  Interrupted by user — stowing arm smoothly...")
        if not _arm_is_stowed[0]:
            try:
                get_pos(robot)
                smooth_move(robot, STOW, step_size=0.8, step_delay=0.025)
                _arm_is_stowed[0] = True
            except Exception as e:
                print(f"   ⚠️  Stow skipped: {e}")
        try:
            robot.disconnect()
        except Exception:
            pass
    except Exception as exc:
        print(f"\n❌  Unhandled exception: {exc}")
        import traceback
        traceback.print_exc()
        if not _arm_is_stowed[0]:
            try:
                smooth_move(robot, STOW, step_size=0.8, step_delay=0.025)
                _arm_is_stowed[0] = True
            except Exception:
                pass
        try:
            robot.disconnect()
        except Exception:
            pass
    finally:
        try:
            atexit.unregister(_emergency_stow)
        except Exception:
            pass
        try:
            cap.stop()
        except Exception:
            pass
        _destroy_windows()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def main():
    parser = argparse.ArgumentParser(description="Unified SO-ARM101 Automatic Pick-and-Place Pipeline (Cascade Sieve + AnyGrasp + SmolVLM2)")
    parser.add_argument("--target", type=str, default=None, help="Object description to grab (skips interactive prompt if set)")
    parser.add_argument("--calib", type=str, default=None, help="Path to hand_eye_calibration.yaml")
    parser.add_argument("--setup-smolvlm", action="store_true", help="Permanently download & cache SmolVLM2-500M-Video-Instruct")
    parser.add_argument("--no-vlm", action="store_true", help="Disable SmolVLM2 Tier 3 / Stage 0 attribute verification")
    parser.add_argument("--pipeline", choices=["cascade", "legacy"], default="cascade", help="Select perception pipeline: cascade (default) or legacy baseline")
    parser.add_argument("--policy", choices=["disambiguation", "strict"], default="disambiguation", help="Early-exit policy when N==1 after cheaper tiers")
    parser.add_argument("--mask-backend", choices=["hybrid", "mobilesam"], default="hybrid", help="Candidate mask extraction backend")
    parser.add_argument("--vlm-batch-size", type=int, default=4, help="Max VLM micro-batch size for Tier 3 inference (8 GB Jetson VRAM guard)")
    parser.add_argument("--parser", choices=["rule", "llm"], default="rule", help="Target query parser mode (default: zero-VRAM rule compiler)")
    parser.add_argument("--distractors", type=str, default="", help="Comma-separated YOLO-World distractor classes for class competition")
    parser.add_argument("--enable-tier2", action="store_true", help="Enable optional CLIP Tier 2 filtering on material/texture attributes")
    parser.add_argument("--debug-caption", action="store_true", help="Run uncapped debug scene captioning (off on normal hot path)")
    parser.add_argument("--describe", action="store_true", help="Alias for --debug-caption / legacy Stage 0a description")
    parser.add_argument("--record-trial", action="store_true", help="Save immutable offline replay trial bundles (rgb, depth, masks, logits)")
    parser.add_argument("--tier3-min-log-odds", type=float, default=0.20, help="Global Tier 3 minimum debiased log-odds threshold (default: 0.20)")
    parser.add_argument("--tier3-single-min-log-odds", type=float, default=0.28, help="Global Tier 3 minimum debiased log-odds when only 1 candidate is evaluated (default: 0.28)")
    parser.add_argument("--tier3-min-margin", type=float, default=0.15, help="Global Tier 3 minimum margin over runner-up when >=2 candidates (default: 0.15)")
    parser.add_argument("--no-legacy-fallback", action="store_true", help="Abort and re-scan instead of falling back to Legacy Tier 2 when AnyGrasp/IK rejects")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV X11 window display")
    parser.add_argument("--test-unit", action="store_true", help="Run offline kinematic unit tests")
    parser.add_argument("--benchmark", action="store_true", help="Run offline synthetic AnyGrasp pipeline benchmark")
    args = parser.parse_args()

    if args.setup_smolvlm:
        setup_smolvlm2()
        return
    if args.test_unit:
        run_unit_tests()
        return
    if args.benchmark:
        run_benchmark()
        return

    run_pick_loop(
        target_arg=args.target,
        calib_path=args.calib,
        use_vlm=not args.no_vlm,
        headless=args.headless,
        describe=args.describe,
        pipeline_mode=args.pipeline,
        policy=args.policy,
        mask_backend=args.mask_backend,
        vlm_batch_size=args.vlm_batch_size,
        parser_mode=args.parser,
        distractors_arg=args.distractors,
        enable_tier2=args.enable_tier2,
        debug_caption=args.debug_caption,
        record_trial=args.record_trial,
        tier3_min_log_odds=args.tier3_min_log_odds,
        tier3_min_margin=args.tier3_min_margin,
        tier3_single_min_log_odds=args.tier3_single_min_log_odds,
        no_legacy_fallback=args.no_legacy_fallback,
    )


if __name__ == "__main__":
    main()
