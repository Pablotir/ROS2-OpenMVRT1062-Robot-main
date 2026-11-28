# Jetson Bot — AI-Guided SLAM Explorer & Mobile Manipulator

**Autonomous indoor mapping & mobile manipulation robot** powered by an **NVIDIA Jetson Orin Nano**, 4-wheel mecanum-drive chassis, STL-27L 360° LiDAR, Intel RealSense D405, and on-device vision AI. The robot explores rooms, builds a real-time 2D map with SLAM Toolbox, uses **Gemma 3 4B** (via Ollama) and a topological `SceneGraphDB` to classify and semantically annotate rooms, and leverages a **SO-ARM101 6-DOF robotic arm** with zero-shot 3D grasping (YOLO-World + Mini-VLM attribute verification + Contact-GraspNet) to interact with objects—all running locally on the edge, no cloud required.

---

## Table of Contents

1. [Architecture](#1-architecture)
2. [Tech Stack & Definitions](#2-tech-stack--definitions)
3. [Hardware](#3-hardware)
4. [Docker Setup](#4-docker-setup)
5. [Running the Robot](#5-running-the-robot)
6. [Exploration & Semantic Layers](#6-exploration--semantic-layers)
7. [Arm Movements & Object Grabbing](#7-arm-movements--object-grabbing)
8. [Topics Reference](#8-topics-reference)
9. [File Structure & Descriptions](#9-file-structure--descriptions)

---

## 1. Architecture

The system has five layers: **perception** (LiDAR + RealSense D405 + YOLO-World / Contact-GraspNet + Gemma 3 4B), **localisation** (SLAM Toolbox + 1440-TPR quadrature mecanum odometry), **intelligence** (Topological `SceneGraphDB` & OVMM supervisor), **actuation** (Dual RoboClaw 2x15A motor controllers), and **manipulation** (SO-ARM101 6-DOF). All connected through ROS2 Humble topics inside a Docker container.

```text
┌──────────────────────────────────────────────────────────────────────┐
│  ROS2 Humble Docker Container (NVIDIA Jetson Orin Nano)              │
│                                                                      │
│  STL-27L LiDAR (360°)                                               │
│    └──► ldlidar_stl_ros2 ──► /scan ──┬──► SLAM Toolbox ──► /map      │
│                                      │    (2D SLAM)                  │
│                                      │                               │
│                                      └──► exploration_controller    │
│                                           (State Machine)            │
│                                                                      │
│  USB Camera + Intel RealSense D405                                   │
│    ├──► RGB ──┬──► ai_navigator (Gemma 3 4B) + SceneGraphDB (Room ID)│
│    │          │                                                      │
│    │          └──► YOLO-World ──► Mini-VLM Batch Gate ──► Contact-GraspNet
│    └──► Depth ──► 5-DoF Analytical IK & Asymmetric Pincer Solver     │
│                                                                      │
│  Dual RoboClaw 2x15A (USB Packet Serial)                             │
│    └──► roboclaw_node ──► /wheel_ticks ──► mecanum_odometry ──► /odom│
│         └──◄ /cmd_vel                                                │
│                                                                      │
│  SO-ARM101 Robotic Arm (USB)                                         │
│    └──► arm_controller ◄── Pick & Place Commands + 3D Rejection Cache│
└──────────────────────────────────────────────────────────────────────┘
```

---

## 2. Tech Stack & Definitions

| Component | Technology | Purpose |
|---|---|---|
| **Robot OS** | ROS2 Humble | Message passing between nodes (pub/sub topics) |
| **Container** | Docker + `dustynv/nano_llm:humble` | Reproducible environment with CUDA/TensorRT |
| **AI (Navigation)** | Gemma 3 4B (`gemma3:4b` via Ollama) | On-device vision-language model for semantic room labels |
| **AI (Manipulation)**| YOLO-World v2 + Mini-VLM + Contact-GraspNet | Open-vocab detection, batch attribute gate, 6-DoF grasp synthesis |
| **LiDAR** | LDROBOT STL-27L | Primary obstacle detection + SLAM |
| **SLAM** | SLAM Toolbox | Builds stable 2D occupancy grid & pose graph |
| **Camera** | Intel RealSense D405 | RGB + Depth for VILA, obstacle detection, and arm grasping |
| **Motor Drivers**| Dual RoboClaw 2x15A | Precise closed-loop velocity control via USB |
| **Arm** | SO-ARM101 6-DOF | Pick-and-place manipulation |
| **Drive** | 4× mecanum wheels | Omnidirectional/Differential movement |
| **Compute** | NVIDIA Jetson Orin Nano | GPU inference + ROS2 processing |

---

## 3. Hardware

| Part | Model | Connection |
|---|---|---|
| Compute | NVIDIA Jetson Orin Nano | — |
| LiDAR | LDROBOT STL-27L | USB (`/dev/ttyUSB_lidar`) |
| Camera | Intel RealSense D405 | USB 3.0 |
| Motor Drivers | 2x RoboClaw 2x15A | USB (`/dev/roboclaw_left`, `...right`) |
| Motors | 4× DC motors + encoders | Wired to RoboClaws (Quadrature mode) |
| Arm | SO-ARM101 6-DOF | USB (`/dev/arm_controller`) |

### USB Power Budget (Jetson)
The system leverages a shared-ground, multi-battery setup. The USB connections from the Jetson to the RoboClaws and Arm controller are **data-only**.
- STL-27L LiDAR: ~200mA
- RealSense D405: Powered via USB 3.0
- RoboClaws & Arm: Powered by separate NiMH/LiPo batteries, drawing minimal USB current (~100mA each).

---

## 4. Docker Setup

### Prerequisites
- JetPack 6 installed on Jetson
- Docker + NVIDIA Container Runtime configured
- Clone this repo to `~/ros2_robot/`

### Setup & Build
```bash
cd ~/ros2_robot
docker compose up -d
docker exec -it jetson_bot bash
```

---

## 5. Running the Robot

### Start the Stack
```bash
cd ~/ros2_robot
docker compose up -d
docker exec -it jetson_bot bash
source /opt/ros/humble/setup.bash
source /root/ros2_ws/install/setup.bash
ros2 launch robot_control slam_ai_explore.launch.py
```

### Run Standalone Arm Pick-and-Place (Verified "working grasp" Pipeline)
```bash
docker exec -it jetson_bot_vila bash
cd /root/ros2_ws
python3 scripts/arm_picker.py
```

---

## 6. Exploration & Semantic Layers

### State Machine Controller
The exploration process relies on a robust state machine (`exploration_controller.py`):
- **`STATE_HALLWAY`**: Strict parallel alignment and centering using PD controllers.
- **`STATE_ROOM_PERIMETER`**: Strictly follow a single wall at a set distance to map the room outline.
- **`STATE_CROSSING`**: Drive across open spaces to find new frontiers.

### Semantic Mapping (Gemma 3 4B & Topological Scene Graph)
While the robot traces specific rooms (during `STATE_ROOM_PERIMETER`), the camera captures frames (`160×120` for fast inference):
1. Frames are fed to **Gemma 3 4B** (`ai_navigator.py` via Ollama) and `topological_scene_graph_node.py` to classify the semantic meaning of the area (e.g., "Bedroom", "Kitchen").
2. The system aggregates these labels into `SceneGraphDB` (SQLite) with consensus tagging.
3. Once consensus is reached, the 2D map generated by SLAM Toolbox is annotated with a semantic label and an `[X, Y]` centroid.
4. This enables high-level commands like **"Go to the Bedroom"**, using Nav2 to route the robot directly to the annotated region.

---

## 7. Arm Movements, Visual Servoing & Object Grabbing

The **SO-ARM101 6-DOF (5-DoF + gripper) robotic arm** with wrist-mounted **Intel RealSense D405** executes autonomous pick-and-place (`scripts/arm_picker.py` + `scripts/soarm101_anygrasp_pipeline.py`), validated in a **3D WebGL CAD Simulator** (`scripts/simulate_arm_grasp.py`):
- **Semantic Navigation Integration**: The robot uses semantic maps (`ovmm_supervisor_node.py`) to navigate to the target room and dock at a `0.40 m` standoff.
- **Startup & Memory Safety (Jetson Orin)**: Early `torch.cuda.init()`, `TOKENIZERS_PARALLELISM=false`, and `mallopt` / `PYTORCH_CUDA_ALLOC_CONF` initialization prevent glibc/CUDA heap conflicts before loading YOLO-World v2 and Contact-GraspNet.
- **Perception & Closed-Loop Visual Servoing**:
  1. **Open-Vocab Detection**: **YOLO-World v2** (`yolov8s-worldv2.pt`) detects the target object from the RealSense D405 RGB stream, with optional **Mini-VLM** batch attribute verification and a 3D-space rejection cache.
  2. **Visual Servoing (`align_arm`)**: `ObjectTracker` locks onto the target with EMA smoothing and closed-loop 3-DoF alignment (pan, wrist flex, shoulder lift). Coasting hold frames (`src == "hold"`) dampen velocity (`0.4×`) and cap memory to 8 frames so the arm never drifts into joint limits on dropped detections.
- **Dual-Tier 3D Grasp Synthesis & Analytical 5-DoF IK**:
  1. **Tier 2 AnyGrasp (`soarm101_anygrasp_pipeline.py`)**: Deprojects the masked depth cloud into the base frame via live FK (`T_base_cam = T_base_wrist * T_wrist_cam`), fits the tabletop plane via RANSAC, synthesizes 6-DoF grasps via **Contact-GraspNet** (`K = 2048` points), and solves vectorized 5-DoF IK with dual roll-symmetric hypotheses. For standing upright objects, applies a calibrated **`[15.0, 18.0] mm` asymmetric left pincer clearance** so the stationary right horn clears the object without over-steering; flat/lying objects use `0.0 mm` lateral offset.
  2. **Tier 2 3D PCA Fallback (`analyze_3d_orientation` in `arm_picker.py`)**: If a distant or lying object falls outside the Tier 2 AnyGrasp reach cone, `arm_picker.py` computes 3D PCA orientation, adaptive top-down plunge pitch (`-68°` to `-85°`), horizontal reach-line penetration (`[22, 18, 12, 6, 0] mm`), **$180^\circ$ wrist-roll symmetry normalization** (keeping `target_roll` in the upright `[0°, 165°]` servo branch), and clamped tabletop elevation (`live_table_z >= -208 mm`, `safe_z_b >= -176 mm`) with jaw-droop protection.

---

## 8. Topics Reference

| Topic | Type | Publisher | Subscriber | Description |
|---|---|---|---|---|
| `/scan` | `LaserScan` | ldlidar | exploration_ctrl, slam_toolbox | 360° LiDAR scan |
| `/camera/color/image_raw` | `Image` | realsense2_camera | arm_vision | D405 RGB frames |
| `/camera/depth/image_rect_raw`| `Image` | realsense2_camera | arm_vision | D405 Depth frames |
| `/odom` | `Odometry` | mecanum_odometry | slam_toolbox, nav2 | Wheel odometry |
| `/cmd_vel` | `Twist` | exploration_ctrl, nav2| roboclaw_node | Velocity commands |
| `/ai/semantic_label` | `String` | ai_navigator | map_annotator | Scene label |
| `/ai/room` | `String` | ai_navigator | map_annotator | Inferred room name |
| `/map` | `OccupancyGrid` | slam_toolbox | nav2, scene_graph | 2D SLAM map |

---

## 9. File Structure & Descriptions

```text
ROS2-OpenMVRT1062-Robot-main/
├── docker-compose.yml
├── ros2.Dockerfile
├── entrypoint.sh
├── setup_udev_rules.sh                  # Udev rules for LiDAR, RoboClaws, Arm
├── deploy_jetson_contact_graspnet.sh    # Contact-GraspNet Jetson setup
├── project_roadmap.md
├── README.md
├── calibration/                         # Hand-eye & ChArUco calibration files
├── cgn_pytorch/                         # Contact-GraspNet PyTorch model & utilities
├── maps/                                # Saved 2D SLAM maps
├── models/                              # YOLO-World v2 weights (yolov8s-worldv2.pt)
├── scripts/                             # Standalone manipulation, calibration & simulation
│   ├── arm_picker.py                    # Main pick-and-place state machine (working grasp)
│   ├── soarm101_anygrasp_pipeline.py    # 3-Stage Contact-GraspNet + 5-DoF IK solver
│   ├── arm_reference_poses.yaml         # Calibrated scan_base & stow_base postures
│   ├── jetson_arm.json                  # Feetech servo calibration offsets & limits
│   ├── calibrate_arm.py / calibrate_hand_eye.py / live_joint_angles.py
│   ├── simulate_arm_grasp.py            # 3D WebGL grasp simulator
│   └── test_pipeline_phone.py           # Offline pipeline scenario verification
└── src/
    ├── arm_manipulation/                # ROS2 arm driver, kinematics, detection, pick/place
    │   └── arm_manipulation/
    │       ├── arm_driver_node.py
    │       ├── arm_kinematics.py
    │       ├── detection_node.py
    │       ├── hand_eye_tf_broadcaster.py
    │       ├── pick_place_node.py
    │       └── skill_registry.py
    ├── jetson_bot_slam/                 # Motor drivers, odometry, SLAM & URDF
    │   └── jetson_bot_slam/
    │       ├── roboclaw_node.py         # Closed-loop velocity control for Dual RoboClaws
    │       ├── roboclaw_driver.py
    │       └── mecanum_odometry_node.py # 1440-TPR quadrature mecanum odometry
    └── robot_control/                   # Exploration, Gemma 3 4B semantic mapping & OVMM
        └── robot_control/
            ├── exploration_controller.py
            ├── ai_navigator.py          # Gemma 3 4B (Ollama) semantic room labeller
            ├── topological_scene_graph_node.py
            └── ovmm_supervisor_node.py  # 5-Layer OVMM orchestrator
```
