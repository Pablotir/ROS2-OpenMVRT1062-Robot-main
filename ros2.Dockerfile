# ──────────────────────────────────────────────────────────────────────────────
# ros2.Dockerfile — Custom robot image built on top of dustynv/nano_llm
# ──────────────────────────────────────────────────────────────────────────────
# Bakes in all apt packages and the built workspace so the container is
# ready to launch immediately on every `docker compose up` — no setup needed.
#
# Build (on Jetson, run once or after dependency changes):
#   docker compose build
#
# Run:
#   docker compose up -d
#   docker exec -it jetson_bot_vila bash
#   ros2 launch jetson_bot_slam ai_slam_explore.launch.py

FROM dustynv/nano_llm:humble-r36.3.0

ARG DEBIAN_FRONTEND=noninteractive

# ── Configure clean official PyPI mirror ─────────────────────────────────────
ENV PIP_INDEX_URL=https://pypi.org/simple
RUN rm -f /etc/pip.conf /root/.pip/pip.conf /root/.config/pip/pip.conf 2>/dev/null || true && \
    mkdir -p /root/.pip && \
    printf "[global]\nindex-url = https://pypi.org/simple\ntrusted-host = pypi.org files.pythonhosted.org\n" > /root/.pip/pip.conf && \
    cp /root/.pip/pip.conf /etc/pip.conf

# ── Fix ROS2 GPG key ──────────────────────────────────────────────────────────
RUN rm -f /usr/share/keyrings/ros-archive-keyring.gpg && \
    curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        | gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg

# ── Fix broken packages from nano_llm base ────────────────────────────────────
RUN dpkg --configure -a 2>/dev/null || true && \
    apt-get install -f -y 2>/dev/null || true

# ── Install ROS2 Humble packages ──────────────────────────────────────────────
# Note: nano_llm ships OpenCV 4.8.1 (custom). Ubuntu apt has 4.5.4.
# We use --force-overwrite for header conflicts.
# cv-bridge / image-proc / vision-opencv are excluded — they need libopencv-dev
# (4.5.4) which conflicts. Not needed without camera; add back later if needed.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        -o Dpkg::Options::="--force-overwrite" \
        python3-serial \
        python3-colcon-common-extensions \
        ros-humble-teleop-twist-keyboard \
        ros-humble-teleop-twist-joy \
        usbutils \
        v4l-utils \
        udev \
        ros-humble-slam-toolbox \
        ros-humble-xacro \
        ros-humble-robot-state-publisher \
        ros-humble-joint-state-publisher \
        ros-humble-tf2 \
        ros-humble-tf2-ros \
        ros-humble-tf2-geometry-msgs \
        ros-humble-navigation2 \
        ros-humble-nav2-bringup \
        ros-humble-nav2-msgs \
        ros-humble-nav2-costmap-2d \
        ros-humble-visualization-msgs \
        ros-humble-vision-msgs \
        ros-humble-diagnostic-updater \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ────────────────────────────────────────────────────────
RUN pip3 install --no-cache-dir -i https://pypi.org/simple/ pyserial pillow "numpy<2.0.0,>=1.24.4"

# ── Build librealsense2 from source (V4L2 kernel backend) ────────────────────
# No apt package for ARM64 JetPack 6.
# Pinned to v2.58.3 — must match realsense-ros tag 4.58.1 below.
# NOTE: FORCE_RSUSB_BACKEND=false → uses V4L2/uvcvideo kernel driver.
#       RSUSB backend causes "double free or corruption" heap crash on ARM64
#       Jetson because libusb and the kernel uvcvideo driver both try to claim
#       the same USB interfaces simultaneously.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libssl-dev libusb-1.0-0-dev pkg-config libgtk-3-dev \
        libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev && \
    git clone --depth 1 --branch v2.58.3 https://github.com/IntelRealSense/librealsense.git /tmp/librealsense && \
    mkdir /tmp/librealsense/build && cd /tmp/librealsense/build && \
    cmake .. \
        -DBUILD_PYTHON_BINDINGS:bool=true \
        -DPYTHON_EXECUTABLE=$(which python3) \
        -DFORCE_RSUSB_BACKEND=false \
        -DBUILD_EXAMPLES=false \
        -DBUILD_GRAPHICAL_EXAMPLES=false \
        -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc) && make install && \
    find /tmp/librealsense/build -name "pyrealsense2*.so" -exec cp {} $(python3 -c 'import site; print(site.getsitepackages()[0])')/ \; && \
    find /tmp/librealsense/build -name "pyrsutils*.so" -exec cp {} $(python3 -c 'import site; print(site.getsitepackages()[0])')/ \; 2>/dev/null || true && \
    ldconfig && \
    cd / && rm -rf /tmp/librealsense && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ── Install LeRobot for SO-ARM101 (Python 3.10 LTS tag v0.4.0) ────────────────
RUN pip3 install --no-cache-dir -i https://pypi.org/simple "setuptools<70.0.0" "wheel<0.44.0" "numpy<2.0.0,>=1.24.4" && \
    pip3 install --no-cache-dir -i https://pypi.org/simple einops draccus "huggingface-hub>=0.20.0" safetensors feetech-servo-sdk && \
    git clone --depth 1 -b v0.4.0 https://github.com/huggingface/lerobot.git /opt/lerobot && \
    cd /opt/lerobot && \
    pip3 install --no-cache-dir -i https://pypi.org/simple --no-deps -e .

# ── Install Ultralytics & SmolVLM2 Transformers (Keep NumPy 1.x ABI) ───────────
RUN pip3 install --no-cache-dir -i https://pypi.org/simple ultralytics ftfy "git+https://github.com/ultralytics/CLIP.git" && \
    pip3 install --no-cache-dir -i https://pypi.org/simple "transformers>=4.49.0,<4.52.0" num2words "numpy<2.0.0,>=1.24.4"

# ── Clone external ROS2 packages ──────────────────────────────────────────────
# realsense-ros 4.58.1 is the exact ROS wrapper for librealsense2 v2.58.3
RUN mkdir -p /root/ros2_ws/src && \
    cd /root/ros2_ws/src && \
    git clone https://github.com/ldrobotSensorTeam/ldlidar_stl_ros2.git && \
    git clone --depth 1 --branch 4.58.1 https://github.com/IntelRealSense/realsense-ros.git

# ── Copy robot workspace source ────────────────────────────────────────────────
COPY ./src /root/ros2_ws/src

# ── Build the workspace ────────────────────────────────────────────────────────
# Excluded:
#   multirobot_map_merge — blocked by OpenCV 4.8.1 vs 4.5.4 header conflict
#   explore_lite_msgs    — requires rosidl_generator_rs (Rust), not in this container
#   explore_lite         — depends on explore_lite_msgs
SHELL ["/bin/bash", "-lc"]
RUN source /opt/ros/install/setup.bash && \
    source /opt/ros/humble/setup.bash && \
    cd /root/ros2_ws && \
    colcon build --symlink-install \
        --cmake-args -DCMAKE_BUILD_TYPE=Release \
        --packages-ignore multirobot_map_merge explore_lite_msgs explore_lite

# ── Write source_all.bash and add to .bashrc ──────────────────────────────────
RUN cat > /root/ros2_ws/source_all.bash << 'EOF'
#!/bin/bash
# Source all ROS2 layers in the correct order.
# nano_llm: ROS2 CLI at /opt/ros/install, Humble packages at /opt/ros/humble
source /opt/ros/install/setup.bash
source /opt/ros/humble/setup.bash
source /root/ros2_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
EOF
RUN chmod +x /root/ros2_ws/source_all.bash && \
    echo 'source /root/ros2_ws/source_all.bash' >> /root/.bashrc && \
    echo 'cd /root/ros2_ws' >> /root/.bashrc

# ── Default working directory (shown in prompt and docker exec) ────────────────
WORKDIR /root/ros2_ws

# ── Entrypoint ─────────────────────────────────────────────────────────────────
COPY ./entrypoint.sh /root/ros2_ws/entrypoint.sh
RUN chmod +x /root/ros2_ws/entrypoint.sh
ENTRYPOINT ["/root/ros2_ws/entrypoint.sh"]
CMD ["bash"]
