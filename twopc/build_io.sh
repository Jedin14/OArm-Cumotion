#!/usr/bin/env bash
# ON THE USB PC: build the hardware packages (and nothing else) into twopc/install.
#   openarm_can, openarm_hardware (the motor driver), openarm_description (the URDF),
#   openarm_bringup (the controllers), l2_driver (the L2; x86_64 or aarch64)
# The camera's driver comes from apt (ros-humble-realsense2-camera, twopc/setup_io_pc.sh).
#   twopc/build_io.sh                      # extra colcon arguments are passed on
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u
cd "${WS}"
colcon build \
    --base-paths src/openarm_can src/openarm_ros2/openarm_hardware \
                 src/openarm_ros2/openarm_bringup src/openarm_description \
                 4D_lidar/src/l2_driver \
    --build-base "${DIR}/build" --install-base "${DIR}/install" \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    "$@"
echo "built into ${DIR}/install"
