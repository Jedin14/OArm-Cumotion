#!/usr/bin/env bash
# THE RECEIVER (the robot's PC, USB / CAN plugged in; for now beast): the arms' motors, the D455,
# the L2, the vacuum, and the beacon that lets the main PC find this robot by its ID
# (robot/io.launch.py, settings in twopc/robot.env). Start this first, then twopc/run_brain.sh on
# the main PC.
#
#   twopc/run_io.sh
#   twopc/run_io.sh lidar:=off vacuum:=false
#   twopc/run_io.sh fake:=true camera:=false lidar:=off vacuum:=false    # no hardware
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"

if [[ -d "${WS}/native/root" ]]; then           # beast: its native env has everything
    # shellcheck disable=SC1091
    source "${WS}/native/setup.bash" > /dev/null
else                                            # a dedicated receiver PC: apt ROS + twopc/install
    # shellcheck disable=SC1091
    source "${DIR}/io_env.sh" > /dev/null
fi
export TWO_PC_ROLE=io
# shellcheck disable=SC1091
source "${DIR}/env.sh" || exit 1
if [[ ! -e /workspaces/isaac_ros-dev ]]; then
    echo "error: /workspaces/isaac_ros-dev is missing (the URDF names the gains files by it):" >&2
    echo "  sudo mkdir -p /workspaces && sudo ln -s '${WS}' /workspaces/isaac_ros-dev" >&2
    exit 1
fi
"${WS}/native/clean_dds_shm.sh" || true           # shared-memory files left by dead ROS processes
exec ros2 launch "${WS}/robot/io.launch.py" "$@"
