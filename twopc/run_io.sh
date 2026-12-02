#!/usr/bin/env bash
# THE USB / CAN PC: the arms' motors, the D455, the L2 and the vacuum (robot/io.launch.py).
# Start this first, then twopc/run_brain.sh on the main PC.
#
#   twopc/run_io.sh
#   twopc/run_io.sh lidar:=off vacuum:=false
#   twopc/run_io.sh fake:=true camera:=false lidar:=off vacuum:=false    # no hardware
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${DIR}/io_env.sh"
if [[ "${TWO_PC_ROLE:-}" != "io" ]]; then
    echo "error: this PC is not the USB PC (IO_IP in twopc/two_pc.env is not one of its addresses)." >&2
    exit 1
fi
if [[ ! -e /workspaces/isaac_ros-dev ]]; then
    echo "error: /workspaces/isaac_ros-dev is missing (the URDF names the gains files by it):" >&2
    echo "  sudo mkdir -p /workspaces && sudo ln -s '${WS}' /workspaces/isaac_ros-dev" >&2
    exit 1
fi
"${WS}/native/clean_dds_shm.sh" || true           # shared-memory files left by dead ROS processes
exec ros2 launch "${WS}/robot/io.launch.py" "$@"
