#!/usr/bin/env bash
# THE MAIN PC: finds the robot's receiver PC by its ID, connects to it, and starts planning,
# cuMotion, the camera (compressed over Wi-Fi), the octomap, the LiDAR bridge, the boot walk
# (robot/brain.launch.py). The receiver first (twopc/run_io.sh there), then this, then the web GUI
# as always (native/run_web_gui.sh: it joins the same robot).
#
#   twopc/run_brain.sh                         # the ROBOT_ID in twopc/brain.env
#   twopc/run_brain.sh c60000002               # another robot
#   twopc/run_brain.sh c60000001 use_rviz:=false lidar:=off
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"
ID=""
if [[ -n "${1:-}" && "${1}" != *":="* && "${1}" != -* ]]; then
    ID="$1"
    shift
fi

"${DIR}/connect.sh" ${ID:+"${ID}"} || exit 1
# shellcheck disable=SC1091
source "${WS}/native/setup.bash" > /dev/null
export TWO_PC_ROLE=brain
# shellcheck disable=SC1091
source "${DIR}/env.sh" || exit 1                  # again: setup.bash may have been active already
# move_group's depth octomap updater needs an X display (freeglut), as in run_launch_everything.sh
if [[ -z "${DISPLAY:-}" ]]; then
    echo "error: DISPLAY is not set: run this from the desktop session (the octomap needs it)." >&2
    exit 1
fi
"${WS}/native/clean_dds_shm.sh" || true
exec ros2 launch "${WS}/robot/brain.launch.py" "$@"
