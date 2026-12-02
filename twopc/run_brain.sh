#!/usr/bin/env bash
# THE MAIN PC: planning, cuMotion, the camera relay, the octomap, the LiDAR bridge, the boot walk
# (robot/brain.launch.py). The USB PC first (twopc/run_io.sh there), then this; then the web GUI
# as always (native/run_web_gui.sh -- it joins the USB PC by itself while twopc/two_pc.env exists).
#
#   twopc/run_brain.sh
#   twopc/run_brain.sh use_rviz:=false lidar:=off
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${WS}/native/setup.bash" > /dev/null
# shellcheck disable=SC1091
source "${DIR}/env.sh"                            # again: setup.bash may have been active already
if [[ "${TWO_PC_ROLE:-}" != "brain" ]]; then
    echo "error: this PC is not the main PC (BRAIN_IP in twopc/two_pc.env is not one of its addresses)." >&2
    exit 1
fi
# move_group's depth octomap updater needs an X display (freeglut), as in run_launch_everything.sh
if [[ -z "${DISPLAY:-}" ]]; then
    echo "error: DISPLAY is not set: run this from the desktop session (the octomap needs it)." >&2
    exit 1
fi
if ! timeout 3 ping -c 1 -W 2 "${TWO_PC_PEER}" > /dev/null 2>&1; then
    echo "warning: the USB PC (${TWO_PC_PEER}) does not answer a ping: no arms, camera or LiDAR" \
         "until it does." >&2
fi
"${WS}/native/clean_dds_shm.sh" || true
exec ros2 launch "${WS}/robot/brain.launch.py" "$@"
