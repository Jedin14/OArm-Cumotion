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
# The NVIDIA driver updated without a reboot (2026-12-04 on the main PC): cuMotion can't build or
# load its CUDA kernels ("Unknown CUDA arch (Failed to initialize NVML: Driver/library version
# mismatch)") and move_group dies in OpenGL (X_GLXCreateNewContext BadValue). Only a reboot fixes it.
if command -v nvidia-smi > /dev/null; then
    nv="$(timeout 15 nvidia-smi -L 2>&1 || true)"
    if grep -qi 'mismatch' <<< "${nv}"; then
        echo "error: the NVIDIA driver and its library differ (the driver was updated, this PC was" >&2
        echo "  not rebooted since): cuMotion and move_group can't start. Reboot this PC, then run this again." >&2
        echo "  nvidia-smi: $(head -1 <<< "${nv}")" >&2
        exit 1
    fi
fi
"${WS}/native/clean_dds_shm.sh" || true
exec ros2 launch "${WS}/robot/brain.launch.py" "$@"
