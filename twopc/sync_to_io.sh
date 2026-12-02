#!/usr/bin/env bash
# ON THE MAIN PC: copy what the USB PC needs (and only that) to it over ssh, then rebuild there.
# Run it after the first setup and whenever one of these changed on the main PC: the URDF
# (the calibration tools rewrite it), the motors' gains files, the motor driver, the hardware
# scripts -- then restart twopc/run_io.sh on the USB PC.
#
#   twopc/sync_to_io.sh              # copy + rebuild
#   twopc/sync_to_io.sh --no-build   # copy only
#   twopc/sync_to_io.sh --dry-run    # list what would be copied
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"
BUILD=1
RSYNC_OPTS=()
for a in "$@"; do
    case "${a}" in
        --no-build) BUILD=0 ;;
        --dry-run)  BUILD=0; RSYNC_OPTS+=(--dry-run --itemize-changes) ;;
        *) echo "unknown option ${a}" >&2; exit 2 ;;
    esac
done

# shellcheck disable=SC1091
source "${DIR}/two_pc.env"
: "${IO_SSH:?IO_SSH is not set in twopc/two_pc.env}" "${IO_WS:?IO_WS is not set in twopc/two_pc.env}"

# everything the USB PC runs or builds -- nothing of the planning, perception or GUI side
PATHS=(
    src/openarm_can                          # the CAN library
    src/openarm_ros2/openarm_hardware        # the motor driver (ros2_control plugin)
    src/openarm_ros2/openarm_bringup         # the controllers' yaml
    src/openarm_description                  # the URDF (ros2_control's joints, the hand's weight)
    4D_lidar/src/l2_driver                   # the L2's driver
    4D_lidar/src/l2_perception/config/l2.yaml
    robot/io.launch.py robot/bringup_common.py robot/can_setup.py robot/sudoers-openarm-can
    robot/camera_watchdog.py
    app/vacuum_bridge.py
    calibration/motor_gains_left.yaml calibration/motor_gains_right.yaml
    native/clean_dds_shm.sh
    twopc
)
cd "${WS}"
for p in "${PATHS[@]}"; do
    [[ -e "${p}" ]] || { echo "error: ${p} is missing here" >&2; exit 1; }
done

ssh -o ConnectTimeout=5 "${IO_SSH}" "mkdir -p '${IO_WS}'"
rsync -aR --delete "${RSYNC_OPTS[@]}" \
    --exclude='__pycache__/' --exclude='*.pyc' --exclude='*.bak*' --exclude='*.before_*' \
    --exclude='/twopc/build/' --exclude='/twopc/install/' --exclude='/twopc/log/' \
    --exclude='/twopc/generated/' \
    --exclude='build/' --exclude='install/' --exclude='log/' \
    "${PATHS[@]}" "${IO_SSH}:${IO_WS}/"
echo "copied to ${IO_SSH}:${IO_WS}"

if (( BUILD )); then
    echo "building on the USB PC (twopc/build_io.sh) ..."
    ssh -o ConnectTimeout=5 "${IO_SSH}" "'${IO_WS}/twopc/build_io.sh'"
    echo "done: restart twopc/run_io.sh on the USB PC if it is running"
fi
