#!/usr/bin/env bash
# Copy what a dedicated receiver PC needs (and only that) to it over ssh, then rebuild there.
# Run it from the PC that has the workspace you edit, after the first setup and whenever one of
# these changed: the URDF (the calibration tools rewrite it), the motors' gains files, the motor
# driver, the hardware scripts -- then restart twopc/run_io.sh there. Its twopc/robot.env (its ID)
# is never overwritten.
#
#   twopc/sync_to_io.sh mr@10.71.172.50                    # copy + rebuild (its ~/workspaces/isaac_ros-dev)
#   twopc/sync_to_io.sh mr@10.71.172.50 /path/to/ws --no-build
#   twopc/sync_to_io.sh mr@10.71.172.50 --dry-run          # list what would be copied
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"
DEST="${1:?usage: twopc/sync_to_io.sh user@host [remote workspace] [--no-build|--dry-run]}"
shift
IO_WS='workspaces/isaac_ros-dev'        # relative: in the remote home
[[ -n "${1:-}" && "${1}" != --* ]] && { IO_WS="$1"; shift; }
IO_SSH="${DEST}"
BUILD=1
RSYNC_OPTS=()
for a in "$@"; do
    case "${a}" in
        --no-build) BUILD=0 ;;
        --dry-run)  BUILD=0; RSYNC_OPTS+=(--dry-run --itemize-changes) ;;
        *) echo "unknown option ${a}" >&2; exit 2 ;;
    esac
done

# everything the receiver runs or builds -- nothing of the planning, perception or GUI side
PATHS=(
    src/openarm_can                          # the CAN library
    src/openarm_ros2/openarm_hardware        # the motor driver (ros2_control plugin)
    src/openarm_ros2/openarm_bringup         # the controllers' yaml
    src/openarm_description                  # the URDF (ros2_control's joints, the hand's weight)
    4D_lidar/src/l2_driver                   # the L2's driver
    4D_lidar/src/l2_perception/config/l2.yaml
    robot/io.launch.py robot/bringup_common.py robot/can_setup.py robot/sudoers-openarm-can
    robot/camera_watchdog.py robot/robot_beacon.py robot/net_image.py robot/domain_bridge.py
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
    --exclude='/twopc/generated/' --exclude='/twopc/robot.env' --exclude='/twopc/brain.env' \
    --exclude='build/' --exclude='install/' --exclude='log/' \
    "${PATHS[@]}" "${IO_SSH}:${IO_WS}/"
echo "copied to ${IO_SSH}:${IO_WS}"

if (( BUILD )); then
    echo "building on the receiver (twopc/build_io.sh) ..."
    ssh -o ConnectTimeout=5 "${IO_SSH}" "'${IO_WS}/twopc/build_io.sh'"
    echo "done: restart twopc/run_io.sh there if it is running"
fi
