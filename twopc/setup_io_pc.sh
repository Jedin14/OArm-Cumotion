#!/usr/bin/env bash
# ONCE, ON A DEDICATED RECEIVER PC (not beast: Ubuntu 22.04 with ROS 2 Humble from apt; x86_64 or
# aarch64). Asks for the sudo password. Run it after twopc/sync_to_io.sh has copied the workspace
# here; then cp twopc/robot.env.example twopc/robot.env and give this robot its own ID and domain.
# Each step says what it does and is skipped when already done.
#
#   twopc/setup_io_pc.sh
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"
ME="$(id -un)"
step() { echo; echo "== $*"; }

[[ -f /opt/ros/humble/setup.bash ]] || {
    echo "ROS 2 Humble is not installed (/opt/ros/humble): docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html"
    exit 1; }

step "packages: ros2_control + controllers, xacro, the RealSense driver, colcon, serial, OpenCV, CAN tools"
sudo apt-get update
sudo apt-get install -y \
    ros-humble-ros2-control ros-humble-ros2-controllers ros-humble-xacro \
    ros-humble-kdl-parser ros-humble-realsense2-camera ros-humble-realsense2-description \
    python3-colcon-common-extensions python3-serial python3-can python3-opencv python3-numpy \
    can-utils rsync curl iw

step "/workspaces/isaac_ros-dev -> ${WS} (the URDF names the motors' gains files by it)"
if [[ ! -e /workspaces/isaac_ros-dev ]]; then
    sudo mkdir -p /workspaces && sudo ln -s "${WS}" /workspaces/isaac_ros-dev
fi
ls -ld /workspaces/isaac_ros-dev

step "CAN without a password: exactly the ip link commands robot/can_setup.py runs, for ${ME}"
tmp="$(mktemp)"
sed "s/^mr ALL=/${ME} ALL=/" "${WS}/robot/sudoers-openarm-can" > "${tmp}"
sudo visudo -cf "${tmp}"
sudo install -m 0440 -o root -g root "${tmp}" /etc/sudoers.d/openarm-can
rm -f "${tmp}"

step "serial ports (the vacuum's ESP32, the L2's adapter): ${ME} in the dialout group"
if ! id -nG "${ME}" | grep -qw dialout; then
    sudo usermod -aG dialout "${ME}"
    echo "   added: log out and in again (or reboot) before twopc/run_io.sh"
fi

step "the D455 readable without root (RealSense udev rules), so its accelerometer works"
if [[ ! -f /etc/udev/rules.d/99-realsense-libusb.rules ]]; then
    sudo curl -fsSL -o /etc/udev/rules.d/99-realsense-libusb.rules \
        https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules
    sudo udevadm control --reload-rules && sudo udevadm trigger
    echo "   unplug the D455 and plug it in again"
fi

step "network buffers for the camera's pictures"
sudo install -m 0644 "${DIR}/sysctl-60-ros-two-pc.conf" /etc/sysctl.d/60-ros-two-pc.conf
sudo sysctl --system > /dev/null
sysctl net.core.rmem_max

step "the clock on network time (both PCs must agree: TF and the motors' joint states)"
sudo timedatectl set-ntp true
timedatectl show -p NTPSynchronized --value

step "build the hardware packages"
"${DIR}/build_io.sh"

echo
echo "receiver ready: twopc/robot.env (its ID), then twopc/run_io.sh   (twopc/check.sh --io checks it)"
