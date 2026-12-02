#!/usr/bin/env bash
# ONCE, ON EACH PC of the two-PC setup that runs ROS (the main PC; beast while it is the
# receiver too). Asks for the sudo password. Network buffers for the camera's pictures
# (twopc/sysctl-60-ros-two-pc.conf) -- the kernel's default ~200 KB loses frames.
#
#   twopc/setup_brain_pc.sh
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
sudo install -m 0644 "${DIR}/sysctl-60-ros-two-pc.conf" /etc/sysctl.d/60-ros-two-pc.conf
sudo sysctl --system > /dev/null
sysctl net.core.rmem_max net.core.wmem_max
timedatectl show -p NTPSynchronized --value | grep -q yes \
    && echo "clock: on network time (good: both PCs must agree)" \
    || echo "clock: NOT on network time -- turn it on: sudo timedatectl set-ntp true"
