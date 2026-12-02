#!/usr/bin/env bash
# ONCE, ON THE MAIN PC (beast). Asks for the sudo password.
#   * network buffers for the camera's pictures (twopc/sysctl-60-ros-two-pc.conf)
#   * this PC's clock served to the USB PC (chrony), so both PCs stamp with the same time
#
#   twopc/setup_brain_pc.sh
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
step() { echo; echo "== $*"; }

# shellcheck disable=SC1091
source "${DIR}/two_pc.env"

step "network buffers for the camera's pictures"
sudo install -m 0644 "${DIR}/sysctl-60-ros-two-pc.conf" /etc/sysctl.d/60-ros-two-pc.conf
sudo sysctl --system > /dev/null
sysctl net.core.rmem_max

step "chrony: this PC keeps internet time when it has it and serves its clock to ${IO_IP}"
if ! command -v chronyd > /dev/null; then
    sudo apt-get install -y chrony             # replaces systemd-timesyncd
fi
sudo mkdir -p /etc/chrony/conf.d
grep -q '^confdir /etc/chrony/conf.d' /etc/chrony/chrony.conf \
    || echo 'confdir /etc/chrony/conf.d' | sudo tee -a /etc/chrony/chrony.conf > /dev/null
printf 'allow %s\nlocal stratum 10\n' "${IO_IP}" | sudo tee /etc/chrony/conf.d/two-pc.conf > /dev/null
sudo systemctl restart chrony
sleep 2
chronyc tracking | sed -n '1,4p' || true

echo
echo "main PC ready. On the USB PC: twopc/setup_io_pc.sh (once), then twopc/run_io.sh"
