# Sourced, not run: the USB PC's ROS environment (it has no native/ env, no GPU stack).
#   ROS 2 Humble from apt + this workspace's hardware packages (twopc/build_io.sh) + the two-PC
#   network settings (twopc/env.sh).
_IO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
if [[ -f "${_IO_DIR}/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "${_IO_DIR}/install/setup.bash"
else
    echo "io: twopc/install is missing: run twopc/build_io.sh first" >&2
fi
# shellcheck disable=SC1091
source "${_IO_DIR}/env.sh"
unset _IO_DIR
