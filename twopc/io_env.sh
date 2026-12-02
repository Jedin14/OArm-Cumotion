# Sourced, not run: a dedicated receiver PC's ROS environment (no native/ env, no GPU stack):
# ROS 2 Humble from apt + this workspace's hardware packages (twopc/build_io.sh). The network
# settings come after it (TWO_PC_ROLE=io source twopc/env.sh; twopc/run_io.sh does both).
_IO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
if [[ -f "${_IO_DIR}/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "${_IO_DIR}/install/setup.bash"
else
    echo "io: twopc/install is missing: run twopc/build_io.sh first" >&2
fi
unset _IO_DIR
