# Sourced, not run: THIS TERMINAL joins the robot's ROS network (twopc/GUIDE.md), on any PC.
#
#   source twopc/join.sh                    # beast: as the USB PC; the main PC: the robot that
#                                           # twopc/connect.sh found
#   source twopc/join.sh 10.71.172.103      # also talk to these PCs (TWO_PC_PEERS)
#
# A third PC that only looks (Ubuntu 22.04 + ROS 2 Humble from apt, and this twopc folder):
#   twopc/connect.sh c60000001              # once: finds the robot by its ID
#   source twopc/join.sh <main PC address>  # the main PC too, or you see only the robot's topics
#   ros2 topic list
_join_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_join_peers="$*"
set --                                      # (the files sourced below must not see our arguments)
if [[ -d "${_join_dir}/../native/root" ]]; then
    # shellcheck disable=SC1091
    source "${_join_dir}/../native/setup.bash" > /dev/null 2>&1
elif [[ -f /opt/ros/humble/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
else
    echo "join: no ROS here (native/ or /opt/ros/humble)" >&2
fi
[[ -n "${_join_peers}" ]] && export TWO_PC_PEERS="${_join_peers}"
if [[ -f "${_join_dir}/robot.env" ]]; then
    export TWO_PC_ROLE=io                   # this PC is the robot's (USB) PC
else
    export TWO_PC_ROLE=brain                # the main PC, or a PC that looks
fi
# shellcheck disable=SC1091
source "${_join_dir}/env.sh" && echo "join: this terminal is on the robot's ROS network (ros2 topic list)"
unset _join_dir _join_peers
