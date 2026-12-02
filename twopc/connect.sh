#!/usr/bin/env bash
# ON THE MAIN PC: find a robot's receiver PC by its ID (its beacon, UDP 47600) and connect this
# PC to it: its address and ROS domain go into twopc/generated/target.env, which every new
# terminal / tool that sources native/setup.bash then uses. Only that robot's PC is talked to.
#
#   twopc/connect.sh                 # the ROBOT_ID in twopc/brain.env
#   twopc/connect.sh c60000002       # another robot
#   twopc/connect.sh --list          # every robot that answers
#   twopc/connect.sh --off           # disconnect: ROS on this PC only again
# Already-open terminals keep their old settings: open a new one (or source native/setup.bash).
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
TARGET="${DIR}/generated/target.env"
[[ -f "${DIR}/brain.env" ]] && { set -a; source "${DIR}/brain.env"; set +a; }
export NET_IFACE="${NET_IFACE:-wlo1}" BEACON_PORT="${BEACON_PORT:-47600}"

case "${1:-}" in
    --off)  rm -f "${TARGET}"; echo "disconnected: new terminals use ROS on this PC only"; exit 0 ;;
    --list) exec /usr/bin/python3 "${DIR}/find_robots.py" ;;
    --scan) exec /usr/bin/python3 "${DIR}/find_robots.py" --scan ;;
esac
ID="${1:-${ROBOT_ID:-}}"
[[ -n "${ID}" ]] || { echo "which robot? twopc/connect.sh <ID> (or ROBOT_ID in twopc/brain.env)" >&2; exit 2; }

if ! /usr/bin/python3 "${DIR}/find_robots.py" --id "${ID}" --env "${TARGET}"; then
    echo "not connected to ${ID}" >&2
    exit 1
fi
echo "connected to ${ID}: new terminals / tools on this PC drive that robot (twopc/connect.sh --off: undo)"
