#!/usr/bin/env bash
# THE TWO-PC LINK, checked from either PC (only looks; changes nothing): the robot's beacon
# answers, both clocks agree, the network buffers are big enough, the other PC's ROS nodes are
# seen and the motors' / camera's / LiDAR's messages arrive.
#
#   twopc/check.sh           # the main PC when connected (twopc/connect.sh), else the receiver
#   twopc/check.sh --io      # check as the receiver
set -o pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"
bad=0
say()  { printf '  %-7s %s\n' "$1" "$2"; }
fail() { say "PROBLEM" "$1"; bad=1; }

role=brain
[[ "${1:-}" == "--io" || ! -f "${DIR}/generated/target.env" ]] && role=io
if [[ -d "${WS}/native/root" ]]; then
    # shellcheck disable=SC1091
    source "${WS}/native/setup.bash" > /dev/null 2>&1 || true
else
    # shellcheck disable=SC1091
    source "${DIR}/io_env.sh" > /dev/null || exit 1
fi
export TWO_PC_ROLE="${role}"
# shellcheck disable=SC1091
source "${DIR}/env.sh" || exit 1
echo "== this PC: $( [[ ${role} == brain ]] && echo "main PC -> robot ${ROBOT_ID}" || echo "receiver ${ROBOT_ID}" )" \
     "on ${NET_IFACE} ${TWO_PC_SELF}, ROS domain ${ROS_DOMAIN_ID}"

echo "== beacon"
# the main PC asks its robot; the receiver asks itself (is its beacon answering?)
if line="$(/usr/bin/python3 "${DIR}/find_robots.py" --id "${ROBOT_ID}" --port "${BEACON_PORT:-47600}" \
            --iface "${NET_IFACE}")"; then
    say ok "${line}"
    off="$(sed -n 's/.*clock \(-\?[0-9.]*\) ms off.*/\1/p' <<< "${line}")"
    if [[ "${role}" == brain && -n "${off}" ]]; then
        if awk -v o="${off}" 'BEGIN{exit !(o < 20 && o > -20)}'; then
            say ok "clocks agree within ${off} ms"
        else
            fail "the robot's clock is ${off} ms off this one: both PCs need network time (timedatectl)"
        fi
    fi
else
    [[ -n "${line}" ]] || line="no answer from the beacon of ${ROBOT_ID} (is twopc/run_io.sh running there?)"
    fail "${line}"
fi

echo "== network"
rmem="$(cat /proc/sys/net/core/rmem_max)"
if (( rmem >= 8388608 )); then
    say ok "socket buffers up to $(( rmem / 1048576 )) MB"
else
    fail "socket buffers only ${rmem} bytes: twopc/setup_*_pc.sh (sysctl) -- camera frames get lost"
fi
speed="$(cat "/sys/class/net/${NET_IFACE}/speed" 2> /dev/null)"
wifi="$(nmcli -t -f IN-USE,SSID,SIGNAL,RATE dev wifi list ifname "${NET_IFACE}" --rescan no 2> /dev/null \
        | awk -F: '$1 == "*" {print "Wi-Fi " $2 ", signal " $3 " %, " $4}')"
if [[ -n "${wifi}" ]]; then
    say info "${wifi} (the camera needs ~30 Mbit/s of it)"
elif [[ "${speed}" =~ ^[0-9]+$ ]]; then
    say info "${NET_IFACE} at ${speed} Mbit/s"
fi
timedatectl show -p NTPSynchronized --value 2> /dev/null | grep -q yes \
    && say ok "this PC's clock is on network time" \
    || fail "this PC's clock is not on network time (timedatectl)"

echo "== ROS"
timeout -k 3 30 python3 "${DIR}/check_ros.py" "${role}" "${TWO_PC_LINK:-wifi}" || bad=1

echo
if (( bad )); then echo "something needs a look (PROBLEM / MISSING / SLOW above)"; exit 1; fi
echo "all good"
