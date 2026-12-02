#!/usr/bin/env bash
# THE LINK BETWEEN THE TWO PCs, checked from either one (only looks; changes nothing):
#   the other PC answers, the cable is gigabit, the network buffers are big enough, both clocks
#   agree, the other PC's ROS nodes are seen and the motors' / camera's / LiDAR's messages arrive.
#
#   twopc/check.sh
set -o pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"
bad=0
say()  { printf '  %-7s %s\n' "$1" "$2"; }
fail() { say "PROBLEM" "$1"; bad=1; }

if [[ -d "${WS}/native/root" ]]; then             # the main PC's native env
    # shellcheck disable=SC1091
    source "${WS}/native/setup.bash" > /dev/null || true
fi
if [[ -z "${ROS_DISTRO:-}" ]]; then
    # shellcheck disable=SC1091
    source "${DIR}/io_env.sh" > /dev/null || exit 1
fi
if [[ -z "${TWO_PC_ROLE:-}" ]]; then
    # shellcheck disable=SC1091
    source "${DIR}/env.sh" || exit 1
fi
[[ -n "${TWO_PC_ROLE:-}" ]] || { echo "neither of twopc/two_pc.env's addresses is on this PC"; exit 1; }

echo "== network"
if out="$(ping -c 3 -i 0.3 -W 1 "${TWO_PC_PEER}" 2>&1)"; then
    say ok "the other PC ${TWO_PC_PEER} answers ($(tail -1 <<< "${out}" | awk -F/ '{print $5}') ms)"
else
    fail "the other PC ${TWO_PC_PEER} does not answer a ping"
fi
iface="$(ip -4 -o addr show | awk -v ip="${TWO_PC_SELF}" '{split($4, a, "/"); if (a[1] == ip) print $2}')"
speed="$(cat "/sys/class/net/${iface}/speed" 2>/dev/null || echo '?')"
if [[ "${speed}" =~ ^[0-9]+$ ]] && (( speed >= 1000 )); then
    say ok "${iface} at ${speed} Mbit/s"
else
    fail "${iface} at ${speed} Mbit/s: the camera's pictures need a gigabit link (~300 Mbit/s)"
fi
rmem="$(cat /proc/sys/net/core/rmem_max)"
if (( rmem >= 8388608 )); then
    say ok "socket buffers up to $(( rmem / 1048576 )) MB"
else
    fail "socket buffers only ${rmem} bytes: twopc/setup_*_pc.sh (sysctl) -- pictures will be lost"
fi

echo "== clock"
if [[ "${TWO_PC_ROLE}" == brain ]]; then
    best=""
    for _ in 1 2 3 4 5; do
        t0="$(date +%s.%N)"
        r="$(ssh -o BatchMode=yes -o ConnectTimeout=3 "${IO_SSH}" 'date +%s.%N' 2>/dev/null)" || break
        t1="$(date +%s.%N)"
        line="$(python3 -c "t0,r,t1=$t0,$r,$t1; print(f'{(t1-t0)*1000:.1f} {(r-(t0+t1)/2)*1000:.1f}')")"
        if [[ -z "${best}" ]] || awk -v a="${line%% *}" -v b="${best%% *}" 'BEGIN{exit !(a<b)}'; then
            best="${line}"
        fi
    done
    if [[ -z "${best}" ]]; then
        say "?" "could not ssh to ${IO_SSH} without a password (ssh-copy-id ${IO_SSH}): clock not checked"
    else
        off="${best##* }"
        if awk -v o="${off}" 'BEGIN{exit !(o < 5 && o > -5)}'; then
            say ok "the USB PC's clock is ${off} ms off this one (ssh round trip ${best%% *} ms)"
        else
            fail "the USB PC's clock is ${off} ms off this one: chrony (twopc/setup_*_pc.sh)"
        fi
    fi
else
    if command -v chronyc > /dev/null; then
        say "info" "$(chronyc tracking 2>/dev/null | grep -E '^System time' | sed 's/ *: */: /')"
        chronyc sources 2>/dev/null | grep -q "${BRAIN_IP}" \
            && say ok "chrony follows the main PC (${BRAIN_IP})" \
            || fail "chrony does not use the main PC (${BRAIN_IP}) as a source: twopc/setup_io_pc.sh"
    else
        fail "chrony is not installed: twopc/setup_io_pc.sh"
    fi
fi

echo "== ROS (domain ${ROS_DOMAIN_ID})"
timeout -k 3 30 python3 "${DIR}/check_ros.py" "${TWO_PC_ROLE}" || bad=1

echo
if (( bad )); then echo "something needs a look (PROBLEM / MISSING / SLOW above)"; exit 1; fi
echo "all good"
