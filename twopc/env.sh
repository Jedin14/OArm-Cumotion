# Sourced, not run: the two-PC ROS network settings (twopc/README.md).
#
#   receiver (the robot's PC, USB / CAN plugged in): TWO_PC_ROLE=io, from twopc/robot.env
#       its ROS domain is its own (ROS_DOMAIN_ID there, one per robot), its address is whatever
#       NET_IFACE (the Wi-Fi) has now
#   main PC (the brain): TWO_PC_ROLE=brain (the default), from twopc/brain.env and
#       twopc/generated/target.env -- the robot twopc/connect.sh found by its ID: its address and
#       its domain. native/setup.bash sources this file while target.env exists.
#
# FastDDS then talks only on NET_IFACE's address, finds the other PC by its address (no multicast
# on the Wi-Fi), keeps shared memory for programs on the same PC (32 MB segments: the default
# 512 KB lost half the camera's frames), and uses camera-sized socket buffers.

_TWOPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_twopc_main() {
    local role="${TWO_PC_ROLE:-brain}" self peers=() domain v a
    case "${role}" in
        io)
            [[ -f "${_TWOPC_DIR}/robot.env" ]] || {
                echo "two-pc: twopc/robot.env is missing: cp twopc/robot.env.example twopc/robot.env" >&2
                return 1; }
            set -a; source "${_TWOPC_DIR}/robot.env"; set +a
            if [[ ! "${ROBOT_ID:-}" =~ ^[A-Za-z0-9_]+$ ]]; then
                echo "two-pc: ROBOT_ID='${ROBOT_ID:-}' in twopc/robot.env: letters, digits, _ only" >&2
                return 1
            fi
            domain="${ROS_DOMAIN_ID:-}"
            ;;
        brain)
            [[ -f "${_TWOPC_DIR}/brain.env" ]] && { set -a; source "${_TWOPC_DIR}/brain.env"; set +a; }
            [[ -f "${_TWOPC_DIR}/generated/target.env" ]] || {
                echo "two-pc: not connected to a robot (twopc/connect.sh <ID>)" >&2
                return 1; }
            set -a; source "${_TWOPC_DIR}/generated/target.env"; set +a
            domain="${ROBOT_DOMAIN:-}"
            ;;
        *) echo "two-pc: TWO_PC_ROLE=${role}? (io or brain)" >&2; return 1 ;;
    esac
    if [[ ! "${domain}" =~ ^[0-9]+$ ]] || (( domain > 101 )); then
        echo "two-pc: ROS domain '${domain}' is not 0-101" >&2
        return 1
    fi
    NET_IFACE="${NET_IFACE:-wlo1}"
    self="$(ip -4 -o addr show dev "${NET_IFACE}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)"
    if [[ -z "${self}" ]]; then
        echo "two-pc: ${NET_IFACE} has no address (Wi-Fi off? NET_IFACE in twopc/*.env?)" >&2
        return 1
    fi
    peers=("${self}")
    if [[ "${role}" == brain ]]; then
        [[ "${ROBOT_IP:-}" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || {
            echo "two-pc: ROBOT_IP='${ROBOT_IP:-}' in twopc/generated/target.env" >&2; return 1; }
        [[ "${ROBOT_IP}" != "${self}" ]] && peers+=("${ROBOT_IP}")
    fi
    # TWO_PC_PEERS (2026-12-03): more PCs to talk to, e.g. a third PC that only looks lists the
    # main PC here as well as the robot, or it sees only the robot's own topics
    for a in ${TWO_PC_PEERS:-}; do
        if [[ ! "${a}" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
            echo "two-pc: TWO_PC_PEERS: '${a}' is not an IPv4 address" >&2
            return 1
        fi
        [[ " ${peers[*]} " == *" ${a} "* ]] || peers+=("${a}")
    done

    mkdir -p "${_TWOPC_DIR}/generated"
    _twopc_xml "${_TWOPC_DIR}/generated/fastdds_${role}.xml" "${self}" "${peers[@]}"
    if [[ "${role}" == io ]]; then
        # the domain bridge also listens to domain 0's devices, which announce by multicast -- on
        # every network of this PC, not only NET_IFACE (2026-12-08: the lift teleop on this PC
        # itself, with a cable plugged in as the default route, was never heard on the Wi-Fi)
        _twopc_xml "${_TWOPC_DIR}/generated/fastdds_io_bridge.xml" "*" "${peers[@]}" 239.255.0.1
    fi

    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export FASTRTPS_DEFAULT_PROFILES_FILE="${_TWOPC_DIR}/generated/fastdds_${role}.xml"
    export ROS_DOMAIN_ID="${domain}" ROS_LOCALHOST_ONLY=0
    export TWO_PC_ROLE="${role}" TWO_PC_SELF="${self}" NET_IFACE
    export TWO_PC_LINK="${LINK:-wifi}"
    if [[ "${role}" == io ]]; then
        echo "two-pc: receiver ${ROBOT_ID} on ${NET_IFACE} ${self}, ROS domain ${domain}"
    else
        echo "two-pc: main PC on ${NET_IFACE} ${self} -> robot ${ROBOT_ID} at ${ROBOT_IP}" \
             "(${ROBOT_HOST:-?}), ROS domain ${domain}, ${TWO_PC_LINK}"
    fi
    if [[ -n "${TWO_PC_PEERS:-}" ]]; then
        echo "two-pc: also talking to ${TWO_PC_PEERS}"
    fi
    return 0
}

# _twopc_xml OUT SELF PEER... : the FastDDS profile (rewritten only when it changes); SELF "*":
# every network of this PC (no interface whitelist)
_twopc_xml() {
    local out="$1" self="$2" tmp p locs="" white=""
    shift 2
    for p in "$@"; do
        locs+="            <locator><udpv4><address>${p}</address></udpv4></locator>"$'\n'
    done
    if [[ "${self}" != "*" ]]; then
        white="        <interfaceWhiteList>"$'\n'"          <address>${self}</address>"$'\n'"        </interfaceWhiteList>"$'\n'
    fi
    tmp="$(mktemp "${out}.XXXXXX")"
    cat > "${tmp}" <<EOF
<?xml version="1.0" encoding="UTF-8" ?>
<!-- written by twopc/env.sh: edit twopc/robot.env / brain.env, not this -->
<dds xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <profiles>
    <transport_descriptors>
      <transport_descriptor>
        <transport_id>two_pc_shm</transport_id>
        <type>SHM</type>
        <segment_size>33554432</segment_size>
      </transport_descriptor>
      <transport_descriptor>
        <transport_id>two_pc_udp</transport_id>
        <type>UDPv4</type>
        <sendBufferSize>8388608</sendBufferSize>
        <receiveBufferSize>8388608</receiveBufferSize>
        <maxInitialPeersRange>64</maxInitialPeersRange>
${white}      </transport_descriptor>
    </transport_descriptors>
    <participant profile_name="two_pc" is_default_profile="true">
      <rtps>
        <userTransports>
          <transport_id>two_pc_shm</transport_id>
          <transport_id>two_pc_udp</transport_id>
        </userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
        <builtin>
          <initialPeersList>
${locs}          </initialPeersList>
        </builtin>
      </rtps>
    </participant>
  </profiles>
</dds>
EOF
    chmod 0644 "${tmp}"
    if [[ -f "${out}" ]] && cmp -s "${out}" "${tmp}"; then
        rm -f "${tmp}"
    else
        mv -f "${tmp}" "${out}"
    fi
}

_twopc_main
_twopc_rc=$?
unset -f _twopc_main _twopc_xml
unset _TWOPC_DIR
if (( _twopc_rc != 0 )); then
    unset TWO_PC_ROLE TWO_PC_SELF _twopc_rc
    return 1
fi
unset _twopc_rc
