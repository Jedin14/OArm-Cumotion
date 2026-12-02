# Sourced, not run: the two-PC network settings from twopc/two_pc.env (twopc/README.md).
# native/setup.bash sources this on the main PC when two_pc.env exists; twopc/io_env.sh on the
# USB PC. Works out which of the two PCs this is from its own addresses, then points FastDDS at
# the other one:
#   * only the wired address (BRAIN_IP / IO_IP) carries ROS -- beast also has Wi-Fi on the same
#     office network, and pictures must not go that way
#   * the other PC is found by multicast AND by its address (works where multicast is blocked)
#   * big socket buffers for the camera's pictures (and the kernel's limits: twopc/sysctl conf)
# Shared memory stays on for everything on the same PC.

_TWOPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_TWOPC_ENV="${TWO_PC_ENV:-${_TWOPC_DIR}/two_pc.env}"

_twopc_main() {
    if [[ ! -f "${_TWOPC_ENV}" ]]; then
        echo "two-pc: ${_TWOPC_ENV} is missing: cp twopc/two_pc.env.example twopc/two_pc.env" >&2
        return 1
    fi
    set -a
    # shellcheck disable=SC1090
    source "${_TWOPC_ENV}"
    set +a
    local mine role self peer a allow=()
    mine="$(ip -4 -o addr show 2>/dev/null | awk '{print $4}' | cut -d/ -f1)"
    if grep -qxF "${BRAIN_IP:-none}" <<< "${mine}"; then
        role=brain; self="${BRAIN_IP}"; peer="${IO_IP}"
        for a in ${BRAIN_ALSO:-}; do
            grep -qxF "${a}" <<< "${mine}" && allow+=("${a}")
        done
    elif grep -qxF "${IO_IP:-none}" <<< "${mine}"; then
        role=io; self="${IO_IP}"; peer="${BRAIN_IP}"
    else
        echo "two-pc: this PC has neither BRAIN_IP ${BRAIN_IP:-?} nor IO_IP ${IO_IP:-?} (cable in?" \
             "address set?): ROS stays on this PC (one-PC settings)" >&2
        unset TWO_PC_ROLE TWO_PC_SELF TWO_PC_PEER
        return 0
    fi

    local out="${_TWOPC_DIR}/generated/fastdds_${role}.xml" tmp ips=""
    mkdir -p "${_TWOPC_DIR}/generated"
    for a in "${self}" "${allow[@]}"; do
        ips+="            <address>${a}</address>"$'\n'
    done
    tmp="$(mktemp "${out}.XXXXXX")"
    cat > "${tmp}" <<EOF
<?xml version="1.0" encoding="UTF-8" ?>
<!-- written by twopc/env.sh from twopc/two_pc.env ($(date '+%F %T')): edit those, not this -->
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
        <interfaceWhiteList>
${ips}        </interfaceWhiteList>
      </transport_descriptor>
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
            <locator><udpv4><address>239.255.0.1</address></udpv4></locator>
            <locator><udpv4><address>${self}</address></udpv4></locator>
            <locator><udpv4><address>${peer}</address></udpv4></locator>
          </initialPeersList>
        </builtin>
      </rtps>
    </participant>
  </profiles>
</dds>
EOF
    # the same apart from the date line: keep the old file (programs may be reading it)
    if [[ -f "${out}" ]] && diff -q <(sed 1,2d "${out}") <(sed 1,2d "${tmp}") > /dev/null; then
        rm -f "${tmp}"
    else
        mv -f "${tmp}" "${out}"
    fi

    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export FASTRTPS_DEFAULT_PROFILES_FILE="${out}"
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
    export ROS_LOCALHOST_ONLY=0
    export TWO_PC_ROLE="${role}" TWO_PC_SELF="${self}" TWO_PC_PEER="${peer}"
    echo "two-pc: this is the $( [[ ${role} == brain ]] && echo 'main PC' || echo 'USB PC' )" \
         "(${self}), the other is ${peer}; ROS domain ${ROS_DOMAIN_ID}"
}

_twopc_main
unset -f _twopc_main
unset _TWOPC_DIR _TWOPC_ENV
