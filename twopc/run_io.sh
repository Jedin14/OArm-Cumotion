#!/usr/bin/env bash
# THE RECEIVER (the robot's PC, USB / CAN plugged in; for now beast): the arms' motors, the D455,
# the L2, the vacuum, and the beacon that lets the main PC find this robot by its ID
# (robot/io.launch.py, settings in twopc/robot.env). Start this first, then twopc/run_brain.sh on
# the main PC.
#
#   twopc/run_io.sh
#   twopc/run_io.sh lidar:=off vacuum:=false
#   twopc/run_io.sh fake:=true camera:=false lidar:=off vacuum:=false    # no hardware
#
# Before it starts, it stops: an earlier robot launch here, anything else with the D455 open, and
# anything else on the arms' CAN buses (it prints what it stopped).
set -eo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"

if [[ -d "${WS}/native/root" ]]; then           # beast: its native env has everything
    # shellcheck disable=SC1091
    source "${WS}/native/setup.bash" > /dev/null
else                                            # a dedicated receiver PC: apt ROS + twopc/install
    # shellcheck disable=SC1091
    source "${DIR}/io_env.sh" > /dev/null
fi
export TWO_PC_ROLE=io
# shellcheck disable=SC1091
source "${DIR}/env.sh" || exit 1
if [[ ! -e /workspaces/isaac_ros-dev ]]; then
    echo "error: /workspaces/isaac_ros-dev is missing (the URDF names the gains files by it):" >&2
    echo "  sudo mkdir -p /workspaces && sudo ln -s '${WS}' /workspaces/isaac_ros-dev" >&2
    exit 1
fi
# An earlier robot launch on this PC (run_io.sh, or the one-PC run_launch_everything.sh) owns the
# CAN buses and the camera too: stopped first, the way Ctrl-C stops it (then harder if it hangs)
old="$(pgrep -f 'ros2 launch .*robot/(io|launch_everything)\.launch\.py' | grep -vx "$$" || true)"
if [[ -n "${old}" ]]; then
    echo "an earlier robot launch is running here: stopping it first"
    for pid in ${old}; do echo "  pid ${pid}: $(ps -o args= -p "${pid}" | cut -c1-110)"; done
    kill -INT ${old} 2> /dev/null || true
    for _ in $(seq 1 75); do                        # up to 15 s for its nodes to shut down
        kill -0 ${old} 2> /dev/null || break
        sleep 0.2
    done
    if kill -0 ${old} 2> /dev/null; then
        echo "  still running after 15 s: stopping it harder"
        kill -TERM ${old} 2> /dev/null || true
        sleep 3
        kill -9 ${old} 2> /dev/null || true
    fi
    sleep 1
    echo "  stopped"
fi
"${WS}/native/clean_dds_shm.sh" || true           # shared-memory files left by dead ROS processes

# The D455 is ours: anything else that has it open is stopped first (2026-12-03: a teleop program
# held its colour camera; the driver got "Device or resource busy", the watchdog reset the camera
# every 20 s and the box picker had no pictures). Every device file of the D455 is looked at: its
# video nodes, its IMU (iio / hidraw) and its raw USB node (librealsense programs open that).
d455_holders() {
    local usb dev v pid
    for usb in /sys/bus/usb/devices/*; do
        [[ "$(cat "${usb}/idVendor" 2> /dev/null)" == 8086 ]] || continue
        grep -qi realsense "${usb}/product" 2> /dev/null || continue
        usb="$(readlink -f "${usb}")"
        {
            printf '/dev/bus/usb/%03d/%03d\n' "$(cat "${usb}/busnum")" "$(cat "${usb}/devnum")"
            for v in /sys/class/video4linux/* /sys/class/hidraw/* /sys/bus/iio/devices/iio:device*; do
                [[ -e "${v}" && "$(readlink -f "${v}")" == "${usb}"/* ]] && echo "/dev/$(basename "${v}")"
            done
        } | while read -r dev; do
            [[ -e "${dev}" ]] || continue
            for pid in $(fuser "${dev}" 2> /dev/null); do
                pid="${pid//[^0-9]/}"
                [[ -n "${pid}" && "${pid}" != "$$" ]] && echo "${pid}"
            done
        done
    done | sort -un
}
if [[ " $* " != *" camera:=false "* ]]; then
    pids="$(d455_holders)"
    if [[ -n "${pids}" ]]; then
        echo "the D455 is open in other programs: stopping them first"
        for pid in ${pids}; do
            echo "  pid ${pid}: $(ps -o args= -p "${pid}" | cut -c1-110)"
        done
        kill ${pids} 2> /dev/null || true
        for _ in $(seq 1 25); do                    # up to 5 s to close
            [[ -z "$(d455_holders)" ]] && break
            sleep 0.2
        done
        left="$(d455_holders)"
        if [[ -n "${left}" ]]; then
            echo "  still open after 5 s: kill -9 ${left}"
            kill -9 ${left} 2> /dev/null || true
            sleep 1
        fi
        if [[ -n "$(d455_holders)" ]]; then
            echo "error: the D455 is still in use (another user's program? sudo fuser -v /dev/video*)" >&2
            exit 1
        fi
        echo "  the D455 is free"
    fi
fi

# The arms are ours too: anything else talking on the CAN buses is stopped first (an old motor
# driver, the teleop, candump, a test script). Found by its sockets: Linux names a socket's protocol
# (getxattr system.sockprotoname), and every program that drives or listens to the motors holds a
# CAN_RAW (or CAN_BCM / CAN_ISOTP / CAN_J1939) socket, whatever it is called.
can_holders() {
    /usr/bin/python3 - "$$" << 'PY'
import os, sys
me = {sys.argv[1], str(os.getpid()), str(os.getppid())}
for pid in os.listdir('/proc'):
    if not pid.isdigit() or pid in me:
        continue
    try:
        fds = os.listdir(f'/proc/{pid}/fd')
    except OSError:
        continue                                # another user's process, or gone
    for fd in fds:
        path = f'/proc/{pid}/fd/{fd}'
        try:
            if not os.readlink(path).startswith('socket:'):
                continue
            if os.getxattr(path, 'system.sockprotoname').decode().strip('\0').startswith('CAN'):
                print(pid)
                break
        except OSError:
            pass
PY
}
if [[ " $* " != *" fake:=true "* ]]; then
    pids="$(can_holders)"
    if [[ -n "${pids}" ]]; then
        echo "the arms (CAN) are in use by other programs: stopping them first"
        for pid in ${pids}; do
            echo "  pid ${pid}: $(ps -o args= -p "${pid}" | cut -c1-110)"
        done
        kill ${pids} 2> /dev/null || true
        for _ in $(seq 1 25); do                    # up to 5 s to close
            [[ -z "$(can_holders)" ]] && break
            sleep 0.2
        done
        left="$(can_holders)"
        if [[ -n "${left}" ]]; then
            echo "  still running after 5 s: kill -9 ${left}"
            kill -9 ${left} 2> /dev/null || true
            sleep 1
        fi
        if [[ -n "$(can_holders)" ]]; then
            echo "error: the CAN buses are still in use (another user's program? sudo ss -a | grep -i can)" >&2
            exit 1
        fi
        echo "  the arms are free"
    fi
fi
exec ros2 launch "${WS}/robot/io.launch.py" "$@"
