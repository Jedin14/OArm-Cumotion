# Two PCs over Wi-Fi: the main PC thinks, the robot's PC (the receiver) runs the hardware

Step-by-step setup for each PC (the USB PC and the main PC): [GUIDE.md](GUIDE.md).

The one-PC setup (`native/run_launch_everything.sh`) is unchanged and still works. This folder
adds a second way to run the same robot:

| | **Main PC** (the brain) | **Receiver** (the robot's PC; for now beast) |
|---|---|---|
| Plugged in | Wi-Fi only | both CAN adapters, the D455, the L2's serial adapter, the vacuum's ESP32 |
| Runs | MoveIt, cuMotion, RViz, the TF, the octomap gater, the LiDAR bridge, camera guard, height box, boot walk, **the web GUI and the box picker** | the motor driver (ros2_control + controllers), the camera driver + watchdog, the L2 driver, the vacuum relay, **the beacon** |
| Launch file | `robot/brain.launch.py` | `robot/io.launch.py` |
| Settings | `twopc/brain.env` | `twopc/robot.env` (its **ID**) |
| Start | `twopc/run_brain.sh [ID]`, then `native/run_web_gui.sh` | `twopc/run_io.sh` |

The receiver decides nothing: it carries out what the main PC sends (trajectories, vacuum on/off,
camera resets) and publishes what the hardware measures. A trajectory, once sent, is played out on
the receiver (ros2_control next to the CAN buses), not streamed point by point over the Wi-Fi.

## How the main PC finds its robot, and why only that robot listens

- Every receiver has a **unique ID** (`ROBOT_ID` in its `twopc/robot.env`: beast is
  `c60000001`) and keeps **UDP port 47600** open (`robot/robot_beacon.py`).
- The main PC asks on that port "who is c60000001?" (`twopc/connect.sh c60000001`). **Only the
  PC with that ID answers**, with its current Wi-Fi address (DHCP may change it: it is asked
  again at every start), its ROS domain and what is running on it.
- Every robot's ROS traffic is in **its own ROS domain** (`ROS_DOMAIN_ID` in its robot.env, one
  per robot). The main PC joins that domain and talks only to that address. Another receiver on
  the same Wi-Fi, in another domain, never receives a message meant for this one, even with the
  same topic names.
- `twopc/connect.sh --list` shows every robot that answers. Two PCs with the same ID, or two
  robots sharing a domain, are reported as a PROBLEM.

```
 main PC                                   receiver c60000001 (beast)
 connect.sh c60000001 --- UDP 47600 -----> beacon: "c60000001 = 10.71.172.110, domain 1"
 brain.launch.py <==== ROS, domain 1, only 10.71.172.110 ====> io.launch.py
                                           receiver c60000002 (domain 2): hears nothing of it
```

## What crosses the Wi-Fi

About **25-30 Mbit/s**, almost all of it the camera. Over Wi-Fi the receiver compresses the
pictures (`robot/net_image.py pack`) and the main PC unpacks them (`... unpack`) under the usual
`/camera/camera/...` names, so the box picker, the GUI and the octomap need no change:
- colour: JPEG, quality 95: ~80 KB a frame instead of 900 KB;
- depth: PNG, **lossless**: ~80 KB instead of 600 KB, every millimetre as measured;
- the depth that only feeds the octomap: at most 6 frames a second.

The receiver only compresses while the main PC asks for the pictures. With a gigabit cable
instead, set `LINK=wired` in brain.env: raw pictures (~300 Mbit/s), no compression.

Devices on ROS domain 0, such as the height sensor `/c60000004/vertical_distance`, are brought into
the robot's domain by `robot/domain_bridge.py` on the receiver (`BRIDGE_TOPICS` in robot.env).

## One-time setup

**Each PC that runs ROS** (beast, the main PC), once: the network buffers (sudo):
```bash
twopc/setup_brain_pc.sh
```

**The receiver** (for now beast):
```bash
cp twopc/robot.env.example twopc/robot.env     # ROBOT_ID=c60000001, ROS_DOMAIN_ID=1, NET_IFACE=wlo1
```

**The main PC**: the same workspace with the native env (MoveIt, cuMotion: it needs the GPU), then:
```bash
cp twopc/brain.env.example twopc/brain.env     # ROBOT_ID to drive, NET_IFACE (its Wi-Fi)
```

A dedicated receiver PC later (not beast: Ubuntu 22.04 + ROS 2 Humble, no GPU, x86_64 or ARM):
from the PC with the workspace, `twopc/sync_to_io.sh user@its-address`, then on it
`twopc/setup_io_pc.sh` (packages, CAN without password, serial ports, RealSense udev, buffers,
build) and its own `twopc/robot.env` with a **new ID and domain**.

## Every day

```bash
twopc/run_io.sh                # 1. receiver: motors enable here, the L2 spins up (~25 s)
twopc/run_brain.sh c60000001   # 2. main PC: finds the robot, connects, MoveIt + cuMotion + boot walk
native/run_web_gui.sh          # 3. main PC, as always (it joins the same robot)
twopc/check.sh                 #    either PC: beacon, clocks, buffers, nodes, frame rates
```
The same options as before go on the end: `twopc/run_io.sh lidar:=off` with
`twopc/run_brain.sh c60000001 lidar:=off`.

**Connected** means `twopc/generated/target.env` exists on the main PC: every new terminal or tool
there that sources `native/setup.bash` then drives that robot. `twopc/connect.sh --off`
disconnects (back to ROS on that PC only). Do that before using the one-PC
`run_launch_everything.sh` on a PC that was connected.

## After changing something

The two PCs' workspaces are kept the same by `twopc/sync.sh` on the main PC (both ways, every
10 s; git only for stable updates, from beast): [GUIDE.md](GUIDE.md), part 3.

The calibration tools, the URDF, the motors' gains files and the motor driver are read by the
receiver. While beast is both the PC you edit on and the receiver, nothing to do: restart
`twopc/run_io.sh`. With a dedicated receiver: `twopc/sync_to_io.sh user@its-address`, then restart
`twopc/run_io.sh` there. Camera and LiDAR mount calibrations take effect on the main PC: restart
`twopc/run_brain.sh`.

## What the two-PC launch files leave out

Compared with `launch_everything.launch.py`:
- the `4d:=` argument (unused since 2026-11-11), and the fallback for a missing camera driver;
- MoveIt's CHOMP and Pilz planners (nothing in app/ or robot/ uses them; `pipelines:=` adds them
  back). OMPL stays because the app and the boot walk use it;
- the calibration history comments. The LiDAR mount is read from `launch_everything.launch.py`
  (where `robot/sensor_align.py` writes it), so both setups always use the same values;
- the cuMotion `PYTHONPATH` override is passed to cuMotion only.

## Troubleshooting

| What you see | Look at |
|---|---|
| `connect.sh`: no robot answered | `twopc/run_io.sh` running there? same network? `twopc/connect.sh --scan` (Wi-Fi that drops broadcasts); firewall: UDP 47600 and ROS's ports (7400-7600) open between the PCs |
| connected, but `check.sh` shows MISSING nodes | the Wi-Fi isolates clients (guest networks do): use a network where the PCs can reach each other (`ping`) |
| camera SLOW on the main PC | `check.sh`: socket buffers (setup_brain_pc.sh), Wi-Fi signal / bitrate; `ros2 topic echo /net_image_unpack/status` |
| MoveIt: "didn't receive robot state with recent timestamp" | the clocks: `check.sh` clock line; both PCs on network time (`timedatectl`) |
| the robot's address changed (DHCP) | restart `twopc/run_brain.sh` (it asks the beacon again), or `twopc/connect.sh` and new terminals |
| arms don't come up on the receiver | `twopc/run_io.sh` terminal: `[can]` lines, the controller spawner |
| height box ignores the sensor | `BRIDGE_TOPICS` in robot.env; the `domain_bridge` lines in the run_io.sh terminal |
