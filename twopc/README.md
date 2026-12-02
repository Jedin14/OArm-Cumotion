# Two PCs: a main PC that thinks, a USB PC that only runs the hardware

The one-PC setup (`native/run_launch_everything.sh`) is unchanged and still works. This folder
adds a second way to run the same robot:

| | **Main PC** (beast, the GPU) | **USB PC** (next to the robot) |
|---|---|---|
| Plugged in | network only | both CAN adapters, the D455, the L2's serial adapter, the vacuum's ESP32 |
| Runs | MoveIt, cuMotion, RViz, the TF (`robot_state_publisher`), the octomap gater, the LiDAR bridge, camera guard, height box, boot walk, **the web GUI and the box picker** | the motor driver (ros2_control + controllers), the camera driver + its watchdog, the L2 driver, the vacuum relay |
| Launch file | `robot/brain.launch.py` | `robot/io.launch.py` |
| Start | `twopc/run_brain.sh`, then `native/run_web_gui.sh` | `twopc/run_io.sh` |
| Needs | everything it has now | Ubuntu 22.04 + ROS 2 Humble (apt), no GPU; x86_64 or ARM (aarch64, e.g. a Jetson) |

The USB PC decides nothing. It carries out what the main PC sends (trajectories, vacuum on/off,
camera resets) and publishes what the hardware measures. The control loop itself (ros2_control's
trajectory controller) runs on the USB PC, next to the CAN buses: a trajectory, once sent, is
played out there, not streamed point by point over the network.

## What crosses the network

About 300 Mbit/s, almost all of it the camera: colour, aligned depth and depth, 640x480 at 15 fps.
So **both PCs need wired gigabit Ethernet**; Wi-Fi or 100 Mbit will drop frames.

On the main PC, the box picker, the web GUI, click_to_move and the octomap all read the camera
images. To avoid sending each of them its own copy, the USB PC publishes the two big images as
`/io/camera/color/image_raw` and `/io/camera/aligned_depth_to_color/image_raw`, and
`robot/net_relay.py` on the main PC republishes them under the usual `/camera/camera/...` names.
One copy crosses the network and every program on the main PC finds the topics where it always
did. (The relay's frame rates: `ros2 topic echo /net_relay/status`.)

## One-time setup

**1. Network.** Either:
- **Same office network:** plug both PCs in by cable and use their wired addresses (ask for
  fixed/reserved addresses so they don't change).
- **Direct cable (best):** a second Ethernet port on beast (or a USB 3 gigabit adapter), a cable
  to the USB PC, and fixed addresses on both ends, for example:
  ```bash
  # on beast (the interface name of the second port, see `ip -br link`)
  sudo nmcli con add type ethernet ifname enx001122334455 con-name robot-link ipv4.method manual ipv4.addresses 192.168.77.1/24
  # on the USB PC
  sudo nmcli con add type ethernet ifname eth0 con-name robot-link ipv4.method manual ipv4.addresses 192.168.77.2/24
  ```
  Then set `BRAIN_ALSO` in two_pc.env to beast's office address if the laptop should still see
  the topics.

**2. The settings file** (on the main PC):
```bash
cp twopc/two_pc.env.example twopc/two_pc.env      # then fill in BRAIN_IP, IO_IP, IO_SSH, IO_WS
```
While this file exists, **everything that sources `native/setup.bash` on the main PC joins the
USB PC** (the web GUI, the box model, sensor_align, `ros2` in a terminal). It only uses the wired
address, never beast's Wi-Fi.

**3. The main PC** (beast), once: network buffers + serve its clock to the USB PC:
```bash
twopc/setup_brain_pc.sh
```

**4. ssh from the main PC to the USB PC** without a password (for syncing and checks):
```bash
ssh-keygen -t ed25519        # only if ~/.ssh/id_ed25519 doesn't exist yet
ssh-copy-id mr@192.168.77.2  # your IO_SSH
```

**5. The USB PC**: copy the files over, then set it up and build:
```bash
twopc/sync_to_io.sh --no-build                     # on the main PC
# then on the USB PC:
~/workspaces/isaac_ros-dev/twopc/setup_io_pc.sh    # packages, CAN without password, serial
                                                   # ports, RealSense udev, buffers, clock, build
```
Log out and in on the USB PC afterwards (the serial-port group), and replug the D455.

## Every day

```bash
twopc/run_io.sh          # 1. USB PC (motors enable here, the L2 spins up ~25 s)
twopc/run_brain.sh       # 2. main PC (MoveIt, cuMotion, the boot walk once the world is seen)
native/run_web_gui.sh    # 3. main PC, as always
twopc/check.sh           #    either PC, whenever something looks off
```
The same options as before go on the end, e.g. `twopc/run_io.sh lidar:=off` together with
`twopc/run_brain.sh lidar:=off`.

## After changing something on the main PC

The calibration tools, the URDF, the motors' gains files and the motor driver are edited on the main
PC, but the motor driver reads them on the USB PC. After any of those:
```bash
twopc/sync_to_io.sh       # copies only what the USB PC needs, rebuilds there
```
then restart `twopc/run_io.sh`. Camera and LiDAR mount calibrations (sensor_align, camera
calibration) take effect on the main PC as before: restart `twopc/run_brain.sh`.

## Back to one PC

Rename `twopc/two_pc.env` (e.g. to `two_pc.env.off`), plug the USB devices back into beast, and
use `native/run_launch_everything.sh` as before.

## What the two-PC launch files leave out

Compared with `launch_everything.launch.py`:
- the `4d:=` argument (unused since 2026-11-11), and the fallback for a missing camera driver;
- MoveIt's CHOMP and Pilz planners (nothing in app/ or robot/ uses them; `pipelines:=` adds them
  back). OMPL stays because the app and the boot walk use it;
- the calibration history comments. The LiDAR mount is read from `launch_everything.launch.py`
  (where `robot/sensor_align.py` writes it), so both setups always use the same values;
- the cuMotion `PYTHONPATH` override is passed to cuMotion only, instead of every process the
  launch starts.

## Troubleshooting

| What you see | Look at |
|---|---|
| `check.sh`: MISSING nodes from the other PC | both PCs on the same `ROS_DOMAIN_ID`; firewall (`sudo ufw status`: allow the other PC's address); the cable |
| camera SLOW / few frames on the main PC | `check.sh` socket buffers (setup scripts), gigabit link, nothing else heavy on the cable |
| MoveIt: "didn't receive robot state with recent timestamp" | the clocks: `check.sh` clock line, `chronyc sources` on the USB PC |
| arms don't come up on the USB PC | `twopc/run_io.sh` terminal: `[can]` lines (sudoers rule from setup_io_pc.sh), the controller spawner |
| URDF/gains change has no effect | `twopc/sync_to_io.sh`, then restart `twopc/run_io.sh` |
