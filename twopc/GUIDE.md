# Two-PC guide: the USB PC and the main PC

Step by step, one part per PC. The details and the "why" are in [README.md](README.md).

| | **USB PC** = beast | **Main PC** = the other PC |
|---|---|---|
| What it is | the robot's cables plug in here | the PC with the NVIDIA GPU that does all the thinking |
| Plugged in | can0 + can1 (arms), D455 (USB), L2 LiDAR (serial), vacuum ESP32 (USB) | only the network (Wi-Fi or cable) |
| Runs | motor driver, camera driver, L2 driver, vacuum relay, beacon | MoveIt, cuMotion, RViz, octomap, LiDAR bridge, boot walk, **web GUI, box picker** |
| Start command | `twopc/run_io.sh` | `twopc/run_brain.sh c60000001`, then `native/run_web_gui.sh` |
| Settings file | `twopc/robot.env` | `twopc/brain.env` |
| Name in the scripts | "receiver" or "io" (it receives commands) | "main PC" or "brain" |

```
 USB PC (beast, robot c60000001)                 main PC
 ┌─────────────────────────────┐                 ┌──────────────────────────────┐
 │ arms (CAN)   D455   L2       │  Wi-Fi or LAN   │ MoveIt + cuMotion + RViz      │
 │ vacuum       beacon :47600   │ <=============> │ web GUI + box picker :8080    │
 │ twopc/run_io.sh              │  ROS domain 1   │ twopc/run_brain.sh c60000001  │
 └─────────────────────────────┘                 └──────────────────────────────┘
```

The main PC sends trajectories, vacuum on/off and camera resets. The USB PC carries them out and
sends back joint states, pictures (compressed over Wi-Fi, ~30 Mbit/s) and the LiDAR cloud.

---

## 0. Before you start (both PCs)

- **Same network.** Both PCs must reach each other: `ping <the other PC's address>`. A guest
  Wi-Fi usually blocks this.
- **Network time.** On both PCs, `timedatectl` must show `System clock synchronized: yes`.
  If it doesn't: `sudo timedatectl set-ntp true`.
- **Firewall.** If one is on (`sudo ufw status`), open UDP 47600 (the beacon) and UDP
  7400-7600 (ROS) between the two PCs.
- **Only one setup at a time.** Nothing from the one-PC setup may be running on beast
  (`native/run_launch_everything.sh`, `native/run_web_gui.sh`). Two stacks can't both drive the
  arms.

---

## Part 1: the USB PC (beast)

### One time: already done on beast

Checked 2026-12-03, nothing to do:

| Needed | Status on beast |
|---|---|
| CAN without a password (`/etc/sudoers.d/openarm-can`) | installed 2026-11-24 |
| Serial ports (user in `dialout`) | yes (L2 adapters + ESP32 in `/dev/serial/by-id/`) |
| D455 readable without root (RealSense udev rules) | installed |
| Network buffers (`twopc/sysctl-60-ros-two-pc.conf`) | rmem/wmem max 64 MB |
| Network time | synchronized |
| `/workspaces/isaac_ros-dev` symlink | in place |
| `twopc/robot.env` | `ROBOT_ID=c60000001`, `ROS_DOMAIN_ID=1`, `NET_IFACE=wlo1` |

`NET_IFACE` is the interface the main PC is reached on. `wlo1` is beast's Wi-Fi
(10.71.172.110 now). If the main PC is on a cable to the same network, use `enp4s0` (beast's
wired port, 10.71.172.179 now).

### Every day

1. Open a terminal on beast. The desktop or `ssh mr@beast.local` both work: this side needs no
   display.
   ```bash
   cd ~/workspaces/isaac_ros-dev
   twopc/run_io.sh
   ```
   The same options as before go on the end, for example `twopc/run_io.sh lidar:=off vacuum:=false`.

   Before it starts anything it stops, and says so: any earlier robot launch on beast
   (`run_io.sh` or `run_launch_everything.sh`), whatever has the D455 open (a teleop or viewer
   program), and whatever else talks on the arms' CAN buses (an old motor driver, a teleop,
   `candump`, a test script). The new launch then has the arms and the camera to itself.
   Restart it only with the arms at rest: stopping the old driver drops their torque.

2. Wait until the terminal shows:
   - `two-pc: receiver c60000001 on wlo1 10.71.172.110, ROS domain 1`
   - the `[can]` lines and the controllers loaded (the arms are enabled here)
   - the L2 driver running (it takes about 25 s to spin up)

3. Check it, in a second terminal:
   ```bash
   twopc/check.sh --io
   ```

4. Leave it running and go to the main PC (Part 2, "Every day").

**To stop:** stop the main PC first (Part 2), then Ctrl-C in the `run_io.sh` terminal.

### Barcode photo

`run_io.sh` also starts `robot/barcode_capture.py`. A message on `/barcode_request`
(`std_msgs/Empty`) makes it publish one colour picture at the D455's full resolution,
**1280 × 800**, on `/barcode` (`sensor_msgs/Image`, rgb8, latched), with its intrinsics on
`/barcode/camera_info` and the result on `/barcode/status` (JSON).
- From the web GUI: **Barcode photo** (box picker card); the line under it links the last picture.
- From a terminal: `ros2 topic pub --once /barcode_request std_msgs/msg/Empty {}`
- The camera normally runs at 640 × 480 (everything else is calibrated for that): the capture
  switches the colour stream up, takes the picture and switches back, ~3 s in all. It is refused
  while the robot is busy.

---

## Part 2: the main PC

### What it needs

- Ubuntu 22.04 with a desktop session (RViz and the octomap need a display)
- an NVIDIA GPU with a recent driver (`nvidia-smi` works). The box picker's SAM alone takes about
  3.6 GB of GPU memory, and cuMotion needs room too.
- about 20 GB free disk
- a connection to the same network as beast

### One time

**1. Copy the workspace from beast.** Use the same path if you can. (After this, `twopc/sync.sh`
keeps it the same: Part 3.) The build trees and Python
environments are left out because step 2 rebuilds them (they're ~15 GB and tied to beast).
```bash
# on the main PC
mkdir -p ~/workspaces
rsync -a --info=progress2 \
    --exclude=/native/venv/ --exclude=/native/build/ --exclude=/native/install/ \
    --exclude=/native/root/ --exclude=/native/aptroot/ --exclude=/native/cache/ \
    --exclude=/box_picker/src/.venv/ --exclude=/build/ --exclude=/install/ --exclude=/log/ \
    --exclude=/twopc/robot.env --exclude=/twopc/generated/ \
    mr@beast.local:workspaces/isaac_ros-dev/ ~/workspaces/isaac_ros-dev/
```

**2. Build it.** This takes a while: it downloads the ROS packages, torch and cuRobo into
`native/`, and the box picker's environment.
```bash
cd ~/workspaces/isaac_ros-dev
native/install.sh               # MoveIt + cuMotion (all kept inside native/)
box_picker/src/setup.sh         # the box picker's Python env + the SAM 3.1 weights (~3.5 GB)
native/install.sh --check       # verify
```

**3. The sudo steps** (once, on the main PC):
```bash
sudo mkdir -p /workspaces && sudo ln -s ~/workspaces/isaac_ros-dev /workspaces/isaac_ros-dev
twopc/setup_brain_pc.sh         # network buffers for the pictures; checks network time
```

**4. Its settings:**
```bash
cp twopc/brain.env.example twopc/brain.env
ip -br addr                     # find this PC's interface on beast's network
```
Edit `twopc/brain.env`:
- `ROBOT_ID=c60000001`
- `NET_IFACE=` this PC's interface from `ip -br addr` (Wi-Fi: often `wlo1` or `wlp...`; cable:
  `enp...`)
- `LINK=wifi`. Use `LINK=wired` only when both PCs are on a gigabit cable: the pictures then go
  uncompressed (~300 Mbit/s).

**5. Test the link.** Start `twopc/run_io.sh` on beast (Part 1), then on the main PC:
```bash
twopc/connect.sh --list         # should show: c60000001 at 10.71.172.110, domain 1
```
If nothing answers, see "Problems" below.

### Every day

USB PC first (Part 1), then on the main PC, in desktop terminals:
```bash
cd ~/workspaces/isaac_ros-dev
twopc/run_brain.sh c60000001    # terminal 1: finds beast, connects, starts MoveIt + cuMotion + RViz
native/run_web_gui.sh           # terminal 2: web GUI + box picker
twopc/check.sh                  # any time: beacon, clocks, nodes, frame rates
```
- Open the GUI at `http://localhost:8080` on the main PC, or `http://<main PC address>:8080`
  from the laptop.
- The same options as before go on the end. Give both PCs the same ones:
  `twopc/run_brain.sh c60000001 lidar:=off` with `twopc/run_io.sh lidar:=off` on beast.
- Once connected, every new terminal on the main PC that sources `native/setup.bash` talks to
  beast's robot. Terminals opened before connecting don't: open a new one.
- cuMotion takes a while to start: about 1 minute, and several more the first time on a PC (it
  builds its CUDA kernels). The GUI's header shows it: `CUMOTION · loading 40% · ~0:42 left`,
  then `warming up`, then `CUMOTION ✓`. The estimate learns from the earlier starts on that PC
  (`native/cache/cumotion_starts.json`). Wait for the ✓ before picking.
- `run_brain.sh` says "the NVIDIA driver and its library differ": the driver was updated and the
  PC not rebooted. Reboot it (cuMotion and move_group can't start until then).

**To stop:** Ctrl-C the web GUI, then `run_brain.sh`, then `run_io.sh` on beast.

**Back to one PC** (everything on beast, as before): stop all three. Then on beast, run
`native/run_launch_everything.sh` and `native/run_web_gui.sh` as usual. Before running anything
one-PC on the main PC itself, run `twopc/connect.sh --off` there.

---

## Looking at the robot's topics from a terminal (any PC)

A new terminal is in ROS domain 0 and sees only `/parameter_events` and `/rosout`. The robot's
topics are in its own domain (1), reached only through the two-PC network settings:
```bash
source twopc/join.sh          # beast, the main PC (once connected), or a third PC
ros2 topic list
```
**A third PC that only looks** (Ubuntu 22.04 + ROS 2 Humble from apt; it needs just the `twopc`
folder: `scp -r mr@beast.local:workspaces/isaac_ros-dev/twopc .`):
```bash
twopc/connect.sh c60000001              # once: finds the robot by its ID
source twopc/join.sh 10.71.172.103      # the main PC's address too
ros2 topic list
```
Each PC talks only to the addresses it lists. List the main PC as well, or you see only the
robot's own topics (motors, camera, LiDAR, barcode) and not the main PC's (GUI, MoveIt,
`/lidar/status`, the box picker). If its Wi-Fi interface isn't `wlo1`, put `NET_IFACE=...` before
both commands. Pulling camera pictures to a third PC adds Wi-Fi traffic.

## Part 3: keeping the two PCs the same

Each PC runs its own copy of the workspace. `twopc/sync.sh` on the main PC keeps them the same,
always: every 10 s it copies what changed on beast to the main PC, then what changed on the main
PC to beast (rsync over ssh).

- **Newer wins:** if the same file changed on both PCs, the newer copy is kept.
- **Nothing is deleted:** a file deleted on one PC comes back from the other. To get rid of a
  file, delete it on both.
- **Not synced** ([rsync-exclude.txt](rsync-exclude.txt)): the Python environments and builds,
  `robot.env` / `brain.env` / `generated/`, `.git`, box picker outputs.
- **Git is separate:** only stable updates go to git, committed and pushed **from beast only**.
  Don't commit, pull, checkout, reset or stash on the main PC. Its files come from the sync, and
  its own git will show them as changes; that's expected.
- **Git run on the main PC anyway:** git rewrites files with old content and a new time, and
  "newer wins" would send that old content to beast (2026-12-04 it undid a day's work there).
  So when the main PC's git has run since the last round, beast's copy wins for every file
  that differs.
- **Backups:** every file a round overwrites is kept first, on the PC where it was overwritten,
  in `.sync_backup/<date>/<path>.<time>`.

### Set it up once (on the main PC)

```bash
cd ~/workspaces/isaac_ros-dev
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519     # a key (Enter for no passphrase)
ssh-copy-id mr@beast.local                            # beast's password, once
ssh mr@beast.local true                               # must now work without a password
twopc/sync.sh --check                                 # lists what the first round would copy
twopc/sync.sh --install                               # runs always, from login on (no sudo)
loginctl enable-linger $USER                          # optional: also while logged out
```
If `beast.local` isn't found, put `SYNC_HOST=mr@10.71.172.110` in `twopc/brain.env`.

Watch it with `twopc/sync.sh --log`; stop it with `twopc/sync.sh --uninstall`. To try it in a
terminal instead of a service: `twopc/sync.sh` (Ctrl-C stops), or `twopc/sync.sh --once`.

### After a change arrives, what to restart

A synced file takes effect when the program that reads it starts again:

| What changed | Read by | Then |
|---|---|---|
| the URDF / xacro (`src/openarm_description`: joint zeros; calibration tools rewrite it) | **both** | on both: `native/build_ws.sh --packages-select openarm_description`, then restart `run_io.sh` and `run_brain.sh` |
| motor gains (`calibration/motor_gains_*.yaml`) | USB PC | restart `run_io.sh` |
| the motor driver's C++ (`src/openarm_ros2/openarm_hardware`) | USB PC | on beast: `native/build_ws.sh --packages-select openarm_hardware`, restart `run_io.sh` |
| camera / LiDAR mount, arm model, tip corrections, tools, app, `robot/*.py`, box picker code | main PC | restart `run_brain.sh` or the web GUI |

`twopc/sync_to_io.sh` is only for a dedicated USB PC without the native environment; with the
sync running, beast doesn't need it.

---

## Problems

| What you see | What to do |
|---|---|
| `connect.sh`: no robot answered | Is `run_io.sh` running on beast? `ping` between the PCs. Try `twopc/connect.sh --scan` (some Wi-Fi drops broadcasts). Check the firewall: UDP 47600, 7400-7600 |
| `check.sh` shows MISSING nodes | The network isolates its clients (guest Wi-Fi). Use one where the PCs can `ping` each other |
| camera SLOW on the main PC | `check.sh`: socket buffers (`setup_brain_pc.sh`), Wi-Fi signal. `ros2 topic echo /net_image_unpack/status` |
| MoveIt: "didn't receive robot state with recent timestamp" | The clocks: `check.sh` clock line; both PCs on network time |
| beast's address changed (DHCP) | Restart `run_brain.sh` (it asks the beacon again) |
| arms don't come up | The `run_io.sh` terminal on beast: the `[can]` lines and the controller spawner |
| `run_io.sh`: "the arms (CAN) are in use by other programs: stopping them first" | Normal: another program had a CAN socket open (an old driver, a teleop, `candump`). "still in use" after that: another user's program (`sudo ss -a \| grep -i can`) |
| GUI header `CUMOTION · loading` / `warming up` | cuMotion is starting; the header shows how far along and about how long. `late` = slower than its earlier starts: watch the `run_brain.sh` terminal |
| `CUMOTION ✕ · reboot this PC`, or cuMotion: "Unknown CUDA arch (Failed to initialize NVML: Driver/library version mismatch)", move_group: "X_GLXCreateNewContext ... BadValue" | The NVIDIA driver was updated and the main PC not rebooted: reboot it. The first start after that builds cuMotion's kernels (a few minutes) |
| `CUMOTION · restarting` | cuMotion died (it has, with SIGFPE) and launch brings it back after 4 s. Many restarts: the `run_brain.sh` terminal says why |
| a change on beast is undone | The sync: `ls .sync_backup/` on beast has the overwritten copy. Was git run on the main PC? |
| `run_io.sh`: "the D455 is open in other programs: stopping them first" | Normal: it stops whatever holds the camera (12-03: a teleop app in the VNC session) and an earlier robot launch, then starts. "still in use" after that: another user's program (`sudo fuser -v /dev/video*`) |
| Barcode photo: "the robot is busy" / "no barcode capture is listening" | Only while the robot is idle; the capture node starts with `twopc/run_io.sh` (`barcode:=false` leaves it out) |
| box picker: "no colour + depth pair in 5 s" | The camera isn't sending pictures: `twopc/check.sh`, and the camera driver's lines in the `run_io.sh` terminal |
| pick fails: "in the way: unseen_walls" | The LiDAR wasn't trusted at that capture (`/lidar/status` ok false), so walls went up where the camera can't see. Fix the LiDAR, press Detect again |
| MoveIt warns "depth/image_rect_raw and camera_info do not appear to be synchronized" (0 images) | Harmless: with `octomap:=static` depth frames only pass while the octomap refreshes |
| height box `"source": "default"` | Nothing publishes `/c60000004/vertical_distance` on domain 0: the height sensor or its publisher is off |
| height box ignores the sensor | `BRIDGE_TOPICS` in beast's `twopc/robot.env`; the `domain_bridge` lines in `run_io.sh` |
