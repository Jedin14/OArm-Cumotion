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

---

## Part 2: the main PC

### What it needs

- Ubuntu 22.04 with a desktop session (RViz and the octomap need a display)
- an NVIDIA GPU with a recent driver (`nvidia-smi` works). The box picker's SAM alone takes about
  3.6 GB of GPU memory, and cuMotion needs room too.
- about 20 GB free disk
- a connection to the same network as beast

### One time

**1. Copy the workspace from beast.** Use the same path if you can. The build trees and Python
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

**To stop:** Ctrl-C the web GUI, then `run_brain.sh`, then `run_io.sh` on beast.

**Back to one PC** (everything on beast, as before): stop all three. Then on beast, run
`native/run_launch_everything.sh` and `native/run_web_gui.sh` as usual. Before running anything
one-PC on the main PC itself, run `twopc/connect.sh --off` there.

---

## Part 3: after a change, which PC needs it

Each PC runs its own copy of the workspace. A change only takes effect on the PC that has it.

| What changed | Read by | Then |
|---|---|---|
| the URDF (joint zeros; the calibration tools rewrite it) | **both** (USB PC: motor driver; main PC: TF, MoveIt) | copy to beast (below), restart `run_io.sh` and `run_brain.sh` |
| motor gains (`calibration/motor_gains_*.yaml`) | USB PC | copy to beast, restart `run_io.sh` |
| the motor driver's C++ (`src/openarm_ros2/openarm_hardware`) | USB PC | copy to beast, then on beast `native/build_ws.sh --packages-select openarm_hardware`, restart `run_io.sh` |
| camera / LiDAR mount, arm model, tip corrections, tools, app and box picker code | main PC | restart `run_brain.sh` or the web GUI |

**Main PC to beast** (the hardware files only; beast's `robot.env` is never touched):
```bash
# on the main PC
twopc/sync_to_io.sh mr@beast.local --no-build
```
Use `--no-build` for beast: its `run_io.sh` runs from beast's own native environment.

**Beast to main PC** (edits made on beast, e.g. by a Claude Code session there): run the rsync
from Part 2 step 1 again with `-au` instead of `-a`. The `-u` keeps any file that is newer on the
main PC, such as a calibration you just ran there.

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
| height box ignores the sensor | `BRIDGE_TOPICS` in beast's `twopc/robot.env`; the `domain_bridge` lines in `run_io.sh` |
