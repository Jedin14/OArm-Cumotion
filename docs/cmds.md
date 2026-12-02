# Everyday commands (on beast)

native/run_launch_everything.sh   # terminal 1: robot, MoveIt, cuMotion, camera; arms boot to navigation
# TWO PCs over Wi-Fi (2026-12-02, twopc/README.md): the receiver (robot's PC, USB/CAN; for now beast)
#   runs only the hardware + a beacon on UDP 47600 answering its ID (twopc/robot.env: c60000001);
#   twopc/run_io.sh                 (receiver: motors, D455, L2, vacuum, beacon)   then on the main PC:
#   twopc/run_brain.sh c60000001    (finds it by ID, joins its own ROS domain), native/run_web_gui.sh
#   twopc/connect.sh --list | --off   twopc/check.sh (beacon, clocks, nodes, frame rates)
#   the camera's accelerometer (the box picker's tilt from gravity) is on by itself once its motion
#   sensor is readable -- the RealSense udev rules, once, on beast (then unplug and replug the camera):
#     sudo wget -O /etc/udev/rules.d/99-realsense-libusb.rules https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules
#     sudo udevadm control --reload-rules && sudo udevadm trigger
#     ls -l /dev/iio:device*      # readable by you now (before: crw------- root only)
#   accel:=true / accel:=false force it; the GUI's Box picker card shows TILT ... ACCEL or TF
#   the VACUUM RELAY starts here too (app/vacuum_bridge.py: /beast_arm/vacuum -> the ESP32 by its USB id,
#   /dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_34:CD:B0:16:1D:30-if00, ttyACM0 now):
#   vacuum:=false leaves it out, vacuum_port:=... another port; its lines in this terminal: [vacuum_bridge-N]
#   the 4D LIDAR (Unitree L2, 2026-11-11) starts here too: YOUR driver (4D_lidar's l2_driver, with
#   4D_lidar/install/.../l2.yaml; only the driver, not the stabilizer) and robot/lidar_bridge.py. The L2
#   is in serial mode on /dev/serial/by-id/usb-1a86_USB_Single_Serial_593A033327-if00. The driver spins
#   it up (~25 s from standby to the first cloud) and back to standby at Ctrl-C. Don't run
#   4D_lidar/scripts/l2.sh at the same time (one driver per L2; terminal 1 says so and leaves it out).
#   Mount: 111.3 mm above the centre of the arms' bases, 2.8 mm in front: TF openarm_body_link0 ->
#   l2_lidar FITTED TO THE CAMERA on 2026-11-12 (its cloud laid onto the D455's, the window cleaned;
#   agreement 30% -> 54%): at (-0.0518, 0.0452, 0.8408) -- 6.7 cm behind, 3.9 cm left of the tape
#   measure (0.0154, 0.0062, 0.8457) -- blue (the dome) forward and 21 deg below level, red up and
#   forward leaning left, green to the right: lidar_x:=-0.0518 lidar_y:=0.0452 lidar_z:=0.8408
#   lidar_pitch:=110.9 lidar_yaw:=-1.3 lidar_spin:=161.3 (spin 180 = red straight up-forward). The software takes that mount as set: it cannot
#   aim the L2 -- it must physically sit so. (lidar_tilt:=imu
#   takes the tilt from its accelerometer instead; on 2026-11-12 that read 1.9 g at rest: not trusted.)
#   ONLY TRUE POINTS are shown and used (RViz "LiDAR L2", "Merged camera + LiDAR", the octomap): none
#   while the LiDAR fails a check (then the camera alone); none while the L2 reports its WINDOW DIRTY
#   (chip LIDAR ✕ · dirty window; /lidar/status dirty_pct, limit 15 (wiped it sits at 8-11), held up to 17 so it does not flicker -- 2026-11-12 it was 18%: a shell of
#   false points 0.3-0.9 m in front of it; clean the dome); never a point the camera sees through.
#   The driver's raw cloud stays on /l2/cloud.
#   The CAMERA CHECKS THE MOUNT: the LiDAR's points in the camera's picture must sit at the camera's
#   depth (30%, 4 cm). Upright or tilted/turned otherwise, they don't: the chip says LIDAR ✕ · mount?
#   and the walls stay. lidar_spin:= (deg, default 160) turns it about its own Z
#   (blue in RViz, the dome axis) after the tilt: which side faces where (turned round: +180). Live:
#   ros2 param set /lidar_bridge mount_spin_deg 161.3 / mount_rpy_deg "[0.0, 110.9, -1.3]" (also mount_xyz). RViz: "LiDAR L2" (/lidar/cloud) and "Merged camera + LiDAR" (/merged_cloud,
#   coloured); its work-area cloud goes into the octomap with the camera's (sensors_3d.yaml, l2_lidar).
#   While it works (LIDAR ✓ · walls off) the green walls are off; it stops, is missing or fails the
#   camera's check: the walls are back at the next capture (--lidar-walls always: walls whatever).
#   Args: lidar:=serial (default) | udp | off; lidar_port:= ; lidar_x:= lidar_y:= lidar_z:= (m);
#   lidar_roll:= lidar_pitch:= lidar_yaw:= lidar_spin:= (deg). Its state: ros2 topic echo --once /lidar/status
#   RViz looks in the frame 'level' (gravity straight down): the robot's own frame leans ~5 deg against
#   the room (camera accelerometer 5.3, ceiling in the L2's cloud 4.6). Args level_pitch:=5.3 level_roll:=-0.2
#   (deg; 0 0 = as before). Planning stays in 'world'. No picture in RViz: Fixed Frame back to world.
#   SINCE 2026-11-13 (robot/lidar_bridge.py; all three on by default, each a parameter):
#   - self_filter: the robot is never an object. Points on the arms / hands / body (the URDF's
#     collision shapes at the live TF, body_pad 8 cm for the LiDAR, body_pad_camera 3 cm for the
#     camera) and anything on the way from the LiDAR to them are out of /lidar/cloud,
#     /lidar/cloud_work and /merged_cloud. /lidar/status: self_filter ("on"), robot_points.
#     (MoveIt's own self-filter in sensors_3d.yaml still guards the octomap, 12 cm.)
#   - camera_first: where the camera has a depth it shows that surface (mm-exact) and the
#     LiDAR's points there are dropped; the LiDAR stays where the camera cannot see.
#   - steady_filter: a LiDAR point stays only if its range repeats along its view line over
#     the last 2 s (steady_min 4 points, at most half as many beyond). /lidar/status: unsteady_pct.
#   Measured 2026-11-13 with the box 0.9 m away (dirty 17%): 69% of the L2's points in the
#   camera's view were false; the steady filter keeps 93% of the true and 25% of the false.
#   The L2 near a big box is a +-3 cm instrument at best: the camera does the picking.
#   - range_trim: the L2's ranges are a few cm off, the same at 0.6 and 1.0 m but changing with
#     its window (+1.2 cm at 10% dirty, -2.7 cm at 17%). Where the camera sees the same surface it
#     is right: once a second the median difference is taken off ALL the LiDAR's ranges (settles in
#     ~6 s, at most 5 cm). /lidar/status: range_trim_cm (applied), range_left_cm (what is left).
#   - density_filter: no specks -- a LiDAR point goes on only with >= 8 others within 3 cm over the
#     last 2 s (replay 2026-11-16: isolated work-space voxels 134 -> 52). The gater also removes
#     small islands of camera depth (cv2.filterSpeckles, speckle_px 200, speckle_diff_mm 25).
#   Tests (domain 77): scratchpad speck_test.py (2), trim_test.py (4), selffilter_test.py (5), filter_test.py (8), lidar_test3.py (13).

# SENSOR ALIGN (2026-11-16): move the camera's and the LiDAR's world onto the robot, live, by hand
#   (terminal 1 running; a window on beast's desktop; nothing moves the arm):
#     source native/setup.bash && python3 robot/sensor_align.py
#   The yellow ball in RViz ("Sensor align tip", /sensor_align/markers) is where the robot thinks the
#   working tip is. Hold your palm on the real tip and move the clouds until the palm sits on the ball.
#   Move: Both (camera + LiDAR together) / Camera / LiDAR; buttons move the cloud along X/Y/Z (0.5-20 mm)
#   and turn it about the ball (0.05-2 deg). Fit camera to the arm: its depth onto the arm's model, no
#   motion (a shift only from one posture; it says which way it could not see). Fit LiDAR to the
#   camera: the L2's mount onto what the camera sees (it says how firm). Readouts: camera vs arm (%
#   within 15 mm), LiDAR vs camera. Undo / Revert / Rebuild octomap / Save (camera -> v10.urdf.xacro +
#   cam_org.txt + rebuild; LiDAR -> the lidar_* defaults here). Unsaved: gone at the next terminal 1.
#   After moving the camera, run the Auto calibrate again (the arm model saw the old camera).
#   The L2's HOUSING box (MoveIt obstacle l2_lidar_housing) stays where the L2 physically is
#   (lidar_bridge housing_xyz / housing_rpy_deg / housing_spin_deg, default the 11-13 fit), not at the
#   aligned mount: on 11-16 a by-hand mount 6.4 cm left put the box into openarm_left_link0 (painted red).
#   Test (domain 77, synthetic room): scratchpad align/run_test.sh.

# AUTOMATIC CALIBRATION (web GUI, Calibrate tab; sheets at http://beast:8080/sheets/calib_box_sheets.pdf
#   and /sheets/charuco_board.pdf, or: cd app && python3 -m ctm.calib_box):
#   1 Depth check: hold the A4 board in view -> Depth: capture; move it; 3-5 times -> Depth: fit
#   2 Cal tip: the 170x100x25 marker box on the cup (cup on the cross of face B), arm at pre-pick -> Cal tip (box)
#     ~15 min unattended; reports the tip error on postures it did not fit (mm); the old model is kept in
#     old_version/calibration_backups/arm_model.before_boxcal_*.yaml
#   (results: calibration/ -- arm_model.yaml, armcal_anchors.yaml, touch_corrections.yaml, payload_left.yaml,
#    camera_calibration.yaml, depth_correction.yaml; raw recordings: calibration/armcal_samples/)
# the arm poses (robot/pick_place_states_<arm>.yaml), recorded by hand with the arm put there:
#   cd robot && python3 record_states.py --arm left pre_pick_top_state   # the pose after a TOP pick:
#   near pre_pick, the tool pointing straight down (its tool position is where top picks carry the box)
#   RViz's Goal State list (pre_pick, pre_pick_top, drop, navigation, ...) is a copy in
#   src/openarm_ros2/openarm_bimanual_moveit_config/config/openarm_bimanual.srdf: after re-recording,
#   copy the joints there, then native/build_ws.sh --packages-select openarm_bimanual_moveit_config
#   and restart run_launch_everything.sh
native/run_web_gui.sh             # or: EVERYTHING in one browser page -> http://beast:8080 (from the laptop)
#   click the picture to pick a point; Move, Detect box, Recapture, Return, STOP (Esc); Pick all has its own tab
#   Base correction (Pick and Pick all tabs): for a box it cannot pick, the SHORTEST wheel moves into the zone
#     where that pick works (from the logs' reach checks) -- TOP 38-47 cm ahead, 2 cm right..6 cm left
#     (top_near:= top_far:= top_right:= top_left:=), FRONT 44-50 cm, 6..20 cm left; in the zone and still
#     out of reach: to the zone's middle --
#     only the moves needed ("move left 12 cm"); the base is never driven from here
#   Pick all tab, "No base movement" (on by default): a box out of reach is skipped. Off: Pick all stops
#     at it with an alert (the moves, live as the base moves; also <ns>/base_correction, JSON), and picks
#     it by itself once the box is in place and the base has stopped; Try now / Skip box in the alert
#   Bypass (on by default): Detect box picks the box at once when it can be picked -- no Move to press
#   Pick all: every box in view, one after another (detect, pick, drop, next) -- ONE try per box: a box
#     it cannot pick, or that the camera says is still in its place, is skipped (flagged when the cup touched
#     it; Forget skipped brings them back; one DROPPED off its place is not); the base is never asked to
#     move; STOP ends it. To clear all it can: when no box is left but some were skipped and others
#     taken meanwhile, it goes round again (up to 3 rounds; boxes out of reach for good are skipped at once,
#     no reach check), until a round takes none. Once the arm (and the box on the cup) is out of the
#     camera picture on its way to the drop, it checks the pick and finds + plans the next box meanwhile,
#     so the arm goes straight on when it is back
#     Each box's time and the total: the "Pick all" card under the buttons, the log, and
#     native/logs/pick_all/pick_all_<date_time>.json + .csv; when it ends, a banner + chime + the tab's title
#   Pick tab: navigation / pre-pick, front / top down, teach, ArUco ext, tool lengths
#   Advanced tab: Vacuum On / Off by hand (any time; Off drops a box on the cup), box picker settings, typed target
#   Calibrate tab: live markers with ids, Cal arms, Overlay, Anchor + Refit, camera Calibrate + Apply
#   System tab: the ROS topics (it serves the same arm_state / arm_action as run_pick_stack.sh)
#   options: port:=8090 host:=127.0.0.1 model:=false approach:=top order:=v2 score:=0.4
#            walls_edges:=depth|picture walls_ahead:=0.11  (the green walls where the camera cannot see:
#            from where the DEPTH ends, 11 cm in front of the nearest thing seen; picture / 0.05 = as before
#            2026-11-05: more reach at the sides, but objects in the depth-less bands are invisible)
#            held_velocity:=0.4 (the way back out beside the boxes with the box on, 0..1)
#            top_x_offset:=-0.015 (TOP DOWN: goes down 1.5 cm nearer the robot in x, straight ahead; 0 = as measured)
#            drop_velocity:=0.7 (pre_pick -> drop with the box on, 0..1; was 0.4) correct_speed:=0.02
#            (the correction moves, m/s; 0.04 was less accurate) drop_hold:=1.0 (s at the drop, vacuum off)
#            top_faces:=false (the box picker's face rule, box_picker/src/pick_rules.py: a box on a box
#            by its FRONT, its top only if no front is found -> "TOP ONLY" in the log; true = the larger of
#            front and top anywhere, as before 2026-11-05; also on the Advanced tab, "Face of a box on a box")
#   native/run_web_gui.sh --click     # click-only, like click_to_move: no box model, no Detect box / Pick all / Bypass
#   (run only one of web GUI / pick stack / the OpenCV windows at a time: they all drive the arms)

native/run_pick_stack.sh          # or: the ROS 2 module (box model + arms), window only if there is a display
#   options: gui:=auto|on|off  approach:=auto|top|front  model:=true|false  order:=v1|v2  score:=0.4  walls_edges:=depth|picture  walls_ahead:=0.11
#   everything is under /beast_arm:
#   ros2 topic pub --once /beast_arm/arm_action std_msgs/msg/String "{data: ready_to_pick}"   (or "ready_to_pick top vacuum", "stop"; vacuum = left arm only, finger = right arm only)
#   ros2 topic echo /beast_arm/arm_action/status   # detecting, target_found, picking, checking, pick_complete / pick_unverified: / no_target: / pick_failed: / stopped
#   ros2 topic echo /beast_arm/pick_result --full-length   # the camera's pick check: picked true/false/null, outcome (success, missed, moved, ...)
#   ros2 topic echo /beast_arm/base_adjust          # pick_interfaces/BaseAdjust (out of reach, or 2 failed picks on one box): direction left/right/none + distance_m, sideways only
#   ros2 topic echo /beast_arm/arm_action/phase    # each step: "left approach", "left contact", "left back_out", "left to_drop", ...
#   ros2 topic pub --once /beast_arm/arm_state/cmd std_msgs/msg/String "{data: pre_pick}"     (navigation, return, status)
#   ros2 topic echo /beast_arm/arm_state           # navigation, pre_pick, moving_to_*, detecting, picking, arm_out, ...
#   ros2 service call /beast_arm/arm_state/get std_srvs/srv/Trigger
#   ros2 topic pub --once /beast_arm/held_object/size pick_interfaces/msg/ObjectSize "{height_mm: 170, width_mm: 100, depth_mm: 25}"
#   ros2 topic echo /beast_arm/held_object/state   # none / "left 170x100x25 mm" (attached at contact, released at the drop)
#   ros2 topic pub --once /beast_arm/held_object/release std_msgs/msg/Empty
#   ros2 topic pub --once /beast_arm/stop std_msgs/msg/Empty
#   ros2 topic echo /beast_arm/status --full-length   # everything as one JSON object
#   ros2 topic echo /beast_arm/pick_target         # pick_interfaces/PickTarget: position, approach top/front, tool + arm, face_mm, box_mm (the known size matched to the face)
#   (rebuild the messages after a change: native/build_ws.sh --packages-select pick_interfaces)
#   (after robot/openarm.yml changes -- the tool / held-box spheres -- restart run_launch_everything.sh)

native/run_vacuum_bridge.sh       # the VACUUM RELAY on its own -- only after run_launch_everything.sh vacuum:=false
#   (terminal 1 runs it otherwise): /beast_arm/vacuum (std_msgs/Bool) -> the ESP32, '1' on / '0' off over USB serial
#   port:=/dev/serial/by-id/usb-...  (default: our ESP32 by id; auto: the only one there is -- with several it waits)
#   baud:=115200  resend:=1.0 (the state written again every 1 s: an ESP32 that restarts is switched back)
#   ros2 topic echo /beast_arm/vacuum --qos-durability transient_local    # what it follows
#   (restarting it while a box hangs on the cup can drop it: the ESP32 restarts when the port opens)

native/run_click_to_move.sh       # or: click a point, MOVE (TEACH (t): nudge a touch onto the spot, SAVE)

native/run_calibrate.sh           # CALIBRATION only (the folded pieces on both grippers):
#   live camera view, every ArUco marker outlined with its id
#   CAL ARMS (f)     arm model, front + top-down: marker 11 on the wall 50 cm in front;
#                    confirm the overlay; ~35-40 min; each arm back to pre_pick after its turn
#   CALIBRATE (c)    camera pose from the arms (after moving the camera); APPLY writes it
#   OVERLAY (o)      robot model over the camera image (a check)
#   click + MOVE     test a point: touches it (tool row = tool length) and goes back to pre_pick
#   (the pieces are in the planners here only; the other tools take them out)

(cd app && python3 -m ctm.board --sheet)   # regenerate docs/sheets/gripper_boards.pdf (print at 100 %, fold on the dashed lines)
(cd app && python3 -m ctm.board --live)    # quick camera view of the markers

## STOP WHEN CTRL-C HANGS (2026-11-17)
If terminal 1 keeps printing "user interrupted with ctrl-c (SIGINT) again, ignoring...",
run this from another terminal on beast (asks every stack node to stop, then kills
what is left after 10 s, including the hung `ros2 launch`):

    bash /workspaces/isaac_ros-dev/robot/stop_everything.sh

(It stops only the stack's own programs, this user's, on ROS domain 0 -- not an editor,
`less` or `tail` on one of their files, nor a test on another domain.)

## LIDAR: CAMERA FIRST, HOLES AND 12 CM BEHIND (2026-11-17)
lidar_bridge drops the L2's points wherever the camera speaks for that place: in front
of a camera surface, up to camera_first_behind (0.12 m) behind it, in camera holes up to
camera_first_fill_px (25 px) from a depth, and up to 25 px outside the picture. Reason:
the L2 sat 4-8 cm behind the camera's box faces and its scatter in the camera's edge
holes made voxels 3-4 cm in front of a box, blocking every way in. In a hole and outside
the picture (a depth the camera did not measure there) only the L2 points AT the borrowed
surface go: at most camera_first_fill_front (0.05 m) in front of it -- anything further in
front is something only the L2 sees (thin, dark, shiny, too near) and stays (review fix,
2026-11-17 evening). As before (live, no restart): ros2 param set /lidar_bridge
camera_first_behind 0.04 ; ros2 param set /lidar_bridge camera_first_fill_px 0
The LiDAR mount itself is ~4 cm off the camera (median), range trim stuck at +5 cm:
re-fit it with robot/sensor_align.py (Fit LiDAR to the camera, several arm postures).
#   2026-11-17: Fit LiDAR to the camera reads /lidar/cloud_fit (the bridge's cloud NOT filtered by
#   the camera -- /lidar/cloud lacks exactly the points on the camera's surfaces); restart terminal 1
#   once so the bridge publishes it (an older bridge: the fit falls back to /lidar/cloud, biased).

## PICK ALL: LOOK ONCE, THEN THE ORDER (2026-11-18)
The picker's first look gives the whole grid order (box_model/scene "plan", world coords).
After each pick, with the arm out of the picture, ONE depth frame is compared with the last
look (inside the stack, outside the picked box): unchanged -> the next box of the order is
reach-checked and picked at once (no DETECT BOX); a change elsewhere (>15 mm over a 600 px
patch or 2 % of the stack) -> a full look again. A box the cup weighed is "picked", one it
weighed empty is not -- no camera pick check (it waited ~30 s, "arm still in view", per box).
Off switches (web_gui args): --pick-all-plan off   --pick-all-verify camera
Tune: --plan-change-mm 15 --plan-change-px 600. --approach-settle now 1.5 s (was 2.5).

## MOTOR DROP-OUT, PICK ALL IN VIEW, LIDAR KEEP-OUT (2026-11-18)
- A motor that stops driving (status 1 -> 0, or 9 / 13): the driver holds it at its measured
  position, re-enables it every 0.2 s (max 25), then eases it back to the command at 0.25 rad/s
  (recovery.hpp; motor_gains_*.yaml auto_reenable / reenable_rate). Real faults (8, 10-12, 14)
  are not retried. The app STOPs everything at once (--stop-on-motor-drop on); PICK ALL ends
  saying which motor. Cause seen 11-18 10:48: left joint2, no fault code, during USB "EMI?"
  drop-outs -- a brownout/noise restart. Check its power and CAN cable.
- PICK ALL never asks the picker's camera check (it waited ~30 s with the hand in view): the
  cup's weight, else one depth frame of the box's spot. Full looks only with the arm back at
  pre_pick; a check spoiled by the arm is redone at once when it is back.
- l2_lidar_keepout: the LiDAR housing box grown 12 cm up, 8 cm back, 5 cm right, 1 cm left /
  front (lidar_bridge keepout_pad; all zero: none). >= 16 mm clear of the arm bases / body.
  REPLACED 2026-11-19 by the square box below (keepout_pad is only the fallback now).

## L2 LIDAR MODEL AND KEEP-OUT BOX (2026-11-19)
- RViz draws the real L2 on the robot: link l2_lidar_body in v10.urdf.xacro (fixed on
  openarm_body_link0 at housing_xyz, dome tilted forward 113.4 deg), mesh
  src/openarm_description/meshes/sensors/unitree_l2.stl, made from Unitree's L2 user manual
  drawing (75 x 75 x 65 mm). Drawn only: no collision in the URDF (cuMotion uses
  robot/openarm.urdf). Moved L2? Change the joint origin there, then
      native/build_ws.sh --packages-select openarm_description      (and restart terminal 1)
- l2_lidar_keepout is now a see-through ORANGE box square to the robot (MoveIt + cuMotion both
  plan round it): x -55..100, y -55..65, z 815..1000 mm in openarm_body_link0 -- 6 cm in front
  of the L2, 8 cm above it, 1-2 cm behind / to the sides; 20 mm above both arm bases, 42 mm
  above the body. Of 453 poses the arms really went to, it blocks only the 11-18 10:45 approach
  that passed 24 mm from the L2 (next nearest: 6.9 mm clear).
  While it holds the L2, the green l2_lidar_housing box is taken out of the scene (it only hid
  the model); it comes back if the keep-out is turned off.
      ros2 param set /lidar_bridge keepout_box "[-0.055, 0.12, -0.055, 0.065, 0.815, 1.0]"  # resize
      ros2 param set /lidar_bridge keepout_box "[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]"   # off (-> keepout_pad)
      ros2 param set /lidar_bridge keepout_rgba "[1.0, 0.55, 0.0, 0.3]"           # colour / see-through
  (applied within 3 s). RViz: MotionPlanning -> Scene Geometry -> Show Scene Geometry on.

## IMU AND BOX SIZE TOPICS, PICK ALL CAMERA CHECK (2026-11-18)
- /camera/camera/imu        sensor_msgs/Imu: D455 gyro + accelerometer (unite_imu_method 2); the
                            separate /camera/camera/accel/sample and /gyro/sample stay.
                            launch_everything gyro:=false turns the gyro (and /imu) off.
- /l2/imu                   sensor_msgs/Imu from l2_driver (frame l2_imu); its accelerometer reads
                            ~1.9 g at rest (the L2's own scale) -- not corrected here.
- /beast_arm/box_model/box_size   pick_interfaces/ObjectSize (latched): the target box as measured,
                            mm, no margin (depth 0 = not seen). Every detection.
- /beast_arm/box_model/boxes      std_msgs/String JSON (latched): the target and every box in the
                            order -- xyz (world), approach, cell, face_mm, box_mm {w, h, d}.
  ros2 topic echo /beast_arm/box_model/box_size
- PICK ALL pick check: the cup's weight AND the camera (the box's spot in one depth frame, arm out
  of the picture) after every pick; the weight wins, a disagreement is said; weighed empty but the
  spot emptied = "dropped". --pick-all-verify camera: the picker's own check as before.

## OBSTACLE BOX UNDER THE ARMS (2026-11-19)
- robot/height_box.py (terminal 1 starts it; height_box:=off to leave it out): planning-scene box
  `height_box`, 20 (front-back) x 60 (left-right) x 28 (deep) cm, centred under the arms' centre,
  its top 152 - (x + 10) cm below it, x from /c60000004/vertical_distance; 100 cm while nothing
  has come in for 3 s.
  2026-11-19 later: it goes UP ROUND THE STAND (sent in pieces round the stand's URDF shape, layer
  by layer); only the camera / LiDAR / arm bases hold it down, 1.5 cm under the lowest over it
  (the camera: top <= 0.549 m, x <= ~123.5 cm). Arm links inside it: status arm_in_box (and the
  slider window says ARM IN THE BOX) -- the planners will not start from there.
      ros2 topic echo /height_box/status --qos-durability transient_local
- Test (domain 77): scratchpad test_height_box.py (7 checks, no TF) + test_height_box2.py (6: round
  the stand, held by the camera, arm in the box).

## GUARD ROUND THE CAMERA (2026-11-19)
- robot/camera_guard.py (terminal 1; camera_guard:=off to leave it out): planning-scene object
  `camera_guard`, see-through orange plates round the D455: 20 mm in front (7 mm off the face),
  15 mm at the ends, over the front lip, under both ends. Not one box: the camera sits half in the
  URDF body column, and a box would put the robot in collision with itself. It follows the camera TF,
  and a plate within 3 mm of the body or the arm bases is left out (and logged).
- Before it, cuMotion did not know the camera at all (robot/openarm.urdf has none), and MoveIt
  knew it with no margin. 11 recorded left-arm moves passed 8-15 mm from it (forearm past its left
  end). The guard blocks 12 of 455 recorded poses, all within ~27 mm of the camera.
      ros2 topic echo /camera_guard/status --qos-durability transient_local
      ros2 param set /camera_guard rgba "[1.0, 0.55, 0.0, 0.3]"
- Test (domain 77): scratchpad test_camera_guard.py (5 checks); geometry: cam_guard_eval.py.

## STAND-IN /c60000004/vertical_distance PUBLISHER (2026-11-19)
- For trying the height box without the device (not while the device publishes: two sources):
      ros2 launch robot/vertical_distance.launch.py                     # SLIDER window: x 0..152 cm
                       (0 = sensor right above the box; shows the gap and what height_box says;
                       Fixed / Sweep / Off; gui:=off for no window; slider_min_cm / slider_max_cm)
      ros2 launch robot/vertical_distance.launch.py value_cm:=30        # gap 152-(30+10) = 112 cm
      ros2 launch robot/vertical_distance.launch.py mode:=sweep min_cm:=20 max_cm:=60 period_s:=20
      ros2 launch robot/vertical_distance.launch.py type:=string        # "x cm" text instead of the
                       default sensor_msgs/Range (range = x/100 m, frame c60000004_range; x outside
                       min_range_m..max_range_m 0..1.52 -> +-inf = no reading)
      python3 robot/vertical_distance_pub.py --ros-args -p value_cm:=30 # the same without launch
  While running:
      ros2 param set /vertical_distance_pub value_cm 50
      ros2 param set /vertical_distance_pub mode sweep        # fixed / sweep / off (off: height_box -> 100 cm)

## NO DROP POSE WHILE THE BOX BELOW IS HIGH (2026-11-19)
- While x (/c60000004/vertical_distance, sensor_msgs/Range) reads 87-152 cm, a picked box is let go
  at PRE_PICK: the arm goes straight back to pre_pick, the vacuum goes off there (--drop-hold s),
  the box is taken out of the planners -- never the drop pose (it would collide). Outside that range,
  or no reading for 3 s: the drop pose as before. Said in the log: "x .. cm - the drop pose would
  collide; letting go at pre_pick instead".
      --no-drop-x 87 152      (web GUI / pick stack / click_to_move; "--no-drop-x 0 0": off)
      --vertical-topic /c60000004/vertical_distance
- Test: scratchpad test_no_drop.py (12 checks: 86.9/152.1 drop, 87/100/152 pre_pick, stale, none,
  off, top pick).

## PRESS STOPPED SHORT / DROP POSE BLOCKED (2026-11-19 17:36 fix)
- The first try at 17:36 never reached the box: each press stopped "at the torque limit" (1.0 Nm, the
  vacuum tool's soft limit) 26, 23 and 6 mm into a 31 mm press -- in free air. The shoulder's stick-slip
  swings 0.6-1.2 Nm in 0.5 s, and the soft limit was armed over the whole press (EARLY_CONTACT_M 3 cm;
  the press starts ~3 cm out). 17 of the last 50 recorded presses stopped short like that (11-18, 11-19
  10:13, 10:23, 17:20, 17:36); the next try then "worked" unchanged, by luck.
  Now (app/ctm/robot.py guarded_line): the tool's 1.0 Nm limit at / past the measured surface as before,
  before it only while the tip is not keeping up (< half the commanded speed over 0.35 s: blocked or
  squashing); the arm's 2.0 Nm limit everywhere; contact (stuck + torque rise) armed from 1.5 cm before
  the surface (was 3 cm). Replayed on the 50 recorded presses: the 17 false stops go, the 7 real ones
  at / past the surface unchanged. A box nearer than measured still stops at 1.0 Nm (the tip blocks).
- The drop pose is checked before going (MoveIt's collision check, held box included): in collision
  -> the box is let go at pre_pick, said why. 17:36 / 17:38: at x 84.5 (under --no-drop-x 87) the hand
  was IN the height box; cuMotion tried 3 x 11 s + OMPL (~58 s) and you switched the vacuum off by hand.
- (Replaced 11-20: "weighed nothing -> no drop trip" -- the weighing misses boxes on the cup.)
- Tests: app/tests/ (see below).

## IS THE BOX ON THE CUP? THE CAMERA DECIDES, NOT THE WEIGHING (2026-11-20)
- 11-19 17:36 the cup weighed "nothing" (-36, +4, +5 g) with the box on it: a FRONT-picked box still
  rests on the one below while it is weighed (3 cm out), so the shoulder torques barely see it.
- Now: before the arm moves, one depth frame of the box's spot (the face round the pick point); once
  the arm is back at pre_pick (out of the picture -- checked: the cup and a hanging box are off the
  left edge), the spot again:
    still there (60 % unchanged)  -> nothing taken: no drop trip, the box released from the planners
                                     (unless the cup weighed a box: then the drop, to be safe)
    gone (60 % farther/no reading)-> on the cup: to the drop, even if the weighing said nothing
    cannot tell (hidden, no frames)-> the drop, as always
  The weighing alone never skips the drop any more. --spot-check off: as before (~0.3 s per pick).
- Never left hanging / waiting:
    the drop pose in collision, or x 87-152 cm   -> let go at pre_pick (11-19)
    the drop leg does not plan                   -> one try only (was 3 x 11 s + OMPL), back at
                                                    pre_pick and LET GO there (it used to keep the
                                                    box on the cup)
    no way home                                  -> 2 more tries by itself (via the home posture,
                                                    then with a held box let through the map)
                                                    before "press RETURN"
- The 4D LiDAR is not used for this: it can see the cup at pre_pick, but lidar_bridge drops every point
  within 8 cm of the arm, it is +-3 cm, and it scatters false points near surfaces -- a 54 mm box on
  the cup is not reliably told from air. The sure way: a vacuum pressure sensor on the ESP32.
- Tests (kept in the repo now; the scratchpad is wiped on reboot):
      source native/setup.bash
      PYTHONNOUSERSITE=1 python3 app/tests/test_drop_decisions.py    # 26: drop / let go / spot / retries
      PYTHONNOUSERSITE=1 python3 app/tests/test_press_cap.py          # the guarded press, stick-slip
      python3 app/tests/replay_presses.py                             # the 50 recorded presses

## VACUUM ON THE TOP ROW: SQUARE TO THE FACE OR A BASE MOVE (2026-11-20)
- Why the cup missed the centre on the top row: at shoulder height (box z 0.71, shoulders 0.73) and
  49 cm ahead, the left arm only reached the face with the tool 22-36 deg off square ("tilted 20
  turn -15/-30"). The square ways in there sit at the very edge of reach (no room for the camera's
  last correction) and were dropped. A cup that comes in that oblique touches rim-first, slides off
  the centre as it squashes, and does not hold: the top row 2 of 11 picked today (it weighed 75 g and
  67 g on the cup, then the box stayed in its spot); the one that came in square (12:55) worked.
  Lower rows: square ways in (median 5-7 deg). The face centre itself is not off (the outline is
  6-9 mm big on every row alike).
- Now: --vacuum-face-max 20 (deg; FRONT, tool on): no way in more than 20 deg off square to the face
  (top-down picks keep --vacuum-lean). A top-row box with none -> the base correction, which for a
  box at --high-row-z 0.65 or higher aims at --front-zone-high 0.55 0.60 0.05 0.30 (box 55-60 cm
  ahead, 5-30 cm left) instead of --front-zone 0.44 0.50 0.06 0.20.
- Reach maps (the real reach check on the URDF, deg off the face with room; app/tests/reach_map.py Z):
      z 0.44 (bottom): square 40-50 cm ahead, oblique or none at 55-60
      z 0.58 (middle): square 40-60 cm ahead
      z 0.71 (top):    square only 55-60 cm ahead (45-50: 20-23 deg)
  So one stand-off rarely suits the bottom and the top rows: the base moves back for the top row.
- Test: PYTHONNOUSERSITE=1 python3 app/tests/test_vacuum_face.py   (10, incl. the real reach check)
  To go back: --vacuum-face-max 90 (and --front-zone-high = --front-zone).

## ARM STUCK OUT "IN THE MAP" / EMPTY BOXES (2026-11-23)
- 10:06 top-row pick: after the press (48 mm in) the hand stood in the box face's voxels; the map was
  then re-taken with the arm (and the empty box hanging off-centre on the cup) still at the stack, and
  the LiDAR's +-3 cm scatter put voxels on the hand and the box. MoveIt: "Start state appears to be in
  collision" (<octomap> / openarm_left_hand, held_left) -- cuMotion planned ways home, MoveIt refused
  every one (error -2): 3 rounds of tries and every RETURN, also after the vacuum was switched off.
- Now: when no way home works and the ONLY contacts are this arm's own bodies against <octomap>, it
  goes back the way it came (the approach path backwards -- space it has just come through), then a
  planned way home if needed, with exactly those bodies + hand, fingers, tool, held box let through
  the map (robot.py stuck_out / octomap_trap). Anything else touching (a real object, the other arm):
  not let through, and it says what. The pick / navigation buttons do the same (modes.py), so an arm
  left out across a web GUI restart comes home with "pick mode".
- Empty boxes (~30 g): a weighing of 12-30 g is "a light box or nothing - the camera will tell" (was
  "nothing": pressed again onto a box that may be on the cup). Weighed nothing but the camera sees the
  box gone from its spot -> PICK SUCCESS (a light box), was "dropped". The camera's spot check at
  pre_pick decides the drop (11-20).
- Stuck right now with the OLD web GUI running: RViz MotionPlanning -> "Clear octomap", then RETURN.
- Test: PYTHONNOUSERSITE=1 python3 app/tests/test_unstick.py   (18)

## FASTER RETURN AFTER A PICK (2026-11-23 10:25)
- The 20 s back out at 10:24:58-10:25:18: the unchecked back-out (4 s), the map re-taken with the arm
  still at the stack (2 s), then 10 s of planned ways home refused ("the lead-in onto the plan is not
  clear": the arm/box stood in the fresh map's voxels), then the retrace that worked (4 s).
- Now: the "standing in the map?" check comes BEFORE any planning -- in it: straight back the way it
  came with those bodies let through (else a planned way with them let through). And the map is not
  re-taken after the lift any more (--relook-after-lift on: as before) -- it was what put the voxels
  on the arm. About 12 s less per pick in that case.

## PICK 1 cm OFF THE CENTRE (real) BUT CENTRED IN RVIZ (2026-11-23)
- calibration/arm_model.yaml was fitted 11-13; the camera has been moved by hand 4 times since
  (V8-V11, 11-16 and 11-18, up to 41 mm / 3.75 deg). The arm model learnt the tip through the OLD
  camera -- the two disagree now, and that shows as a fixed offset at the box. The fix: AUTO CALIBRATE
  again (web GUI, ArUco box, ~30 min). A sensor_align nudge is only a stop-gap, and the next Auto
  calibrate fits the arm through the camera again (it would absorb the nudge).

## LIFT AFTER THE TOUCH (2026-11-23)
- FRONT picks: once the cup has touched the box and held it (--hold), straight UP by --lift-after-touch
  (default 0.01 m, at 1 cm/s) before anything pulls the box out -- off the box it stands on, so that one
  and what stands on it are not dragged along. Then the weighing, "off the surface" and the back-out
  all run at that height. The hand/tool/box are let through the camera map for the lift only (they are
  at the face); other objects are still checked. No straight line up: says so, backs out as before.
  Pressing again: down by the lift first (the press stays centred). TOP DOWN picks: unchanged.
      --lift-after-touch 0.02    (2 cm)        --lift-after-touch 0    (off)
- Test: PYTHONNOUSERSITE=1 python3 app/tests/test_lift.py   (13, incl. the URDF: a 1 cm lift solves from
  the contact posture on the bottom, middle and top rows)

## ARMS MOVING ON THEIR OWN / NOT STARTING FROM PRE_PICK (2026-11-23)
- Cause: the boot walk (robot/boot_pre_pick.py, started by terminal 1) waits for the LiDAR and a full
  octomap before it moves -- after a restart a minute or two. The web GUI was already picking by then,
  and the boot walk walked the right arm to navigation via home, then the left one, MID-PICK (10:56:55-
  10:57:08, 11:18:11-11:18:44). Two programs drove the same arms.
- Now: the boot walk stands down by itself when the web GUI / pick stack is up (its node click_to_move
  on the graph) or the arms moved without it -- checked before every step, while it waits for the
  LiDAR, and during its own motion (cancelled). Logged: "... the boot walk stands down".
- And the web GUI no longer trusts its remembered "pick mode": before every pick both arms are checked
  at pre_pick by their joints; if not ("the arms are not at pre_pick any more"), both go there first.
  So every pick, and the leg to the drop, starts from pre_pick again.
- The camera's spot check scales with the box's depth (a 20 mm box: emptied at 12 mm, unchanged within
  8 mm; was 30 / 15 mm -> "cannot tell" on thin boxes).
- Test: PYTHONNOUSERSITE=1 python3 app/tests/test_arm_owner.py   (14)

## PICK ALL LAG: A MINUTE BETWEEN BOXES (2026-11-23 11:57:06-11:58:05)
- Box 2 (top row, nothing planned after it -> no reference frame for the quick depth check; not weighed):
  PICK ALL fell back to the box picker's own pick check -- ~30 s, restarted once ("the arm came into the
  picture meanwhile"), then "CAN'T TELL YET". The touch had already looked at the box's spot at
  pre_pick (11:57:00: "the box left its spot, 100 %") -- not used.
- Now PICK ALL takes the touch's own camera verdict (contact['spot_left']) at once; the picker's slower
  check only when the touch made none. Same in the path without the look-ahead.

## MOTION PROFILE: ACCELERATE, CRUISE, DECELERATE (2026-11-24)
- app/ctm/profile.py: a time-optimal profile on a path kept EXACTLY as planned (only the timing changes,
  so every collision check of the path still stands): at rest at both ends, speeds up to a cruise,
  slows down before the end, every joint's speed / acceleration (and the path's curvature) respected;
  measured on the result and stretched if anything is over.
- Used on: every straight line (line in, off the face, the lift, backing out) -- cruise at
  --line-boost 2 x its speed (max --line-speed-max 0.16 m/s), --line-accel 0.6 m/s^2 empty,
  --held-line-accel 0.12 m/s^2 with a box maybe on the cup; and the way back with a box (the way in
  retraced) -- at --held-joint-accel 0.16 of that move's own peak accelerations (= what velocity 0.4
  gave: no more swing than before) and up to --held-joint-speed 0.7 of its peak speeds.
  Not on: the guarded press (contact detection needs its steady slow speed); the long empty moves
  (cuMotion's own profile at full speed already accelerates / decelerates).
- On the URDF (app/tests/test_profile.py): back out 10 cm with a box 3.33 -> 2.18 s, lift 2 cm 2.00 ->
  1.18 s, way back with a box 3.25 -> 3.00 s (same peak acceleration), line in 5 cm 0.62 -> 0.59 s,
  off the face 3 cm 1.00 -> 1.05 s. ~2 s per pick, and every line now arrives decelerating.
- More speed = more acceleration (the swing of a held box): try --held-line-accel 0.2,
  --held-joint-accel 0.25, --line-boost 2.5 one at a time and watch. --motion-profile off: as before.

## "BLOCKED FROM EVERY WAY IN" AT THE LEFTMOST BOXES (2026-11-24 09:39-09:40)
- Every way in to the leftmost column (the small boxes in the carton) was refused: "the approach
  posture touches something in the map", voxels 11-17 cm in front of the box face at its own height.
  The camera cannot see there: the D455's depth has NO readings in the leftmost ~45 px of the picture
  (stereo: the invalid band) and the hand's spot is off the picture -- only the 4D LiDAR fills that.
  The camera's picture of the same moment (native/cache/box_picker_overlay_last.npz) shows the line of
  sight clear (the colour sees the box face there) and the carton floor continuing to x 0.36 below
  where the voxels were: no wall, no object -- LiDAR fog (false points short of a surface, repeating
  along a view line, so the steady test let it through).
- Now (robot/lidar_bridge.py): points the camera cannot judge (off its picture, in its holes and its
  left band) must satisfy blind_min 8 at their range and blind_ratio 6 x as many as beyond (was 4 / 2
  for all). Simulated (app/tests/test_blind_fog.py): ~85 % of such fog out, real points / a pole kept.
  Where the camera judges, nothing changes. blind_strict:=false: as before.
- The reach check also tries the nearer approach points (8.5 / 7 cm) when the far one stands in the map
  (helps when something stands round the approach point only, not when fog lies along the line in).
- A refusal blocked by the map now saves the LiDAR's last 2 s (points, why each was kept or not, the
  camera view) to native/logs/lidar_dump/ -- if it happens again, that file shows exactly what it was.
- Also: "the face seen (59 x 38 mm) is no face of the 125 x 125 x 54 mm box" -- the dummy size was the
  big box's; set it to these boxes (the picker measured 59 x 39 x 54) or the held box is planned 2x big.
- Restart terminal 1 (lidar_bridge) and the web GUI.

## 10:10:22 "BLOCKED" AT THE LEFTMOST TOP BOX: A REAL OBSTACLE (2026-11-24)
- The dump (native/logs/lidar_dump/lidar_2026-11-24_101022.npz): a solid, steady surface (each point hit
  12-20 times, nothing behind it -- not fog) 8-15 cm in front of the box face, at its height, on its line
  in: the carton's left wall / flap. 24-30 cm from the camera = nearer than the D455 measures (nearest in
  that picture 32.5 cm), so only the LiDAR sees it. The refusal was right; a base move back does not take
  it off the line. Clear the flap / set the carton so it does not overhang that column.

## TOP DOWN OFF / "THE WRIST FEEDBACK IS WRONG" (2026-11-24)
- The tool's weight is already in the motors' gravity feed-forward (WEIGH TOOL 11-16: 0.243 kg, in the
  installed URDF). What the encoders cannot see is play/flex past the motors. TOP DOWN, j2, j5, j6 and j7
  carry almost no gravity load (j2 1.88 -> 0.05 Nm, j7 0.34 -> 0.03), so their gears are not pushed to one
  side: the tool can rest anywhere in the play, differently each pick. j2 moves the cup 0.5 mm per mrad.
- Measure it (read-only, 2 min): arm TOP DOWN over a box, holding still, then
    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tools/play_check.py --arm left
  push the cup gently one way then the other; it prints how far the ENCODERS saw the tip move. Cup moved
  a few mm by eye, encoders well under 1 mm = hidden play.

## CAMERA-LEARNED TIP CORRECTIONS: --tip-learn (2026-11-24)
- At each pick the camera looks at the tool tip at the approach and 3 cm short (the colour outline: exact
  across the view; the other sideways direction from depth on the tool, only with >= 150 depth readings),
  moves the tip onto the line to the box, and REMEMBERS how far the real tip was from where the encoders
  put it -> calibration/tip_learned.yaml (one sample per look: spot, top-down / level, the directions
  really measured, the camera mount + tool it was seen with).
- Next picks near that spot are aimed with that correction from the start. Once >= 4 looks near a spot
  agree within 2.5 mm the camera is SKIPPED there (saves ~1-2 s), except every --tip-learn-recheck 5th
  pick. Looks that scatter (play differing pick to pick) keep the camera on there, every pick, and the
  log says so. The arm hiding the tip: what was learned near there is used.
- Camera moved (sensor_align / cam_org.txt) or the tool changed: the old looks stop applying (kept in the
  file) and it learns again. A misreading (> 6 mm from what the other looks say) is left out; a move
  that made the miss worse goes back.
- Each pick takes its own "no arm" picture at the start (PICK ALL's one look went stale where boxes left).
- See / reset:  cd app; PYTHONNOUSERSITE=1 python3 -m ctm.tip_learn [--clear]
- --tip-learn off: as before (the camera only with --tip-vision log/on). Restart the web GUI only.
- Tests: app/tests/test_tip_learn.py, app/tests/test_play_check.py.

## STIFFER LEFT WRIST: kp 10 -> 15 (2026-11-24, step 1 of 2)
- The push test (play_check.py) found the encoders right but the arm soft (a finger push: ~40 mm sideways,
  ~90 mm fore/aft at the tip). calibration/motor_gains_left.yaml: joints 5-7 kp 15.0, kd 1.0 (were kp 10,
  kd 1.4 / 1.2 / 1.0). Checked by the driver's own parser (native/build/openarm_hardware/test_mit_law:
  GainsFile.ShippedFilesAreValid + all 19 tests pass).
- Read only when the driver starts: restart terminal 1, then look for
    openarm_left_joint5: kp 15.0 kd 1.00 ...   (and joint6, joint7)
  "REJECTED" instead = the compiled law (kp 10) runs.
- Then, arms parked, nothing moving:  PYTHONNOUSERSITE=1 python3 app/tools/arm_check.py --arm left --seconds 60
  within limits (wrist peak-to-peak < 6 mrad) and no buzz from the wrist -> step 2: kp 20 on the three.
- Back: cp old_version/calibration_backups/motor_gains_left.yaml.before_wristkp_20261124-125644
  calibration/motor_gains_left.yaml, restart terminal 1.

## LEFT JOINT 7: +2 deg ZERO CORRECTION IN THE MODEL (2026-11-24 13:21)
- The user: given 90 deg, left link 7 stands at ~92-93 in reality. The encoder read 89.95 (its command,
  0.014 deg off), so the error is after the encoder (its zero, or the vacuum bracket's clocking). On the
  user's call: real = encoder + 2 deg, in the model -- left joint 7's origin turned +2 deg about its axis:
    src/openarm_description/urdf/arm/openarm_arm.xacro   j7_zero 0.034907 (left only), via
    src/openarm_description/urdf/arm/openarm_macro.xacro new zr/zp/zy params (default 0)
    robot/openarm.urdf                                    openarm_left_joint7 origin rpy "0 -0.034907 0"
  openarm_description rebuilt. The generated robot description differs ONLY in that origin; FK checked:
  new model at j7 - 2 deg = old model at j7 (200 random postures), right arm unchanged.
- Effect: RViz / MoveIt / cuMotion / the pick code / the LiDAR self-filter draw link 7 where it really
  is; every pick (a pose asked for) gets joint 7 2 deg less than before (~8-9 mm at the cup). Joint
  values sent as they are (RViz joint sliders, the stored poses pre_pick etc.) move the motor as before
  -- RViz now just shows that pose 2 deg further, as it really is.
- Restart terminal 1 and the web GUI.
- Back: j7_zero 0 in openarm_arm.xacro + rpy "0 0 0" in robot/openarm.urdf (or the
  *.before_j7zero_20261124-132109 backups), native/build_ws.sh --packages-select openarm_description.
- If a level on the stand's column shows the whole robot leaning ~2 deg front/back instead, this
  correction is wrong (the lean looks the same at that pose): take it back.

## TOP DOWN 2 cm OFF, PRESS NOT REACHING, UP-AND-DOWN, WEIGHT RE-PICKS (2026-11-24 14:30)
- 14:16 top-down pick (camera photo native/cache/tip_vision/20261124-141625_left.npz, the model arm
  drawn on it lies on the real arm): the cup hung 17 mm nearer the robot and 7 mm to its left of the
  box-top centre -- at the edge of a 39 mm box; 5 of 6 top-down presses went the whole 2 cm past the
  box top without feeling it.
  Causes: --top-x-offset -0.015 (11-06) = 15 mm; the camera learning's blend blew up along a direction
  it never measured ((-17, -3) mm top down, (-29, -5) mm level from looks of a few mm); the camera's
  top-down tip check read the boxes' print behind the tool as "the tool" and moved the cup on noise,
  and its moves went along an unmeasured direction too (undoing the aim).
- Fixed (app only -- restart the web GUI):
  * ctm/tip_learn.py: only well-measured directions are corrected (eigen-truncation), few looks
    trusted part way. Today's looks now give (-0.6, +1.9) mm top down, (+0.1, -2.6, -0.2) level.
  * the camera tip check / learning: NOT on TOP DOWN (--tip-vision-top on to bring it back); and it
    only ever moves along what it measured.
  * --top-x-offset default 0 (was -0.015).
  * TOP DOWN press: up to --top-past-contact 0.04 past the box top (was 2 cm); it still stops as
    soon as it feels the box. Level stays --past-contact 0.02.
  * after the press: straight up to NEAR and weighed there -- the dip (1 cm past NEAR, then back
    down "to weigh") is gone.
  * the weighing never repeats a pick: no press again on "nothing on the cup" (only when the press
    stopped short / ended above the box), PICK ALL never calls a pick missed on the weighing alone,
    and "empty" is no longer passed to the picker's camera check. The camera decides.
- If the cup still lands ~1 cm off nearer the robot and to its left: that is the direction the j7
  +2 deg correction moves it in this posture (-6.6, +6.6 mm) -- check the column with a level.
- Backups: old_version/calibration_backups/*.before_topfix_20261124-143151 (+ pick_stack.py).

## PICK BY box_model/target_pose; /beast_arm/vacuum_size (2026-11-24 15:20)
- /beast_arm/box_model/target_pose (std_msgs/Float64MultiArray [x y z m, roll pitch yaw deg], world) is
  now what a FRONT pick goes by: right after a detection, a pose that came after the request and lies
  within 5 cm of the detected box sets the position, the face normal (-x) and long edge (y); the approach
  tries straight along the pose's x first -- tilted as given (a box lying turned / tipped: the cup flat on
  its face), up to --pose-max-tilt 45 deg -- then the level ways as before. The log says
  "picking by box_model/target_pose: x= y= z=, roll pitch yaw". No pose (TOP picks, PICK ALL's plan
  boxes, none published): as before. A pose from another box (> 5 cm off): ignored, and said.
- /beast_arm/vacuum_size (std_msgs/Int32, latched + every 1 s): 25 (--vacuum-size-mm).
    ros2 topic echo /beast_arm/vacuum_size
- Restart the web GUI only. Tests: app/tests/test_target_pose.py.

## L2 LiDAR CLOUD ROTATED 45 deg LEFT ABOUT ITS BLUE AXIS (2026-11-24 18:25)
- mount_spin_deg 161.3 -> 206.3 (launch default lidar_spin; terminal 1 was stopped, so it applies at
  the next start): the cloud turned 45 deg about the L2's own Z (blue in RViz, the dome axis).
  116.3 first (18:25, live); the user: the other way. Position, roll /
  pitch / yaw, the drawn L2 and its housing box unchanged.
- (18:12 first try, wrong: yaw +45 turned the whole L2 about the robot's vertical; undone at 18:22,
  files back as before.)
- Camera agreement 55% before, 50-51% at 116.3 (206.3 not yet read). A turn about the dome axis moves the stack's face little
  (it is nearly square to that axis), so this number says little either way.
    ros2 topic echo --once --full-length /lidar/status    # camera_agree_pct, mount_spin_deg
- Reopen robot/sensor_align.py before pressing its LiDAR Save: it still holds spin 161.3 and Save
  writes the spin into the launch defaults.
- Back: ros2 param set /lidar_bridge mount_spin_deg 161.3 (and lidar_spin 161.30 in the launch;
  old_version/calibration_backups/launch_everything.launch.py.before_lidarspin45_20261124-182516).

## PICKS 2 cm LOW; BOX ON THE CUP HIT THE TABLE; OCTOMAP ALWAYS, WITHOUT THE TARGET (2026-11-24 19:40)
- 2 cm low (after the 19:12 auto calibration): the camera tip check saw the front picks at the stack
  7-24 deg off the tool's axis (nearly end-on: the cup hidden behind the hand), read "the tip" off the
  top of the hand, and moved the cup down onto "the line" -- the log's "tip ... z -27 / -13 mm (arm
  model)". Now the check (and --tip-learn) only where the camera sees the tool >= --tip-vision-min-angle
  (30 deg) off its axis -- at this stack: never; the arm model aims. The log says "the camera sees the
  tool nearly end-on here (N deg ...) - no camera tip check; the arm model aims". The 14 corrections
  learned since the calibration were removed (calibration/tip_learned.yaml).
  The arm model's own error on held-out postures is 17 mm mean / 25 mm p90 (autocal: 39 box readings,
  11 dropped): a better run (more readings) would tighten it.
- The box on the cup hit the table: at 19:22 and 19:29 the press felt no contact, so the box was never
  given to the planners (attached) -- yet the vacuum had it; the way home and to the drop were planned
  for a bare cup. Now the box is attached whenever the press reached the box, felt or not (not when it
  stopped short / ended above the surface); the camera's spot check lets it go when it stayed.
  The box on the cup is let through the map only on the straight line out of its own spot -- no more
  "box let through" on the way home, the retrace, or the escape from the map (the arm's own links still).
- Octomap (robot/octomap_gater.py, terminal 1):
  * the box being picked is cut out of it: once chosen (DETECT BOX / the pick stack), its box (face
    centre, normal, long edge, face size, depth; +1.5 cm) goes to /octomap_gater/exclude_box and the
    map is rebuilt -- everything else (the table, the boxes beside) stays. The next capture puts it back.
    Costs one rebuild (~2 s) per detection; --carve-target off: as before.
  * kept up to date: once a second the gater compares the depth picture with the last one passed; when
    2 % of it moved > 3 cm (twice running) it passes 2 frames + the LiDAR -- only while no arm link is in
    the picture (the self-filter's 12 cm padding would clear the table round an arm at the stack).
    Gater params: always, always_period, change_mm, change_frac, view_margin, exclude_margin.
- Restart terminal 1 (the gater) and the web GUI. Tests: app/tests/test_table_fix.py,
  app/tests/test_gater_live.py (domain 77), test_unstick.py updated.
- Backups: old_version/calibration_backups/*.before_tablefix_20261124-193940.

## SENSOR ALIGN: THE LiDAR ABOUT ITS OWN AXES (2026-11-24 20:10)
- robot/sensor_align.py has a box "Turn the LiDAR about its OWN axes (it stays put)": its red, green
  and blue axes, the L2 itself the pivot -- only its cloud turns. Blue (the dome) is mount_spin_deg:
  the 18:35 change ("45 left") is one "+" at step 45. Steps 0.25 .. 90 deg. Undo / Revert / Save carry
  the spin (saved into lidar_spin).
- The old "Turn the cloud about the tip ball" box is unchanged (both sensors, about the yellow ball).
- "Reload from the robot" reads both mounts again; a LiDAR mount changed outside the window (ros2 param
  set, a restart with new defaults) is taken by itself within 2 s -- the window no longer sends an old
  one back.
- Close and reopen sensor_align.py to get it. Test: app/tests/test_sensor_align.py.

## CAMERA STUCK AFTER A RECONNECT; L2 "DIRTY" FROM ITS MOUNT (2026-11-24 20:20)
- 19:58 the D455 dropped off the USB (cables knocked while cleaning the L2); back on the USB, the
  driver stopped at "Error starting device: depth_module.enable_auto_exposure" (get_xu, a failed USB
  control call) and sent nothing -- no camera in RViz, no depth, no octomap from it.
  * the camera is now reset at every start (realsense initial_reset; launch arg camera_reset:=true,
    a few seconds longer to start)
  * robot/camera_watchdog.py (launch arg camera_watchdog:=on): no colour picture for 20 s -> the
    driver's /camera/camera/hw_reset, every 60 s at most, 5 in a row; then it says to replug.
    Status: ros2 topic echo /camera_watchdog/status
  * still nothing after that: unplug the D455's cable at both ends, plug it in, restart terminal 1.
- The L2 read 24-25% "dirty" right after a cleaning: 15% of its returns are 13-23 cm below it (the
  mount and the robot's shoulders), which it counts as dirt. lidar_bridge max_dirty_pct 15 -> 30 (the
  user: "caused by the mounting"); the camera agreement check stays the guard. Live:
    ros2 param set /lidar_bridge max_dirty_pct 30
- Restart terminal 1. Tests: app/tests/test_camera_watchdog.py (domain 77).

## CAN BUSES UP WITH LAUNCH_EVERYTHING (2026-11-24 20:35)
- launch_everything now brings can0 / can1 up first (robot/can_setup.py), before the arms' hardware
  starts: left alone when already CAN-FD 1 M / 5 M, else down -> type can bitrate 1000000 dbitrate
  5000000 fd on -> up; never while a ros2_control_node runs. Not with use_fake_hardware:=true.
- It uses `sudo -n` (launch has no terminal for a password): install the rule once, on beast --
    cd ~/workspaces/isaac_ros-dev
    sudo visudo -cf robot/sudoers-openarm-can && sudo install -m 0440 -o root -g root robot/sudoers-openarm-can /etc/sudoers.d/openarm-can
  It allows exactly those six `ip link set can0/can1 ...` commands for mr, nothing else
  (remove: sudo rm /etc/sudoers.d/openarm-can). Without it the launch prints the lines to run by hand.
- By hand: python3 robot/can_setup.py   Test: app/tests/test_can_setup.py

## CLICK TO MOVE IN THE ADVANCED TAB (2026-11-24 20:50)
- Web GUI, Advanced tab, card "Click to move": switch "Click the picture" on, choose Front / Top and
  Left / Right, click a point in the camera picture -> that point (from the depth there), picked as
  chosen (left = vacuum, right = fingers), whatever the box model would say. Checked first; MOVE goes
  -- as "Move to coordinates" does. Off: clicks on the picture do nothing (the box model picks).
  The choices are remembered in the browser (the switch starts off).
- Restart the web GUI (the click now carries approach + arm); reload the page.
  Test: app/tests/test_click_move.py.

## ONE-MOTION RETURN AFTER A PICK (2026-11-25)

09:19-09:22: the arm stayed out at the stack with the vacuum on. The box on the cup had been
attached at the saved size 125 x 125 x 54 mm (the face seen was 72 x 53), so it overlapped
the neighbours in the camera map; the line back out (at the lifted height) solved 93 %, a
planned "retreat" took 47 s, and every plan home was refused.

Now (FRONT picks, --smooth-return on, the default):
- the face seen is no face of the saved size -> the box SEEN is attached (its face as
  measured + 10 mm, the saved size's depth unless the model saw one)
- after the last press, ONE trajectory: up 20 mm (off the box below), straight out along the
  tool until the box is out of its spot (its depth + 3 cm) - further out while the box still
  stands in something - down onto the approach point it came through, then the way in
  backwards (checked WITH the box), or a plan from that clear point. One accelerate /
  cruise / decelerate: slow while the box leaves its spot (<= 2 cm/s up, <= 6 cm/s out),
  faster after; no stop to weigh at 3 cm (the camera decides at pre_pick, as before)
- no one motion possible -> step by step as before; and there, a box standing in the map
  is pulled further out along the tool (4 / 8 / 12 cm) until clear instead of giving up

    web GUI / pick_stack: --smooth-return off   (the old step-by-step way back)
    test: source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_smooth_return.py
    backups: app/ctm/{profile,robot,touch}.py.before_smooth_20261125, app/pick_stack.py.*, app/click_to_move.py.*

Needs: restart the web GUI (terminal with web_gui.launch.py).

## THE BOX PICKER'S FACE IS FINAL: prefer_top:=false (2026-11-26)

12:13-12:22: a fallen 110 x 110 x 45 box showed a 41 mm front; box_picker said FRONT, but
pick_stack's narrow-front rule (2026-10-29, for 30 mm flat-box ends: a front <= 45 mm on a box
>= 60 mm deep -> its TOP) sent the cup to the top, at the edge of top-down reach, and the try
aborted. The target point itself was right (box_picker prints camera xyz, the topic is world).

Now the web GUI starts with --no-prefer-top: a FRONT stays a FRONT however narrow (the 25 mm
cup on a 41 mm face: 8 mm a side).

    ros2 launch app/launch/web_gui.launch.py prefer_top:=true   # back to the narrow-front rule
    backup: app/launch/web_gui.launch.py.before_prefertop_20261126

Needs: restart the web GUI.

## TOP DOWN: "A JOINT IS 3020 mrad OFF ITS COMMAND" WITH THE TIP 4.5 mm OFF (2026-11-26)

12:13:53: not a motor fault (all motors status 1, tip 4.5 mm from target). The reach check
verifies one arm posture for the tool pointing down (plan['above']); the LEVEL pose up there,
where the arm flies first, was the IK answer seeded with it - and at the edge of reach MoveIt
gave ANOTHER posture (j1 -2.8, j2 +3.0, j3 +2.4 rad from it; cuMotion: "j3 = 1.5708 ...
clamped"). The turn down kept that posture. Every check after it compared with the reach
check's joints: first settle "3016 mrad from command", the correction made it worse, "going
back" settled against those joints again -> "3020 mrad off" -> not going in.
The same at 12:07:30 (3137 mrad): the corrections went fine, but the line in did not solve from
that posture ("3.08 rad - too far for a joint step"). 12:05 (803 mrad): picked, 13 mm off.

Now:
- the level pose is first where the wrist's turn UP from the checked posture ends (the same
  posture by construction), the seeded IK only after that; either is kept only if the turn
  down ends within 0.15 rad (each joint) of the checked posture - else the reach check takes
  its next posture (TURN_SAME, touch._level_above / _level_starts)
- after the turn, the settle, the corrections (and their "going back") and the bad-arrival
  check compare with the joints the turn actually ENDED on; a turn that still ends in
  another posture is said in the GUI and the pick goes on, every move checked as it goes

    test: source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_turn_down.py
    backup: app/ctm/touch.py.before_turn_20261126

Needs: restart the web GUI.

## THE PICK 5 mm DEEPER (2026-11-26 16:10)

The user: "the arm needs to move 5 mm more in z depth for pick and then go up like how it is
doing now and then return back" (16:03-16:07 the cup felt the face, pushed 6 mm, went up and
came back without the box: DROPPED, MISSED).

Now (defaults in click_to_move.py, so the web GUI too):
- --seal-push 0.006 -> 0.011: once the press feels the face, 11 mm further along the tool
- --past-contact 0.02 -> 0.025: when it feels nothing, the press goes 25 mm past the measured
  face (the reach check tries 25 mm first, then 2 cm / 1 cm / 3 mm as before)
- TOP DOWN: the seal push is the same 11 mm; --top-past-contact stays 4 cm
- after it: unchanged - up 20 mm, straight out, back (the one-motion return)

    back to before: web_gui.py ... --seal-push 0.006 --past-contact 0.02
    backup: app/click_to_move.py.before_deeper_20261126

Seen in the same log: every touch today ends with the arm model's tip BELOW the target
(z -5 to -39 mm, mostly -10 to -24), though the camera has the tip on the line 5 cm short.
On a 54-60 mm tall face, 20 mm low puts the 25 mm cup's edge past the face's bottom edge.

Needs: restart the web GUI.
