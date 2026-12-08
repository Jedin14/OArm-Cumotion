"""THE RECEIVER of the two-PC setup (twopc/README.md): the robot's PC, only the hardware.

  the arms      CAN-FD up (robot/can_setup.py), ros2_control (the motor driver) + its controllers
  the camera    the D455 (realsense2_camera) + robot/camera_watchdog.py
  the LiDAR     the Unitree L2's driver (4D_lidar's l2_driver)
  the vacuum    app/vacuum_bridge.py (the ESP32's relay)
  barcode       robot/barcode_capture.py: /barcode_request -> a 1280 x 800 colour picture on /barcode
  the beacon    robot/robot_beacon.py: UDP 47600, answers "who is <ROBOT_ID>?" so the main PC
                finds this PC; this robot's ROS traffic is in its own domain (ROS_DOMAIN_ID)
  domain 0      robot/domain_bridge.py: BRIDGE_TOPICS (the height sensor) from domain 0 into it
  the lift      robot/lift_node.py (2026-12-08): its LDK40 laser -> /c60000004/vertical_distance
                straight in this robot's domain (then never bridged: one source), its servo jogged
                by /lift/jog (the web GUI), /lift/status. lift:=off: none (the bridge then
                carries the height sensor from domain 0 as before)

It plans nothing, sees nothing and decides nothing: the main PC (robot/brain.launch.py) sends the
trajectories, the vacuum on/off and the camera resets; this PC carries them out and publishes what
the hardware measures.

The camera's three big pictures go out raw under /io/camera/... (a cable: the main PC's
robot/net_relay.py takes them) and compressed under /io/camera/.../compressed (Wi-Fi:
robot/net_image.py packs them here, only while the main PC asks, and unpacks them there). Either
way the main PC's programs find them under the usual /camera/camera/... names.

    twopc/run_io.sh                                  # on this PC (twopc/robot.env)
    twopc/run_io.sh lidar:=off vacuum:=false         # without them
    twopc/run_io.sh fake:=true camera:=false lidar:=off vacuum:=false   # no hardware at all
"""
import os
import subprocess
import sys

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction,
                            IncludeLaunchDescription, OpaqueFunction, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node, SetRemap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bringup_common as common          # noqa: E402

WS = common.WS
PY_ENV = {'PYTHONUNBUFFERED': '1'}
LIFT_TOPIC = '/c60000004/vertical_distance'   # robot/lift_node.py's laser (robot/height_box.py's x)

# the camera's big pictures, renamed so nothing on the main PC pulls them raw by accident: the
# main PC takes them through robot/net_relay.py (cable) or robot/net_image.py (Wi-Fi)
CAMERA_REMAPS = [
    ('/camera/camera/color/image_raw', '/io/camera/color/image_raw'),
    ('/camera/camera/aligned_depth_to_color/image_raw', '/io/camera/aligned_depth_to_color/image_raw'),
    ('/camera/camera/depth/image_rect_raw', '/io/camera/depth/image_rect_raw'),
]
# compressed for Wi-Fi, IN=OUT@most frames a second (depth only feeds the octomap: 6 is plenty)
PACK = ['/io/camera/color/image_raw=/io/camera/color/compressed@15',
        '/io/camera/aligned_depth_to_color/image_raw=/io/camera/aligned_depth_to_color/compressed@15',
        '/io/camera/depth/image_rect_raw=/io/camera/depth/compressed@6']


def imu_readable(sensor):
    """The D455's motion sensor readable without root (the RealSense udev rules); without them
    the camera node hung at start with the IMU on (2026-10-29)."""
    import glob
    found = False
    for d in glob.glob('/sys/bus/iio/devices/iio:device*'):
        try:
            if open(os.path.join(d, 'name')).read().strip() != sensor:
                continue
        except OSError:
            continue
        found = True
        if not os.access(os.path.join('/dev', os.path.basename(d)), os.R_OK):
            return False
    return found


def arms(context):
    """CAN up, then the motor driver (ros2_control_node) and, a second later, its controllers."""
    cfg = context.launch_configurations
    fake = not common.is_off(cfg['fake'])
    right, left = cfg['right_can'], cfg['left_can']
    if not fake:
        try:
            import can_setup
            if not can_setup.ensure_can([right, left]):
                print('[io] the CAN buses are not all up: the motor driver will fail to start '
                      'until they are (see [can] above)')
        except Exception as exc:                     # noqa: BLE001 - never stop the launch for it
            print(f'[io] CAN setup: {exc}')
    description = common.robot_description(fake=fake, right_can=right, left_can=left)
    control = Node(package='controller_manager', executable='ros2_control_node', output='both',
                   parameters=[{'robot_description': description}, common.controllers_file()])
    return [control, TimerAction(period=1.0, actions=common.controller_spawner())]


def lidar(context):
    """The L2's driver with its own l2.yaml, or nothing (lidar:=off)."""
    cfg = context.launch_configurations
    mode = cfg['lidar'].strip().lower()
    if common.is_off(mode):
        return []
    running = subprocess.run(['pgrep', '-x', 'l2_driver_node'], capture_output=True,
                             text=True).stdout.split()
    if running:
        print(f'[io] an L2 driver is already running (pid {" ".join(running)}; 4D_lidar/scripts/'
              'l2.sh?): stop it and restart this. No LiDAR until then.')
        return []
    config = os.path.join(WS, '4D_lidar', 'src', 'l2_perception', 'config', 'l2.yaml')
    args = ['--ros-args', '-r', '__node:=l2_driver', '--params-file', config,
            '-p', f"connection:={'udp' if mode == 'udp' else 'serial'}",
            '-p', f"serial_port:={cfg['lidar_port']}",
            '-p', f"lidar_ip:={cfg['lidar_ip']}",
            '-p', f"local_ip:={cfg['lidar_local_ip']}"]
    try:                                             # built into this PC's twopc/install
        from ament_index_python.packages import get_package_prefix
        driver = os.path.join(get_package_prefix('l2_driver'), 'lib', 'l2_driver', 'l2_driver_node')
    except Exception:                                # noqa: BLE001 - or 4D_lidar's own install
        driver = os.path.join(WS, '4D_lidar', 'install', 'l2_driver', 'lib', 'l2_driver',
                              'l2_driver_node')
    if not os.access(driver, os.X_OK):
        print(f'[io] the L2 driver is not built ({driver}): no LiDAR. twopc/build_io.sh builds it.')
        return []
    # work_mode stays -1 (l2.yaml): the L2's stored mode is never written. ~25 s from standby to
    # the first cloud; Ctrl-C stops its rotation (hence the long SIGTERM wait)
    return [ExecuteProcess(cmd=[driver] + args, output='screen', name='l2_driver',
                           respawn=True, respawn_delay=5.0, sigterm_timeout='15')]


def network(context):
    """The beacon (so the main PC finds this robot) and the domain-0 bridge, from twopc/robot.env
    (env.sh exports it; run_io.sh sources that)."""
    env = os.environ.get
    rid, domain = env('ROBOT_ID', ''), env('ROS_DOMAIN_ID', '0')
    if not rid:
        print('[io] no ROBOT_ID (twopc/robot.env, sourced by twopc/run_io.sh): no beacon, the main '
              'PC will not find this robot')
        return []
    nodes = [ExecuteProcess(
        cmd=['python3', os.path.join(WS, 'robot', 'robot_beacon.py'), '--id', rid,
             '--domain', domain, '--iface', env('NET_IFACE', 'wlo1'),
             '--port', env('BEACON_PORT', '47600')],
        output='screen', additional_env=PY_ENV, name='robot_beacon', respawn=True, respawn_delay=2.0)]
    topics = env('BRIDGE_TOPICS', '').split()
    if not common.is_off(context.launch_configurations.get('lift', 'off')) and LIFT_TOPIC in topics:
        # the lift node publishes it in this domain itself: a bridged copy would be a second source
        topics = [t for t in topics if t != LIFT_TOPIC]
        print(f'[io] {LIFT_TOPIC}: from robot/lift_node.py, not bridged (lift:=off bridges it)')
    if topics and domain != '0':
        bridge_env = dict(PY_ENV)
        profile = os.path.join(WS, 'twopc', 'generated', 'fastdds_io_bridge.xml')
        if os.path.exists(profile):
            bridge_env['FASTRTPS_DEFAULT_PROFILES_FILE'] = profile
        nodes.append(ExecuteProcess(
            cmd=['python3', os.path.join(WS, 'robot', 'domain_bridge.py'), '--from', '0',
                 '--to', domain] + topics,
            output='screen', additional_env=bridge_env, name='domain_bridge',
            respawn=True, respawn_delay=2.0))
    return nodes


def generate_launch_description():
    cam_on = IfCondition(LaunchConfiguration('camera'))
    accel_ok = imu_readable('accel_3d')
    gyro_ok = imu_readable('gyro_3d')
    if not accel_ok:
        print('[io] the D455 accelerometer is off: its motion sensor is not readable (install the '
              'RealSense udev rules, then replug the camera). accel:=true forces it on.')

    from ament_index_python.packages import get_package_share_directory
    camera = GroupAction(
        [SetRemap(src=a, dst=b) for a, b in CAMERA_REMAPS] + [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
                launch_arguments={
                    'depth_module.depth_profile': LaunchConfiguration('depth_profile'),
                    'rgb_camera.color_profile': '640x480x15',
                    'pointcloud.enable': 'false',
                    'align_depth.enable': 'true',
                    'enable_color': 'true',
                    'enable_accel': LaunchConfiguration('accel'),
                    'enable_gyro': LaunchConfiguration('gyro'),
                    'unite_imu_method': '2',
                    'initial_reset': LaunchConfiguration('camera_reset'),
                }.items())],
        condition=cam_on)

    return LaunchDescription([
        DeclareLaunchArgument('fake', default_value='false',
                              description='true: simulated motors (no CAN)'),
        DeclareLaunchArgument('right_can', default_value='can0'),
        DeclareLaunchArgument('left_can', default_value='can1'),
        DeclareLaunchArgument('camera', default_value='true'),
        DeclareLaunchArgument('depth_profile', default_value='640x480x15',
                              description='D455 depth WxHxFPS (424x240: ~0.2 m minimum range, '
                                          '640x480: ~0.34 m, 848x480: ~0.45 m)'),
        DeclareLaunchArgument('accel', default_value='true' if accel_ok else 'false'),
        DeclareLaunchArgument('gyro', default_value='true' if (accel_ok and gyro_ok) else 'false'),
        DeclareLaunchArgument('camera_reset', default_value='true',
                              description='reset the D455 at every start (clears a stuck USB state)'),
        DeclareLaunchArgument('camera_watchdog', default_value='on',
                              description='no picture for 20 s -> reset the D455 (up to 5 times)'),
        DeclareLaunchArgument('lidar', default_value='serial', description='serial, udp or off'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/serial/by-id/'
                              'usb-1a86_USB_Single_Serial_593A033327-if00'),
        DeclareLaunchArgument('lidar_ip', default_value='192.168.1.62'),
        DeclareLaunchArgument('lidar_local_ip', default_value='192.168.1.2'),
        DeclareLaunchArgument('barcode', default_value='true',
                              description='robot/barcode_capture.py: /barcode_request -> /barcode'),
        DeclareLaunchArgument('barcode_profile', default_value='1280x800x15',
                              description="the barcode picture's colour profile (the D455's largest)"),
        DeclareLaunchArgument('vacuum', default_value='true'),
        DeclareLaunchArgument('vacuum_port', default_value='/dev/serial/by-id/'
                              'usb-Espressif_USB_JTAG_serial_debug_unit_34:CD:B0:16:1D:30-if00'),
        DeclareLaunchArgument('lift', default_value='on',
                              description='robot/lift_node.py: the lift laser + servo jog (off: none)'),
        DeclareLaunchArgument('lift_port', default_value='/dev/serial/by-id/'
                              'usb-1a86_USB_Serial-if00-port0',
                              description="the LDK40 laser's serial port"),
        DeclareLaunchArgument('lift_can', default_value='can2',
                              description="the lift servo's CAN interface (500 kbit/s; slcand on "
                                          'the bench\'s USB-CAN adapter)'),

        OpaqueFunction(function=arms),
        camera,
        ExecuteProcess(
            cmd=['python3', os.path.join(WS, 'robot', 'camera_watchdog.py'), '--ros-args',
                 '-p', f'topic:={CAMERA_REMAPS[0][1]}'],
            output='screen', additional_env=PY_ENV, name='camera_watchdog',
            respawn=True, respawn_delay=2.0,
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration('camera'), "'.lower() == 'true' and '",
                LaunchConfiguration('camera_watchdog'),
                "'.strip().lower() not in ('off', 'false', '0', 'none')"]))),
        ExecuteProcess(
            cmd=['python3', os.path.join(WS, 'robot', 'net_image.py'), 'pack'] + PACK,
            output='screen', additional_env=PY_ENV, name='net_image_pack',
            respawn=True, respawn_delay=2.0, condition=cam_on),
        # BARCODE PHOTO (2026-12-03): /barcode_request -> one 1280 x 800 colour picture on /barcode
        ExecuteProcess(
            cmd=['python3', os.path.join(WS, 'robot', 'barcode_capture.py'), '--ros-args',
                 '-p', f'color_topic:={CAMERA_REMAPS[0][1]}',
                 '-p', ['full_profile:=', LaunchConfiguration('barcode_profile')]],
            output='screen', additional_env=PY_ENV, name='barcode_capture',
            respawn=True, respawn_delay=2.0,
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration('camera'), "'.lower() == 'true' and '",
                LaunchConfiguration('barcode'), "'.lower() == 'true'"]))),
        OpaqueFunction(function=lidar),
        OpaqueFunction(function=network),
        # it reopens the port itself when the ESP32 is unplugged; respawned only if it dies anyway
        ExecuteProcess(
            cmd=['python3', os.path.join(WS, 'app', 'vacuum_bridge.py'), '--ros-args',
                 '-p', ['port:=', LaunchConfiguration('vacuum_port')]],
            output='screen', additional_env=PY_ENV, name='vacuum_bridge',
            respawn=True, respawn_delay=2.0,
            condition=IfCondition(LaunchConfiguration('vacuum'))),
        # THE LIFT (2026-12-08): reconnects to the laser / the CAN bus by itself; the servo is
        # energised only at the first jog
        ExecuteProcess(
            cmd=['python3', os.path.join(WS, 'robot', 'lift_node.py'), '--ros-args',
                 '-p', ['serial_port:=', LaunchConfiguration('lift_port')],
                 '-p', ['can_interface:=', LaunchConfiguration('lift_can')],
                 '-p', f'distance_topic:={LIFT_TOPIC}'],
            output='screen', additional_env=PY_ENV, name='lift_node',
            respawn=True, respawn_delay=2.0,
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration('lift'),
                "'.strip().lower() not in ('off', 'false', '0', 'no', 'none', '')"]))),
    ])
