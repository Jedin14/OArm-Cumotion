"""Shared by the two-PC launch files (robot/io.launch.py, robot/brain.launch.py; twopc/README.md).

One place for what both PCs must agree on: the robot description (the motors' PC needs it for
ros2_control, the main PC for the TF) and the LiDAR mount (calibrated by robot/sensor_align.py,
which writes it into launch_everything.launch.py -- read from there, so the one-PC and the
two-PC setups always use the same values).
"""
import os
import re

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCH_EVERYTHING = os.path.join(WS, 'robot', 'launch_everything.launch.py')

# the LiDAR mount as of 2026-11-24, used only if launch_everything.launch.py can't be read
LIDAR_MOUNT_FALLBACK = {
    'lidar_x': '-0.0416', 'lidar_y': '-0.0388', 'lidar_z': '0.9021',
    'lidar_roll': '3.21', 'lidar_pitch': '117.66', 'lidar_yaw': '-0.11',
    'lidar_spin': '206.30', 'lidar_tilt': 'measured',
}


def is_off(value):
    return str(value).strip().lower() in ('off', 'false', '0', 'no', 'none', '')


def robot_description(fake=False, right_can='can0', left_can='can1', can_fd=True):
    """The URDF as demo.launch.py renders it (v10.urdf.xacro, bimanual, with ros2_control)."""
    import xacro
    from ament_index_python.packages import get_package_share_directory
    path = os.path.join(get_package_share_directory('openarm_description'),
                        'urdf', 'robot', 'v10.urdf.xacro')
    return xacro.process_file(path, mappings={
        'arm_type': 'v10',
        'bimanual': 'true',
        'use_fake_hardware': 'true' if fake else 'false',
        'ros2_control': 'true',
        'can_fd': 'true' if can_fd else 'false',
        'left_can_interface': left_can,
        'right_can_interface': right_can,
    }).toprettyxml(indent='  ')


def controllers_file():
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('openarm_bringup'), 'config',
                        'v10_controllers', 'openarm_v10_bimanual_controllers.yaml')


CONTROLLERS = ['joint_state_broadcaster',
               'left_joint_trajectory_controller', 'right_joint_trajectory_controller',
               'left_gripper_controller', 'right_gripper_controller']


def controller_spawner():
    """ONE spawner for every controller, tried up to 3 times (demo.launch.py, 2026-10-29: several
    spawners at once sometimes hung for good on their first service call)."""
    from launch.actions import LogInfo, RegisterEventHandler, TimerAction
    from launch.event_handlers import OnProcessExit
    from launch_ros.actions import Node

    tries = {'n': 0}

    def make():
        return Node(package='controller_manager', executable='spawner',
                    arguments=CONTROLLERS + ['-c', '/controller_manager',
                                             '--controller-manager-timeout', '60',
                                             '--service-call-timeout', '15'])

    def on_exit(event, _context):
        if event.returncode == 0:
            return []
        if tries['n'] >= 2:
            return [LogInfo(msg='controller spawner failed 3 times - the arms cannot move; '
                                'check the CAN buses and restart')]
        tries['n'] += 1
        again = make()
        return [LogInfo(msg=f'controller spawner failed (exit {event.returncode}) - '
                            f"trying again ({tries['n']}/2)"),
                TimerAction(period=2.0, actions=[
                    again, RegisterEventHandler(OnProcessExit(target_action=again,
                                                              on_exit=on_exit))])]

    first = make()
    return [first, RegisterEventHandler(OnProcessExit(target_action=first, on_exit=on_exit))]


def lidar_mount():
    """The lidar_* defaults in launch_everything.launch.py (what sensor_align.py last wrote)."""
    values = dict(LIDAR_MOUNT_FALLBACK)
    try:
        with open(LAUNCH_EVERYTHING) as handle:
            src = handle.read()
    except OSError:
        print(f'[two-pc] {LAUNCH_EVERYTHING} not readable: the LiDAR mount of 2026-11-24 is used')
        return values
    for key in values:
        m = re.search(rf"DeclareLaunchArgument\('{key}', default_value='([^']*)'", src)
        if m:
            values[key] = m.group(1)
    return values
