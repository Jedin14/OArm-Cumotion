"""THE MAIN PC of the two-PC setup (twopc/README.md): all the thinking, none of the USB.

  the TF            robot_state_publisher (from the motors' /joint_states, which come from the USB PC)
  planning          move_group (MoveIt) + cuMotion (GPU); RViz
  the camera        the receiver's /io/camera/... pictures back under /camera/camera/... here,
                    one copy over the network: compressed (link:=wifi, robot/net_image.py unpack)
                    or raw (link:=wired, robot/net_relay.py)
  the octomap       robot/octomap_gater.py (octomap:=static, the default) or all depth frames (live)
  the LiDAR         robot/lidar_bridge.py (its mount from launch_everything.launch.py, as
                    robot/sensor_align.py calibrated it)
  the scene         robot/camera_guard.py, robot/height_box.py, the 'level' frame
  the boot walk     robot/boot_pre_pick.py (waits for the LiDAR and a filled octomap)
  cuMotion status   robot/cumotion_status.py: loading / warming up / ready, with an estimate

Start the receiver first (twopc/run_io.sh there), then on this PC:

    twopc/run_brain.sh [ROBOT_ID]              # finds it, connects, starts this; then
    native/run_web_gui.sh                      # as always (it joins the same robot)
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bringup_common as common          # noqa: E402

WS = common.WS
PY_ENV = {'PYTHONUNBUFFERED': '1'}
CUMOTION_OVERRIDE = os.path.join(WS, 'src', 'isaac_ros_cumotion_override')
OPENARM_YML = os.path.join(WS, 'robot', 'openarm.yml')


def py(script, *args, name=None, respawn=True, condition=None):
    return ExecuteProcess(cmd=['python3', os.path.join(WS, script)] + list(args),
                          output='screen', additional_env=PY_ENV, name=name,
                          respawn=respawn, respawn_delay=2.0, condition=condition)


def on(arg):
    return IfCondition(PythonExpression(
        ["'", LaunchConfiguration(arg), "'.strip().lower() not in ('off', 'false', '0', 'none')"]))


def planning(context):
    """robot_state_publisher, move_group, RViz, cuMotion."""
    from moveit_configs_utils import MoveItConfigsBuilder
    from ament_index_python.packages import get_package_share_directory
    cfg = context.launch_configurations
    pipelines = [p.strip() for p in cfg['pipelines'].split(',') if p.strip()]
    if 'cumotion' not in pipelines:
        pipelines.append('cumotion')
    moveit = (MoveItConfigsBuilder('openarm', package_name='openarm_bimanual_moveit_config')
              .planning_pipelines(pipelines=pipelines, default_planning_pipeline='cumotion')
              .to_moveit_configs().to_dict())
    # 0.05 rad (demo.launch.py): the brakeless shoulder sags ~11 mrad between planning and
    # execution, and MoveIt's 0.01 refused whole trajectories for it
    moveit['trajectory_execution.allowed_start_tolerance'] = 0.05
    nodes = [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             name='robot_state_publisher', output='screen',
             parameters=[{'robot_description': common.robot_description()}]),
        # respawned: it has died with SIGSEGV mid-goal (2026-09-30); the clients re-apply their scene
        Node(package='moveit_ros_move_group', executable='move_group', output='screen',
             parameters=[moveit], respawn=True, respawn_delay=3.0),
        # respawned: SIGFPE in most launches of 2026-09-07; 4 s for its CUDA kernels to load
        Node(package='isaac_ros_cumotion', executable='cumotion_goal_set_planner_node',
             name='cumotion_planner', output='screen', respawn=True, respawn_delay=4.0,
             parameters=[{'robot': OPENARM_YML, 'robot_file': OPENARM_YML,
                          'robot_filepath': OPENARM_YML,
                          'tool_frame': cfg['tool_frame'],
                          'collision_activation_distance': float(cfg['collision_activation_distance'])}],
             additional_env={**PY_ENV, 'PYTHONPATH': CUMOTION_OVERRIDE + ':' + os.environ.get('PYTHONPATH', '')}),
    ]
    if not common.is_off(cfg['use_rviz']):
        rviz_cfg = os.path.join(get_package_share_directory('openarm_bimanual_moveit_config'),
                                'config', 'moveit.rviz')
        nodes.append(Node(package='rviz2', executable='rviz2', name='rviz2', output='log',
                          arguments=['-d', rviz_cfg], parameters=[moveit]))
    return nodes


def sensors(context):
    """The camera relay, the octomap's depth, the LiDAR bridge, the boot walk."""
    cfg = context.launch_configurations
    static = cfg['octomap'].strip().lower() == 'static'
    lidar_on = not common.is_off(cfg['lidar'])
    # static: the gater gets every depth frame and passes on the ones the octomap should see
    depth_out = '/camera/camera/depth/image_rect_raw' + ('_in' if static else '')
    if cfg['link'].strip().lower() == 'wired':
        nodes = [py('robot/net_relay.py',
                    '/io/camera/color/image_raw=/camera/camera/color/image_raw',
                    '/io/camera/aligned_depth_to_color/image_raw=/camera/camera/aligned_depth_to_color/image_raw',
                    f'/io/camera/depth/image_rect_raw={depth_out}', name='net_relay')]
    else:
        nodes = [py('robot/net_image.py', 'unpack',
                    '/io/camera/color/compressed=/camera/camera/color/image_raw',
                    '/io/camera/aligned_depth_to_color/compressed=/camera/camera/aligned_depth_to_color/image_raw',
                    f'/io/camera/depth/compressed={depth_out}', name='net_image_unpack')]
    if static:
        nodes.append(py('robot/octomap_gater.py', name='octomap_gater', respawn=False))
    if lidar_on:
        m = common.lidar_mount()
        nodes.append(py(
            'robot/lidar_bridge.py', '--ros-args',
            '-p', 'in_topic:=/l2/cloud', '-p', 'imu_topic:=/l2/imu',
            '-p', f"mount_xyz:=[{m['lidar_x']}, {m['lidar_y']}, {m['lidar_z']}]",
            '-p', f"mount_rpy_deg:=[{m['lidar_roll']}, {m['lidar_pitch']}, {m['lidar_yaw']}]",
            '-p', f"mount_spin_deg:={m['lidar_spin']}",
            '-p', f"tilt_from_imu:={'true' if m['lidar_tilt'] == 'imu' else 'false'}",
            '-p', f"octomap_live:={'false' if static else 'true'}",
            name='lidar_bridge'))
    if not common.is_off(cfg['boot_pre_pick']):
        nodes.append(py('robot/boot_pre_pick.py', *([] if lidar_on else ['--without-lidar']),
                        name='boot_pre_pick', respawn=False))
    return nodes


def generate_launch_description():
    deg = lambda arg: PythonExpression(['str(', LaunchConfiguration(arg), ' * 0.017453293)'])
    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('link', default_value=os.environ.get('TWO_PC_LINK', 'wifi'),
                              description='wifi: the camera compressed (~30 Mbit/s); wired: raw '
                                          '(~300 Mbit/s, gigabit cable only)'),
        DeclareLaunchArgument('octomap', default_value='static',
                              description='static: the gater decides which depth frames reach the '
                                          'octomap; live: all of them'),
        DeclareLaunchArgument('lidar', default_value='on',
                              description='off: the receiver runs no LiDAR (lidar:=off there too)'),
        DeclareLaunchArgument('boot_pre_pick', default_value='true',
                              description='walk both arms to navigation_state once the world is seen'),
        DeclareLaunchArgument('camera_guard', default_value='on'),
        DeclareLaunchArgument('height_box', default_value='on'),
        DeclareLaunchArgument('tool_frame', default_value='openarm_right_hand_tcp',
                              description="the link cuMotion plans pose goals for"),
        DeclareLaunchArgument('collision_activation_distance', default_value='0.03',
                              description='m cuMotion keeps from every obstacle'),
        DeclareLaunchArgument('pipelines', default_value='ompl,cumotion',
                              description='MoveIt pipelines (cuMotion the default; the app also '
                                          'uses ompl). Add chomp,pilz_industrial_motion_planner '
                                          'only if something needs them'),
        DeclareLaunchArgument('level_pitch', default_value='0.0'),
        DeclareLaunchArgument('level_roll', default_value='0.0'),

        OpaqueFunction(function=planning),
        OpaqueFunction(function=sensors),
        # is cuMotion up yet, how far along, how long still (/cumotion/status, for the web GUI)
        py('robot/cumotion_status.py', name='cumotion_status'),
        py('robot/camera_guard.py', name='camera_guard', condition=on('camera_guard')),
        py('robot/height_box.py', name='height_box', condition=on('height_box')),
        # 'level': RViz's frame with gravity straight down; nothing plans in it
        Node(package='tf2_ros', executable='static_transform_publisher', name='level_frame',
             arguments=['--x', '0', '--y', '0', '--z', '0',
                        '--roll', deg('level_roll'), '--pitch', deg('level_pitch'), '--yaw', '0',
                        '--frame-id', 'level', '--child-frame-id', 'world']),
    ])
