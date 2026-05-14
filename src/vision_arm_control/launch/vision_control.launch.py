import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    panda_gazebo_dir = get_package_share_directory('panda_ros2_gazebo')
    
    # 1. Bring up Gazebo and the controllers
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(panda_gazebo_dir, 'gazebo.launch.py')
        )
    )

    # 2. Start the vision tracking (uses webcam)
    hand_tracker_node = Node(
        package='vision_arm_control',
        executable='hand_tracker',
        name='hand_tracker',
        output='screen'
    )

    # 3. Start the IK controller. 
    # We use a 3 second delay to ensure Gazebo is fully spawned before throwing targets at it!
    panda_controller_node = Node(
        package='vision_arm_control',
        executable='panda_controller',
        name='panda_controller',
        output='screen'
    )
    
    delayed_controller = TimerAction(
        period=3.0,
        actions=[panda_controller_node]
    )

    # 4. Spawn the interactive box in Gazebo (after Gazebo is ready)
    box_sdf_path = os.path.join(
        panda_gazebo_dir, 'description', 'models', 'box', 'box.sdf')
    spawn_box = TimerAction(
        period=4.0,
        actions=[ExecuteProcess(
            cmd=[
                'ros2', 'run', 'gazebo_ros', 'spawn_entity.py',
                '-entity', 'box',
                '-file', box_sdf_path,
                '-x', '0.5', '-y', '0.0', '-z', '0.05',
            ],
            output='screen'
        )]
    )

    # 5. Start the grasp manager (handles grasping for position-controlled arm)
    grasp_manager_node = Node(
        package='vision_arm_control',
        executable='grasp_manager',
        name='grasp_manager',
        output='screen'
    )

    delayed_grasp_manager = TimerAction(
        period=5.0,
        actions=[grasp_manager_node]
    )

    # 6. Start PlotJuggler (delayed slightly to ensure Gazebo is fully up)
    layout_path = os.path.join(get_package_share_directory('vision_arm_control'), 'launch', 'layout.xml')
    plotjuggler_node = Node(
        package='plotjuggler',
        executable='plotjuggler',
        name='plotjuggler',
        arguments=['-l', layout_path],
        output='screen'
    )
    delayed_plotjuggler = TimerAction(
        period=8.0,
        actions=[plotjuggler_node]
    )

    return LaunchDescription([
        gazebo_launch,
        hand_tracker_node,
        delayed_controller,
        spawn_box,
        delayed_grasp_manager,
        delayed_plotjuggler
    ])
