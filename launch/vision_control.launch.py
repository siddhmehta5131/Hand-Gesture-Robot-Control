import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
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

    return LaunchDescription([
        gazebo_launch,
        hand_tracker_node,
        delayed_controller
    ])
