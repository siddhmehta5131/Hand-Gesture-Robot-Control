# Hand Gesture Robot Control

Control a simulated Franka Emika Panda robotic arm using hand gestures and computer vision!
This project uses **ROS 2 Humble**, **Gazebo Classic**, and **MediaPipe** to track your hand via webcam and map your movements to the robot using dynamic Inverse Kinematics (via the `roboticstoolbox-python` library).

## Features
- **Dynamic Inverse Kinematics**: Maps XYZ and Yaw (wrist rotation) from your hand directly to the robot arm.
- **Pinch-to-Grasp**: Pinch your index finger and thumb together to close the robot's gripper in Gazebo.
- **One-Click Launch**: A master launch file brings up Gazebo, controllers, and the webcam tracker automatically.

## Setup Instructions (Scratch / Vanilla Ubuntu 22.04)

### 1. Install ROS 2 Humble
Follow the official documentation to install ROS 2 Desktop on Ubuntu 22.04:
[ROS 2 Humble Installation Instruction](https://docs.ros.org/en/humble/Installation.html)

### 2. Install Project Dependencies
Install standard build tools and ROS 2 control binaries required to spawn the robot in Gazebo natively on Humble:
```bash
sudo apt update
sudo apt install -y python3-colcon-common-extensions git python3-vcstool python3-pip
sudo apt install -y ros-humble-gazebo-ros2-control ros-humble-hardware-interface ros-humble-ros2-controllers ros-humble-ros2-control ros-humble-control-toolbox ros-humble-gazebo-dev ros-humble-gazebo-ros ros-humble-joint-state-publisher-gui ros-humble-test-msgs ros-humble-xacro
```

Install the Python machine vision and robotics libraries:
```bash
pip3 install "scipy<1.12.0" "opencv-python==4.9.0.80" "opencv-contrib-python==4.9.0.80" roboticstoolbox-python mediapipe spatialmath-python
```
*(Note: It is crucial to keep `scipy<1.12.0` and the selected `opencv-python` versions to avoid deprecation breaking changes with `roboticstoolbox-python`).*

### 3. Setup Workspace
Create a ROS 2 workspace, clone the simulated environments, and clone this gesture control package.

```bash
mkdir -p ~/robotics_ws/src
cd ~/robotics_ws/src

# Clone the Panda Gazebo Simulation
git clone https://github.com/nicholaspalomo/panda_ros2_gazebo.git

# Clone this Hand Gesture Control package
git clone https://github.com/siddhmehta5131/Hand-Gesture-Robot-Control.git vision_arm_control
```

> **Important Fix for ROS 2 Humble**: The `panda_ros2_gazebo` package defaults to custom Foxy controllers. To make it work cleanly with native Humble binaries, apply this quick patch:
> 1. Open `~/robotics_ws/src/panda_ros2_gazebo/description/models/panda/panda.urdf` and change all 9 `<command_interface name="effort">` tags to `<command_interface name="position">`.
> 2. Open `~/robotics_ws/src/panda_ros2_gazebo/config/ros_control.yaml` and change the `joint_group_position_controller` type from `effort_controllers/JointGroupPositionController` to `position_controllers/JointGroupPositionController`. You can delete the `gains:` section below it.

### 4. Build the Workspace
Build the packages and source your local environment.
```bash
cd ~/robotics_ws
colcon build --symlink-install
source install/setup.bash
```

## Running the Project
Launch everything with a single command! This will boot up Gazebo, load the Panda arm controllers, pop open your webcam with MediaPipe tracking, and begin sending Inverse Kinematics commands in real-time.

```bash
ros2 launch vision_arm_control vision_control.launch.py
```

* Ensure your room is well lit.
* Keep your hand parallel to the camera to move XY. Push towards the camera to move Z. 
* Twist your wrist to control robot Yaw.
* Pinch fingers to close the gripper.
