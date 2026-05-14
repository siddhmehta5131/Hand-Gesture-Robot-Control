# Hand Gesture Robot Control

A complete ROS 2 workspace for simulating and controlling a Franka Emika Panda robotic arm in Gazebo using hand gestures tracked via MediaPipe and a standard webcam.

This repository includes the entire workspace setup, allowing for out-of-the-box simulation, kinematic control, and real-time visualization.

## 🚀 Features
- **Real-Time Hand Tracking**: Uses MediaPipe to track hand landmarks (XYZ coordinates and Yaw wrist rotation) via webcam.
- **Dynamic Inverse Kinematics**: Maps hand movements to the robotic arm's joint states using `roboticstoolbox-python`.
- **Pinch-to-Grasp**: Intuitive gripper control by simply pinching your index finger and thumb together.
- **Gazebo Simulation**: Simulates the Franka Emika Panda arm with full position controllers in Gazebo Classic.
- **Live Visualization**: Integrates PlotJuggler for real-time monitoring of joint angles, velocities, and torques.
- **Master Launch**: A single launch file brings up Gazebo, controllers, tracking nodes, and PlotJuggler visualization automatically.

## 📦 Packages Included
- `vision_arm_control`: Core logic for MediaPipe hand tracking, IK calculation, and publishing commands to the robot.
- `panda_ros2_gazebo`: Gazebo simulation environments, URDFs, and controller configurations for the Panda arm.
- `panda_teleop`: Additional utilities for teleoperation and setpoint control.

## 🛠️ Setup Instructions (Ubuntu 22.04)

### 1. Install ROS 2 Humble
Follow the official documentation to install ROS 2 Desktop on Ubuntu 22.04:
[ROS 2 Humble Installation Instruction](https://docs.ros.org/en/humble/Installation.html)

### 2. Install System Dependencies
Install required ROS 2 control binaries and build tools:
```bash
sudo apt update
sudo apt install -y python3-colcon-common-extensions git python3-vcstool python3-pip
sudo apt install -y ros-humble-gazebo-ros2-control ros-humble-hardware-interface ros-humble-ros2-controllers ros-humble-ros2-control ros-humble-control-toolbox ros-humble-gazebo-dev ros-humble-gazebo-ros ros-humble-joint-state-publisher-gui ros-humble-test-msgs ros-humble-xacro ros-humble-plotjuggler-ros
```

Install the Python machine vision and robotics libraries:
```bash
pip3 install "scipy<1.12.0" "opencv-python==4.9.0.80" "opencv-contrib-python==4.9.0.80" roboticstoolbox-python mediapipe spatialmath-python
```
*(Note: It is crucial to keep `scipy<1.12.0` and the selected `opencv-python` versions to avoid deprecation breaking changes with `roboticstoolbox-python`).*

### 3. Clone and Build the Workspace

```bash
# Clone the repository
git clone https://github.com/siddhmehta5131/Hand-Gesture-Robot-Control.git
cd Hand-Gesture-Robot-Control

# Build the workspace
colcon build --symlink-install

# Source the workspace
source install/setup.bash
```

## 🎮 Running the Simulation

Launch everything with a single command! This boots up Gazebo, loads the Panda arm controllers, opens your webcam with MediaPipe tracking, and starts PlotJuggler for telemetry.

```bash
ros2 launch vision_arm_control vision_control.launch.py
```

### ✋ Controls
* **Movement**: Keep your hand parallel to the camera to move in the XY plane. Push towards the camera to move down (Z-axis). 
* **Rotation**: Twist your wrist to control the robot's end-effector Yaw.
* **Grasping**: Pinch your thumb and index finger together to close the gripper and pick up objects.

## 📈 Data Visualization
The project includes a pre-configured PlotJuggler layout that automatically connects to the simulation topics. When you launch the project, PlotJuggler will open with tabs to visualize:
- Joint Angles (q)
- Joint Velocities (dq)
- Joint Torques (tau)
- Target Setpoints
