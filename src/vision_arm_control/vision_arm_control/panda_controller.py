"""
Panda Controller ROS 2 Node — EFFORT (TORQUE) CONTROL
======================================================

Subscribes to:
  /target_position  (geometry_msgs/msg/Pose)   x, y, z + orientation.w=yaw
  /gripper_cmd      (std_msgs/msg/String)      "OPEN" or "CLOSED"
  /joint_states     (sensor_msgs/msg/JointState) current joint positions/velocities

Computes inverse kinematics using roboticstoolbox-python (rtb.models.Panda)
then uses a PD controller to compute torques for each joint, publishing to
the Panda's joint_group_effort_controller.

The gripper uses force-based control:
  - CLOSED: apply constant closing force (grips objects via friction)
  - OPEN:   PD control to open fingers to 0.04 m
"""

import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from std_msgs.msg import Float64MultiArray, String
from sensor_msgs.msg import JointState

import roboticstoolbox as rtb
from spatialmath import SE3


class PandaControllerNode(Node):
    """ROS 2 node that receives hand-tracking targets and drives
    the simulated Panda arm via inverse kinematics + PD torque control."""

    # Panda finger joint limits (prismatic, metres)
    FINGER_OPEN = 0.04
    FINGER_CLOSED = 0.0

    # PD gains per joint [Kp, Kd]
    # Joints 1-4: heavy base joints, need higher gains
    # Joints 5-7: lighter wrist joints
    # Finger joints: low gains for compliant grasping
    ARM_GAINS = [
        (600.0, 30.0),   # panda_joint1
        (600.0, 30.0),   # panda_joint2
        (600.0, 30.0),   # panda_joint3
        (600.0, 30.0),   # panda_joint4
        (250.0, 10.0),   # panda_joint5
        (150.0, 10.0),   # panda_joint6
        ( 50.0,  5.0),   # panda_joint7
    ]
    FINGER_GAINS = (20.0, 1.0)  # Kp, Kd for finger PD (open mode)
    FINGER_CLOSE_FORCE = 10.0   # Constant closing force (N) when gripping

    # Max effort per joint (from URDF limits)
    MAX_EFFORT = [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0, 20.0, 20.0]

    # Joint name ordering as published by joint_state_broadcaster
    # (may differ from URDF order — we remap dynamically)
    ARM_JOINT_NAMES = [
        'panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4',
        'panda_joint5', 'panda_joint6', 'panda_joint7',
    ]
    FINGER_JOINT_NAMES = ['panda_finger_joint1', 'panda_finger_joint2']

    def __init__(self):
        super().__init__('panda_controller')

        # ----- roboticstoolbox Panda model -----
        self.panda = rtb.models.Panda()
        # Nominal "ready" configuration as initial IK seed
        self.q_desired = self.panda.qr.copy()  # 7-element desired arm angles
        self.get_logger().info('Panda RTB model loaded.')

        # Desired end-effector pose: pointing straight down
        # roll=180° (pi), pitch=0, yaw=0  →  RotX(pi)
        self.ee_orientation = SE3.Rx(np.pi)

        # ----- Current joint state (from Gazebo) -----
        self.q_current = np.zeros(9)     # 7 arm + 2 finger positions
        self.qd_current = np.zeros(9)    # 7 arm + 2 finger velocities
        self.joint_state_received = False
        self.joint_index_map = None      # maps our order → JointState order

        # ----- Subscribers -----
        self.create_subscription(
            Pose, '/target_position', self._target_cb, 10)
        self.create_subscription(
            String, '/gripper_cmd', self._gripper_cb, 10)
        self.create_subscription(
            JointState, '/joint_states', self._joint_states_cb, 10)

        # ----- Publisher -----
        # Publishes torques to the effort controller
        # Message layout: [τ1..τ7, f_finger1, f_finger2]  (9 floats)
        self.joint_pub = self.create_publisher(
            Float64MultiArray,
            'joint_group_effort_controller/commands',
            10)

        # Gripper state
        self.gripper_open = True

        # Desired finger position
        self.finger_desired = self.FINGER_OPEN

        # ----- PD control timer at 200 Hz -----
        self.control_timer = self.create_timer(1.0 / 200.0, self._control_loop)

        self.get_logger().info(
            'panda_controller (EFFORT) ready.  Waiting for joint states...')

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _joint_states_cb(self, msg: JointState):
        """Read current joint positions and velocities from Gazebo."""
        # Build the index map on first message
        if self.joint_index_map is None:
            all_names = self.ARM_JOINT_NAMES + self.FINGER_JOINT_NAMES
            try:
                self.joint_index_map = [msg.name.index(n) for n in all_names]
            except ValueError as e:
                self.get_logger().warn(
                    f'Joint not found in /joint_states: {e}')
                return
            self.get_logger().info('Joint state mapping established.')

        for i, idx in enumerate(self.joint_index_map):
            self.q_current[i] = msg.position[idx]
            self.qd_current[i] = msg.velocity[idx] if idx < len(msg.velocity) else 0.0

        self.joint_state_received = True

    def _target_cb(self, msg: Pose):
        """Receive target position, solve IK to get desired joint angles."""
        target_x = msg.position.x
        target_y = msg.position.y
        target_z = msg.position.z
        hand_angle = msg.orientation.w

        # Build desired SE3 pose
        T_desired = (SE3(target_x, target_y, target_z)
                     * SE3.Rz(hand_angle)
                     * self.ee_orientation)

        # Solve IK with Levenberg-Marquardt, seeded from last desired
        sol = self.panda.ikine_LM(
            T_desired,
            q0=self.q_desired,
            joint_limits=True,
            mask=[1, 1, 1, 1, 1, 1],   # constrain all 6 DOF
        )

        if sol.success:
            self.q_desired = sol.q.copy()
        else:
            self.get_logger().warn(
                f'IK failed for target ({target_x:.3f}, {target_y:.3f}, '
                f'{target_z:.3f}).  Keeping previous desired angles.')

    def _gripper_cb(self, msg: String):
        """Receive gripper command."""
        cmd = msg.data.strip().upper()
        if cmd == 'CLOSED':
            self.gripper_open = False
            self.finger_desired = self.FINGER_CLOSED
        else:
            self.gripper_open = True
            self.finger_desired = self.FINGER_OPEN

    # ------------------------------------------------------------------
    # PD Control Loop (runs at 200 Hz)
    # ------------------------------------------------------------------
    def _control_loop(self):
        """Compute PD torques and publish to effort controller."""
        if not self.joint_state_received:
            return

        torques = np.zeros(9)

        # --- Arm joints (PD control) ---
        for i in range(7):
            kp, kd = self.ARM_GAINS[i]
            pos_error = self.q_desired[i] - self.q_current[i]
            vel = self.qd_current[i]
            torques[i] = kp * pos_error - kd * vel

        # --- Finger joints ---
        if self.gripper_open:
            # PD control to open position
            for i in range(2):
                idx = 7 + i
                kp, kd = self.FINGER_GAINS
                pos_error = self.finger_desired - self.q_current[idx]
                vel = self.qd_current[idx]
                torques[idx] = kp * pos_error - kd * vel
        else:
            # Constant closing force — physically grips via friction
            torques[7] = -self.FINGER_CLOSE_FORCE   # close finger 1
            torques[8] = -self.FINGER_CLOSE_FORCE   # close finger 2

        # --- Clamp torques to joint limits ---
        for i in range(9):
            torques[i] = np.clip(torques[i], -self.MAX_EFFORT[i], self.MAX_EFFORT[i])

        # --- Publish ---
        cmd = Float64MultiArray()
        cmd.data = torques.tolist()
        self.joint_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = PandaControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
