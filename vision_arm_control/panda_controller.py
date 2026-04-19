"""
Panda Controller ROS 2 Node
============================

Subscribes to:
  /target_position  (geometry_msgs/msg/Point)   x, y, z=hand_angle (radians)
  /gripper_cmd      (std_msgs/msg/String)       "OPEN" or "CLOSED"

Computes inverse kinematics using roboticstoolbox-python (rtb.models.Panda)
and publishes 7 arm joint angles + 2 finger positions to the Panda's
joint_group_position_controller.

IK constraints:
  - X and Y come from /target_position
  - Z is fixed at 0.2 m
  - End-effector points straight down: roll=180°, pitch=0°, yaw=0°
  - Solver: ikine_LM (Levenberg-Marquardt)
"""

import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from std_msgs.msg import Float64MultiArray, String

import roboticstoolbox as rtb
from spatialmath import SE3


class PandaControllerNode(Node):
    """ROS 2 node that receives hand-tracking targets and drives
    the simulated Panda arm via inverse kinematics."""

    # Panda finger joint limits (prismatic, metres)
    FINGER_OPEN = 0.04
    FINGER_CLOSED = 0.0

    # Fixed end-effector height above the table
    FIXED_Z = 0.2

    def __init__(self):
        super().__init__('panda_controller')

        # ----- roboticstoolbox Panda model -----
        self.panda = rtb.models.Panda()
        # Nominal "ready" configuration as initial IK seed
        self.q_current = self.panda.qr.copy()  # ready pose
        self.get_logger().info('Panda RTB model loaded.')

        # Desired end-effector pose: pointing straight down
        # roll=180° (pi), pitch=0, yaw=0  →  RotX(pi)
        self.ee_orientation = SE3.Rx(np.pi)

        # ----- Subscribers -----
        self.create_subscription(
            Point, '/target_position', self._target_cb, 10)
        self.create_subscription(
            String, '/gripper_cmd', self._gripper_cb, 10)

        # ----- Publisher -----
        # Publishes to the Panda joint_group_position_controller
        # Message layout: [j1..j7, finger1, finger2]  (9 floats)
        self.joint_pub = self.create_publisher(
            Float64MultiArray,
            'joint_group_position_controller/commands',
            10)

        # Gripper state
        self.gripper_open = True

        self.get_logger().info('panda_controller node ready.  Waiting for targets...')

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _target_cb(self, msg: Point):
        """Receive target position, solve IK, and publish joint commands."""
        target_x = msg.x
        target_y = msg.y
        # msg.z carries the hand_angle but we enforce fixed orientation
        # so it is logged but not used for the EE rotation.

        # Build desired SE3 pose
        # Apply the hand angle (msg.z) as a Yaw rotation (Rz) around the world Z-axis
        T_desired = SE3(target_x, target_y, self.FIXED_Z) * SE3.Rz(msg.z) * self.ee_orientation

        # Solve IK with Levenberg-Marquardt, seeded from last solution
        sol = self.panda.ikine_LM(
            T_desired,
            q0=self.q_current,
            joint_limits=True,
            mask=[1, 1, 1, 1, 1, 1],   # constrain all 6 DOF
        )

        if sol.success:
            self.q_current = sol.q.copy()
            self._publish_joints(sol.q)
        else:
            self.get_logger().warn(
                f'IK failed for target ({target_x:.3f}, {target_y:.3f}, '
                f'{self.FIXED_Z}).  Keeping previous joints.')

    def _gripper_cb(self, msg: String):
        """Receive gripper command and republish joint commands with
        updated finger positions."""
        cmd = msg.data.strip().upper()
        if cmd == 'CLOSED':
            self.gripper_open = False
        else:
            self.gripper_open = True

        # Re-publish the current arm joints with the new gripper state
        self._publish_joints(self.q_current)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _publish_joints(self, q_arm):
        """Compose and publish the 9-element Float64MultiArray
        (7 arm joints + 2 finger joints)."""
        finger_val = self.FINGER_OPEN if self.gripper_open else self.FINGER_CLOSED

        cmd = Float64MultiArray()
        cmd.data = list(q_arm.flatten()[:7]) + [finger_val, finger_val]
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
