#!/usr/bin/env python3
"""
Grasp Manager ROS 2 Node
=========================

Solves the fundamental problem with position-controlled robots in Gazebo:
the position controller overrides contact physics, causing the arm to pass
through objects.

This node monitors the gripper state and the proximity of the spawned box
to the end-effector.  When the gripper closes AND the box is within grasp
range, the node continuously updates the box's pose via Gazebo's
SetEntityState service so that the box "sticks" to the hand.

Subscribes to:
  /gripper_cmd             (std_msgs/String)        "OPEN" or "CLOSED"
  /gazebo/link_states      (gazebo_msgs/LinkStates)  all link poses
  /gazebo/model_states     (gazebo_msgs/ModelStates) all model poses

Uses service:
  /gazebo/set_entity_state (gazebo_msgs/SetEntityState)
"""

import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from gazebo_msgs.msg import LinkStates, ModelStates
from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import Pose, Twist, Quaternion


def quat_to_matrix(q):
    """Convert a geometry_msgs Quaternion to a 3x3 rotation matrix."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def matrix_to_quat(R):
    """Convert a 3x3 rotation matrix back to a Quaternion msg."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = Quaternion()
    q.x, q.y, q.z, q.w = float(x), float(y), float(z), float(w)
    return q


class GraspManagerNode(Node):
    """Monitors gripper + box proximity and simulates grasping by
    teleporting the box to track the end-effector."""

    # Name of the spawned box model in Gazebo
    BOX_MODEL_NAME = 'box'
    # Panda hand link as it appears in /gazebo/link_states
    # Gazebo prefixes with the model entity name
    EE_LINK_NAME = 'panda::panda_hand'
    # Maximum distance (m) between EE and box centre to allow a grasp
    GRASP_THRESHOLD = 0.12
    # Update rate for tracking (Hz)
    TRACK_HZ = 50.0

    def __init__(self):
        super().__init__('grasp_manager')

        # ---- state ----
        self.gripper_closed = False
        self.grasping = False
        # Offset from EE to box *in EE local frame* at the moment of grasp
        self.local_offset = None
        # Rotation from EE orientation to box orientation at grasp
        self.local_rot_offset = None

        self.ee_pose: Pose = None
        self.box_pose: Pose = None

        # ---- subscribers ----
        self.create_subscription(
            String, '/gripper_cmd', self._gripper_cb, 10)
        self.create_subscription(
            LinkStates, '/gazebo/link_states', self._link_states_cb, 10)
        self.create_subscription(
            ModelStates, '/gazebo/model_states', self._model_states_cb, 10)

        # ---- service client ----
        self.set_state_cli = self.create_client(
            SetEntityState, '/gazebo/set_entity_state')

        # ---- tracking timer ----
        self.track_timer = self.create_timer(
            1.0 / self.TRACK_HZ, self._update_grasp)

        self.get_logger().info(
            'GraspManager ready  –  waiting for gripper commands …')

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _gripper_cb(self, msg: String):
        cmd = msg.data.strip().upper()
        was_closed = self.gripper_closed
        self.gripper_closed = (cmd == 'CLOSED')

        if self.gripper_closed and not was_closed:
            self._try_grasp()
        elif not self.gripper_closed and was_closed:
            if self.grasping:
                self.get_logger().info('Released box.')
            self.grasping = False
            self.local_offset = None
            self.local_rot_offset = None

    def _link_states_cb(self, msg: LinkStates):
        try:
            idx = msg.name.index(self.EE_LINK_NAME)
            self.ee_pose = msg.pose[idx]
        except ValueError:
            pass  # link not yet published

    def _model_states_cb(self, msg: ModelStates):
        try:
            idx = msg.name.index(self.BOX_MODEL_NAME)
            # Only update the "free" pose when NOT grasping
            if not self.grasping:
                self.box_pose = msg.pose[idx]
        except ValueError:
            pass  # box not spawned yet

    # ------------------------------------------------------------------
    # Grasp logic
    # ------------------------------------------------------------------
    def _try_grasp(self):
        if self.ee_pose is None or self.box_pose is None:
            self.get_logger().warn('Cannot grasp – missing pose data.')
            return

        ee_pos = np.array([self.ee_pose.position.x,
                           self.ee_pose.position.y,
                           self.ee_pose.position.z])
        box_pos = np.array([self.box_pose.position.x,
                            self.box_pose.position.y,
                            self.box_pose.position.z])

        dist = np.linalg.norm(ee_pos - box_pos)
        self.get_logger().info(f'Grasp check: EE↔box = {dist:.4f} m')

        if dist > self.GRASP_THRESHOLD:
            self.get_logger().info(
                f'Box too far ({dist:.3f} m > {self.GRASP_THRESHOLD} m)')
            return

        # Compute offset in EE local frame so that rotation is handled
        R_ee = quat_to_matrix(self.ee_pose.orientation)
        world_offset = box_pos - ee_pos
        self.local_offset = R_ee.T @ world_offset       # inverse-rotate

        # Store relative orientation: R_box = R_ee @ R_offset
        R_box = quat_to_matrix(self.box_pose.orientation)
        self.local_rot_offset = R_ee.T @ R_box

        self.grasping = True
        self.get_logger().info(
            f'GRASPED box!  local offset = '
            f'({self.local_offset[0]:.4f}, '
            f'{self.local_offset[1]:.4f}, '
            f'{self.local_offset[2]:.4f})')

    def _update_grasp(self):
        """Called at TRACK_HZ while grasping to teleport the box."""
        if not self.grasping or self.ee_pose is None:
            return
        if not self.set_state_cli.service_is_ready():
            return

        # Current EE pose
        ee_pos = np.array([self.ee_pose.position.x,
                           self.ee_pose.position.y,
                           self.ee_pose.position.z])
        R_ee = quat_to_matrix(self.ee_pose.orientation)

        # New box world position = EE_pos + R_ee @ local_offset
        new_box_pos = ee_pos + R_ee @ self.local_offset
        # New box orientation
        new_R_box = R_ee @ self.local_rot_offset
        new_q = matrix_to_quat(new_R_box)

        req = SetEntityState.Request()
        req.state.name = self.BOX_MODEL_NAME
        req.state.pose.position.x = float(new_box_pos[0])
        req.state.pose.position.y = float(new_box_pos[1])
        req.state.pose.position.z = float(new_box_pos[2])
        req.state.pose.orientation = new_q
        req.state.twist = Twist()          # zero velocity → no drift
        req.state.reference_frame = 'world'

        # Fire-and-forget async call (don't block the timer)
        self.set_state_cli.call_async(req)


def main(args=None):
    rclpy.init(args=args)
    node = GraspManagerNode()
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
