"""
Hand Tracking ROS 2 Node
OpenCV + MediaPipe 0.10.x (Tasks API)
======================================

Coordinate system
-----------------
  Origin (0, 0)  -> centre of bottom edge
  (0, 1)         -> centre of top edge
  X range        -> -(aspect/2) to +(aspect/2)
                    e.g. -0.667 to +0.667 for a 640x480 camera
                    1 unit in X == 1 unit in Y (uniform / isotropic)

Hand angle (theta)
------------------
  Measured from wrist (lm 0) to middle-finger MCP (lm 9).
  0 deg = hand pointing straight up, positive = clockwise tilt.

Actuator mode
-------------
  OPEN   -> index finger tip and thumb tip are apart
  CLOSED -> index finger tip and thumb tip are touching / pinching

Published topics
----------------
  /target_position  (geometry_msgs/msg/Point)   x, y, z=hand_angle
  /gripper_cmd      (std_msgs/msg/String)        "OPEN" or "CLOSED"

Press Q or close the window to quit.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision as mpv
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
import math
import os
import urllib.request
import sys
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from std_msgs.msg import String

# ---------------------------------------------------------------------------
# Download model
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
if not os.path.exists(MODEL_PATH):
    print("Downloading hand_landmarker.task (~25 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Downloaded:", MODEL_PATH)

# ---------------------------------------------------------------------------
# MediaPipe — use IMAGE mode per-frame (avoids timestamp/ROI warnings)
# ---------------------------------------------------------------------------
landmarker = mpv.HandLandmarker.create_from_options(
    mpv.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mpv.RunningMode.IMAGE,   # simpler, no timestamp needed
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
)

HAND_CONNECTIONS = mpv.HandLandmarksConnections.HAND_CONNECTIONS
PINCH_THRESHOLD_RATIO = 0.07

# ---------------------------------------------------------------------------
# Coordinate transform (Updated for 3D)
# ---------------------------------------------------------------------------
def pixel_to_coord_3d(px, py, world_landmarks, frame_w, frame_h):
    # Convert raw pixels to 0.0 -> 1.0 percentages
    norm_x = px / frame_w
    norm_y = py / frame_h

    # X-Axis (Robot Depth): Pushing hand UP screen pushes robot FORWARD.
    robot_x = 0.3 + ((1.0 - norm_y) * 0.4)

    # Y-Axis (Side-to-Side): Moving hand left/right moves robot left/right.
    robot_y = (0.5 - norm_x) * 0.8
    
    # Z-Axis (Real-time Depth): Metric depth from World Landmarks (Wrist index 0)
    # This varies dynamically based on proximity to the camera.
    robot_z = world_landmarks[0].z

    return round(robot_x, 4), round(robot_y, 4), round(robot_z, 4)

# ---------------------------------------------------------------------------
# Hand angle (theta)
# ---------------------------------------------------------------------------
def get_hand_angle(lm_list):
    """
    Compute hand orientation from wrist (lm 0) to middle-finger MCP (lm 9).
    Returns angle in radians:  0 = pointing up, positive = clockwise tilt.
    Landmarks are in normalised coords (raw, un-mirrored).
    We mirror X internally so the result matches the displayed selfie view.
    """
    wx, wy = 1.0 - lm_list[0].x, lm_list[0].y   # mirrored
    mx, my = 1.0 - lm_list[9].x, lm_list[9].y
    dx = mx - wx
    dy = -(my - wy)          # flip Y (pixel Y grows downward)
    # atan2(dx, dy) gives 0 when pointing up (+Y), positive CW
    return math.atan2(dx, dy)

# ---------------------------------------------------------------------------
# Actuator
# ---------------------------------------------------------------------------
def get_actuator_mode(lm_list, frame_w, frame_h):
    tx = lm_list[4].x * frame_w;  ty = lm_list[4].y * frame_h
    ix = lm_list[8].x * frame_w;  iy = lm_list[8].y * frame_h
    dist = math.hypot(tx - ix, ty - iy)
    return "CLOSED" if dist < PINCH_THRESHOLD_RATIO * min(frame_w, frame_h) else "OPEN"

# ---------------------------------------------------------------------------
# Annotate (Updated for 3D HUD)
# ---------------------------------------------------------------------------
def annotate_frame(frame, lm_list, coord_x, coord_y, coord_z, hand_angle_deg, actuator_mode):
    h, w   = frame.shape[:2]
    aspect = w / h
    frame = cv2.flip(frame, 1)

    # Mirror landmarks for drawing
    mirrored = [NormalizedLandmark(x=1.0 - lm.x, y=lm.y, z=lm.z) for lm in lm_list]
    mpv.drawing_utils.draw_landmarks(
        image=frame,
        landmark_list=mirrored,
        connections=HAND_CONNECTIONS,
        landmark_drawing_spec=mpv.drawing_styles.get_default_hand_landmarks_style(),
        connection_drawing_spec=mpv.drawing_styles.get_default_hand_connections_style(),
    )

    # Wrist circle (Color changes with Depth)
    z_visual = int(max(0, min(255, (coord_z + 0.1) * 1275)))
    wrist_color = (255 - z_visual, 255, z_visual)
    
    wx = int((1.0 - lm_list[0].x) * w)
    wy = int(lm_list[0].y * h)
    cv2.circle(frame, (wx, wy), 10, wrist_color, -1)
    cv2.circle(frame, (wx, wy), 10, (255, 255, 255), 2)

    # HUD
    pw, ph = 305, 160
    panel = frame.copy()
    cv2.rectangle(panel, (8, 8), (8 + pw, 8 + ph), (10, 10, 10), -1)
    cv2.addWeighted(panel, 0.60, frame, 0.40, 0, frame)
    cv2.rectangle(frame, (8, 8), (8 + pw, 8 + ph), (70, 70, 70), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "3D HAND TRACKING (REAL-TIME Z)", (16, 30), font, 0.46, (0, 210, 255), 1)
    cv2.putText(frame, f"  X     : {coord_x:+.4f}", (16, 52), font, 0.48, (190, 255, 190), 1)
    cv2.putText(frame, f"  Y     : {coord_y:+.4f}", (16, 72), font, 0.48, (190, 255, 190), 1)
    cv2.putText(frame, f"  RAW Z : {coord_z:+.4f}m", (16, 92), font, 0.48, (0, 255, 255), 1)
    cv2.putText(frame, f"  Theta : {hand_angle_deg:+.1f} deg", (16, 112), font, 0.48, (190, 255, 190), 1)
    act_col = (0, 255, 70) if actuator_mode == "OPEN" else (30, 30, 255)
    cv2.putText(frame, f"  ACT: {actuator_mode}", (16, 140), font, 0.60, act_col, 2)

    return frame

# ---------------------------------------------------------------------------
# Camera helper
# ---------------------------------------------------------------------------
def _open_camera():
    """Try V4L2 backend for Linux."""
    print("  Trying V4L2 backend...")
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    if cap.isOpened():
        return cap
    return None


# ---------------------------------------------------------------------------
# ROS 2 Node
# ---------------------------------------------------------------------------
class HandTrackerNode(Node):
    """ROS 2 node that tracks a hand via MediaPipe and publishes
    target position and gripper commands."""

    def __init__(self):
        super().__init__('hand_tracker')

        # Publishers
        self.target_pub = self.create_publisher(Pose, '/target_position', 10)
        self.gripper_pub = self.create_publisher(String, '/gripper_cmd', 10)

        # Open camera
        self.get_logger().info('Opening camera...')
        self.cap = _open_camera()

        if self.cap is None or not self.cap.isOpened():
            self.get_logger().error('Could not open webcam.')
            sys.exit(1)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        # Set MJPG codec to prevent black frames on Windows laptops
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        # Disable internal buffer so we always get the latest frame
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Warm up — read and discard frames until sensor brightness stabilises
        self.get_logger().info('Warming up camera...')
        MAX_WARMUP = 120
        for i in range(MAX_WARMUP):
            ret, warmup_frame = self.cap.read()
            if ret and warmup_frame is not None:
                if warmup_frame.mean() > 3.0:
                    break
            time.sleep(0.05)

        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f'Camera ready: {self.frame_w}x{self.frame_h}')

        # Calibration state
        self.angle_offset = 0.0
        self.z_offset = 0.0
        self.calibrated = False

        # Tracking state
        self.frame_count = 0
        self.print_every = 15
        self.filtered_z = 0.6  # Default mid-range 0.2 <-> 1.0

        # Run calibration phase (blocking) then start timer for tracking
        self._run_calibration()

        if self.calibrated:
            # Timer drives the tracking loop at ~30 Hz
            self.timer = self.create_timer(1.0 / 30.0, self._tracking_callback)

    # ===================================================================
    # CALIBRATION PHASE
    # ===================================================================
    def _run_calibration(self):
        self.get_logger().info('--- CALIBRATION ---')
        self.get_logger().info('Hold your hand pointing UP in front of the camera.')
        self.get_logger().info('Press C to calibrate, or Q to quit.')

        while not self.calibrated:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                ret, frame = self.cap.read()
            if not ret or frame is None:
                continue
            fh, fw = frame.shape[:2]

            # Run MediaPipe
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result   = landmarker.detect(mp_image)

            # Prepare camera display
            cam_display = cv2.flip(frame, 1)

            hand_detected = False
            raw_angle = 0.0

            if result.hand_landmarks and result.hand_world_landmarks:
                lm_list = result.hand_landmarks[0]
                world_lm = result.hand_world_landmarks[0]
                hand_detected = True
                raw_angle = get_hand_angle(lm_list)
                raw_z = world_lm[0].z

                # Draw skeleton on mirrored view
                mirrored = [NormalizedLandmark(x=1.0 - lm.x, y=lm.y, z=lm.z)
                            for lm in lm_list]
                mpv.drawing_utils.draw_landmarks(
                    image=cam_display,
                    landmark_list=mirrored,
                    connections=HAND_CONNECTIONS,
                    landmark_drawing_spec=mpv.drawing_styles.get_default_hand_landmarks_style(),
                    connection_drawing_spec=mpv.drawing_styles.get_default_hand_connections_style(),
                )

                # Show detected angle
                angle_text = f"Hand angle: {math.degrees(raw_angle):+.1f} deg"
                cv2.putText(cam_display, angle_text,
                            (fw // 2 - 140, fh // 2 + 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 255, 190), 2)

            # --- Calibration instructions overlay -------------------------------
            overlay = cam_display.copy()
            cv2.rectangle(overlay, (0, 0), (fw, 70), (10, 10, 10), -1)
            cv2.addWeighted(overlay, 0.65, cam_display, 0.35, 0, cam_display)

            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(cam_display, "CALIBRATION", (fw // 2 - 90, 28),
                        font, 0.75, (0, 210, 255), 2)
            cv2.putText(cam_display, "Hold hand pointing UP  |  Press C to calibrate  |  Q to quit",
                        (20, 55), font, 0.42, (200, 200, 200), 1)

            if not hand_detected:
                cv2.putText(cam_display, "Show your hand to the camera",
                            (fw // 2 - 200, fh // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 220), 2)
            else:
                cv2.putText(cam_display, "Hand detected - press C when ready",
                            (fw // 2 - 220, fh // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 120), 2)

            cv2.imshow("Hand Tracking", cam_display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self._shutdown()
                return
            if key == ord("c") and hand_detected:
                self.angle_offset = raw_angle
                self.z_offset = raw_z
                self.calibrated = True
                self.get_logger().info(
                    f'Calibrated!  Angle offset = {math.degrees(self.angle_offset):+.1f} deg, Z offset = {self.z_offset:+.4f}')
                self.get_logger().info('Tracking started.')

            # Quit if window closed
            try:
                if cv2.getWindowProperty("Hand Tracking", cv2.WND_PROP_VISIBLE) < 1:
                    self._shutdown()
                    return
            except Exception:
                self._shutdown()
                return

    # ===================================================================
    # TRACKING PHASE  (called by ROS 2 timer at ~30 Hz)
    # ===================================================================
    def _tracking_callback(self):
        ret, frame = self.cap.read()

        # If grab fails, try once more before giving up on this frame
        if not ret or frame is None:
            ret, frame = self.cap.read()
        if not ret or frame is None:
            return   # skip bad frame silently

        self.frame_count += 1
        fh, fw = frame.shape[:2]

        # Run MediaPipe on the raw (un-flipped) frame
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = landmarker.detect(mp_image)   # IMAGE mode — no timestamp

        if result.hand_landmarks and result.hand_world_landmarks:
            lm_list = result.hand_landmarks[0]
            world_lm = result.hand_world_landmarks[0]

            # Use mirrored X so coordinates match the displayed selfie view
            wrist_px = (1.0 - lm_list[0].x) * fw
            wrist_py = lm_list[0].y * fh
            coord_x, coord_y, raw_z = pixel_to_coord_3d(wrist_px, wrist_py, world_lm, fw, fh)
            
            # Z Calibration & Mapping
            # difference is between -0.03 (highest plane -> 1.0m) and +0.03 (lowest plane -> 0.2m)
            diff_z = raw_z - self.z_offset
            
            # Linearly map diff_z from [-0.03, +0.03] to [1.0, 0.02]
            # Center point is 0.51, range is +/- 0.49
            mapped_z = 0.51 + (diff_z / 0.03) * (-0.49)
            clamped_z = max(0.02, min(1.0, mapped_z))
            
            # Low-pass filter (15% new, 85% old)
            self.filtered_z = (0.15 * clamped_z) + (0.85 * self.filtered_z)

            raw_angle = get_hand_angle(lm_list)
            # Apply calibration offset so neutral hand = 0 degrees
            hand_angle = raw_angle - self.angle_offset
            hand_angle_deg = math.degrees(hand_angle)
            actuator = get_actuator_mode(lm_list, fw, fh)

            display_frame = annotate_frame(
                frame, lm_list, coord_x, coord_y, self.filtered_z, hand_angle_deg, actuator
            )

            # --- Publish target position ---
            target_msg = Pose()
            target_msg.position.x = float(coord_x)
            target_msg.position.y = float(coord_y)
            target_msg.position.z = float(self.filtered_z)
            
            # Pack hand_angle directly into orientation.w since custom 3D logic
            target_msg.orientation.w = float(hand_angle)
            self.target_pub.publish(target_msg)

            # --- Publish gripper command ---
            gripper_msg = String()
            gripper_msg.data = actuator
            self.gripper_pub.publish(gripper_msg)

            if self.frame_count % self.print_every == 0:
                self.get_logger().info(
                    f"Frame {self.frame_count:>6}  "
                    f"X={coord_x:+.4f}  Y={coord_y:+.4f}  Z={self.filtered_z:+.4f} "
                    f"Theta={hand_angle_deg:+.1f}  ACT={actuator}")
        else:
            # No hand — show mirrored live feed with message
            display_frame = cv2.flip(frame, 1)
            cv2.putText(display_frame, "Show your hand to the camera",
                        (fw // 2 - 200, fh // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 220), 2)

        cv2.imshow("Hand Tracking", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            self._shutdown()
            return
        # Also quit if window is closed with X button
        try:
            if cv2.getWindowProperty("Hand Tracking", cv2.WND_PROP_VISIBLE) < 1:
                self._shutdown()
                return
        except Exception:
            self._shutdown()
            return

    # ===================================================================
    # Cleanup
    # ===================================================================
    def _shutdown(self):
        self.get_logger().info('Shutting down hand tracker...')
        if hasattr(self, 'timer'):
            self.timer.cancel()
        self.cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = HandTrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()
        cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
