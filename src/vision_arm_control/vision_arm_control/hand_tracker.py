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

Height (Z-axis)
---------------
  Controlled by the distance between index finger tip (lm 8) and
  thumb tip (lm 4).
  CLOSE together -> MAX height (1.0 m)
  FAR apart      -> MIN height (0.02 m)

Gripper mode
------------
  Controlled by the distance between index finger tip (lm 8) and
  middle finger tip (lm 12).
  CLOSE together -> CLOSED gripper
  FAR apart      -> OPEN gripper

Published topics
----------------
  /target_position  (geometry_msgs/msg/Pose)    x, y, z + orientation.w=yaw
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

# Height mapping: thumb-index distance thresholds (as fraction of min(w,h))
HEIGHT_PINCH_CLOSE = 0.06    # distances below this → max height
HEIGHT_PINCH_FAR   = 0.35    # distances above this → min height

# Gripper: index-middle distance threshold (as fraction of min(w,h))
GRIPPER_THRESHOLD_RATIO = 0.08

# ---------------------------------------------------------------------------
# Coordinate transform (X/Y from wrist position)
# ---------------------------------------------------------------------------
def pixel_to_coord_xy(px, py, frame_w, frame_h):
    # Convert raw pixels to 0.0 -> 1.0 percentages
    norm_x = px / frame_w
    norm_y = py / frame_h

    # X-Axis (Robot Depth): Pushing hand UP screen pushes robot FORWARD.
    robot_x = 0.3 + ((1.0 - norm_y) * 0.4)

    # Y-Axis (Side-to-Side): Moving hand left/right moves robot left/right.
    robot_y = (0.5 - norm_x) * 0.8

    return round(robot_x, 4), round(robot_y, 4)


# ---------------------------------------------------------------------------
# Height from thumb-index distance (close = high, far = low)
# ---------------------------------------------------------------------------
def get_height_from_pinch(lm_list, frame_w, frame_h):
    """Return a raw height value in [0.02, 1.0] based on the distance
    between thumb tip (lm 4) and index finger tip (lm 8).
    Close together → max height (1.0), far apart → min height (0.02)."""
    tx = lm_list[4].x * frame_w;  ty = lm_list[4].y * frame_h
    ix = lm_list[8].x * frame_w;  iy = lm_list[8].y * frame_h
    dist = math.hypot(tx - ix, ty - iy)
    ref = min(frame_w, frame_h)
    ratio = dist / ref   # normalised distance

    # Map ratio from [CLOSE, FAR] → height [1.0, 0.02]
    t = (ratio - HEIGHT_PINCH_CLOSE) / (HEIGHT_PINCH_FAR - HEIGHT_PINCH_CLOSE)
    t = max(0.0, min(1.0, t))          # clamp to [0, 1]
    height = 1.0 - t * (1.0 - 0.02)    # 1.0 when t=0 (close), 0.02 when t=1 (far)
    return height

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
    """Gripper state from index tip (lm 8) ↔ middle finger tip (lm 12) distance.
    Close together → CLOSED, far apart → OPEN."""
    ix = lm_list[8].x * frame_w;   iy = lm_list[8].y * frame_h
    mx = lm_list[12].x * frame_w;  my = lm_list[12].y * frame_h
    dist = math.hypot(ix - mx, iy - my)
    return "CLOSED" if dist < GRIPPER_THRESHOLD_RATIO * min(frame_w, frame_h) else "OPEN"

# ---------------------------------------------------------------------------
# Annotate (Updated for 3D HUD)
# ---------------------------------------------------------------------------
def annotate_frame(frame, lm_list, coord_x, coord_y, height_z, hand_angle_deg, actuator_mode):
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

    # Wrist circle (Color changes with Height — green=high, red=low)
    z_visual = int(max(0, min(255, height_z * 255)))
    wrist_color = (50, z_visual, 255 - z_visual)
    
    wx = int((1.0 - lm_list[0].x) * w)
    wy = int(lm_list[0].y * h)
    cv2.circle(frame, (wx, wy), 10, wrist_color, -1)
    cv2.circle(frame, (wx, wy), 10, (255, 255, 255), 2)

    # Draw thumb-index line (height indicator)
    t_mir = int((1.0 - lm_list[4].x) * w), int(lm_list[4].y * h)
    i_mir = int((1.0 - lm_list[8].x) * w), int(lm_list[8].y * h)
    cv2.line(frame, t_mir, i_mir, (0, 255, 255), 2)

    # Draw index-middle line (gripper indicator)
    m_mir = int((1.0 - lm_list[12].x) * w), int(lm_list[12].y * h)
    grip_col = (30, 30, 255) if actuator_mode == "CLOSED" else (0, 255, 70)
    cv2.line(frame, i_mir, m_mir, grip_col, 2)

    # HUD
    pw, ph = 330, 175
    panel = frame.copy()
    cv2.rectangle(panel, (8, 8), (8 + pw, 8 + ph), (10, 10, 10), -1)
    cv2.addWeighted(panel, 0.60, frame, 0.40, 0, frame)
    cv2.rectangle(frame, (8, 8), (8 + pw, 8 + ph), (70, 70, 70), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "HAND TRACKING (PINCH HEIGHT)", (16, 30), font, 0.46, (0, 210, 255), 1)
    cv2.putText(frame, f"  X      : {coord_x:+.4f}",     (16, 52),  font, 0.48, (190, 255, 190), 1)
    cv2.putText(frame, f"  Y      : {coord_y:+.4f}",     (16, 72),  font, 0.48, (190, 255, 190), 1)
    cv2.putText(frame, f"  Height : {height_z:+.4f} m",  (16, 92),  font, 0.48, (0, 255, 255), 1)
    cv2.putText(frame, f"  Theta  : {hand_angle_deg:+.1f} deg", (16, 112), font, 0.48, (190, 255, 190), 1)
    act_col = (0, 255, 70) if actuator_mode == "OPEN" else (30, 30, 255)
    cv2.putText(frame, f"  GRIP: {actuator_mode}",  (16, 140), font, 0.60, act_col, 2)
    cv2.putText(frame, f"  (Thumb-Index=Height  Index-Mid=Grip)", (16, 162), font, 0.35, (160, 160, 160), 1)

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
        self.calibrated = False

        # Tracking state
        self.frame_count = 0
        self.print_every = 15
        self.filtered_z = 0.6  # Default mid-range height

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

            if result.hand_landmarks:
                lm_list = result.hand_landmarks[0]
                hand_detected = True
                raw_angle = get_hand_angle(lm_list)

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

            # --- PUBLISH DUMMY TARGET TO KEEP PLOTJUGGLER HAPPY ---
            # PlotJuggler segfaults if the layout XML contains curves that don't
            # exist yet. By publishing this safe initial position, the /target_position
            # topic is instantiated immediately, preventing the crash.
            dummy_target = Pose()
            dummy_target.position.x = 0.3
            dummy_target.position.y = 0.0
            dummy_target.position.z = 0.5
            dummy_target.orientation.w = 0.0
            self.target_pub.publish(dummy_target)

            cv2.imshow("Hand Tracking", cam_display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self._shutdown()
                return
            if key == ord("c") and hand_detected:
                self.angle_offset = raw_angle
                self.calibrated = True
                self.get_logger().info(
                    f'Calibrated!  Angle offset = {math.degrees(self.angle_offset):+.1f} deg')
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

        if result.hand_landmarks:
            lm_list = result.hand_landmarks[0]

            # Use mirrored X so coordinates match the displayed selfie view
            wrist_px = (1.0 - lm_list[0].x) * fw
            wrist_py = lm_list[0].y * fh
            coord_x, coord_y = pixel_to_coord_xy(wrist_px, wrist_py, fw, fh)

            # --- Height from thumb-index pinch distance ---
            raw_height = get_height_from_pinch(lm_list, fw, fh)
            # Low-pass filter (15% new, 85% old) for smooth motion
            self.filtered_z = (0.15 * raw_height) + (0.85 * self.filtered_z)

            raw_angle = get_hand_angle(lm_list)
            # Apply calibration offset so neutral hand = 0 degrees
            hand_angle = raw_angle - self.angle_offset
            hand_angle_deg = math.degrees(hand_angle)

            # --- Gripper from index-middle finger distance ---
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
                    f"X={coord_x:+.4f}  Y={coord_y:+.4f}  H={self.filtered_z:+.4f} "
                    f"Theta={hand_angle_deg:+.1f}  GRIP={actuator}")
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
