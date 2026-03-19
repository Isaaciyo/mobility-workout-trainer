"""
pose_detector.py
----------------
Wraps MediaPipe Tasks PoseLandmarker to detect and expose body landmarks
from a video frame.

Improvements over v1
--------------------
- 3D landmarks: returns (x_px, y_px, z_px) so angle_calculator uses true 3D angles
- Visibility filtering: landmarks with low confidence are rejected (returns None)
- Landmark smoothing: LandmarkSmoother averages positions over a rolling window

Requires the model file:  pose_landmarker_full.task
Download from:
  https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
"""

import cv2
import time
from collections import deque

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# ── Landmark indices (BlazePose numbering) ────────────────────────────────────
LANDMARK_IDS = {
    "nose":           0,
    "left_shoulder":  11,
    "right_shoulder": 12,
    "left_hip":       23,
    "right_hip":      24,
    "left_knee":      25,
    "right_knee":     26,
    "left_ankle":     27,
    "right_ankle":    28,
}

VISIBILITY_THRESHOLD = 0.6   # below this → landmark unreliable

# ── Skeleton connections ───────────────────────────────────────────────────────
_POSE_CONNECTIONS = [
    (11, 12),  # shoulders
    (11, 23),  # left shoulder → hip
    (12, 24),  # right shoulder → hip
    (23, 24),  # hips
    (23, 25),  # left hip → knee
    (24, 26),  # right hip → knee
    (25, 27),  # left knee → ankle
    (26, 28),  # right knee → ankle
    (11, 13),  # left shoulder → elbow
    (12, 14),  # right shoulder → elbow
    (13, 15),  # left elbow → wrist
    (14, 16),  # right elbow → wrist
    (0,  11),  # nose → left shoulder
    (0,  12),  # nose → right shoulder
]

_JOINT_COLOUR = (0, 255, 0)
_BONE_COLOUR  = (255, 255, 255)


# ── Landmark smoother ──────────────────────────────────────────────────────────

class LandmarkSmoother:
    """
    Reduces per-frame jitter by averaging landmark positions over a
    rolling window of recent frames.

    Parameters
    ----------
    window : int
        Number of frames to average over (default 5).
    """

    def __init__(self, window=5):
        self._history = deque(maxlen=window)

    def update(self, landmarks):
        """
        Add a new frame's landmarks and return the smoothed result.

        Parameters
        ----------
        landmarks : dict | None
            Output from PoseDetector.get_landmarks().

        Returns
        -------
        dict | None  — smoothed landmark positions, same format as input.
        """
        if landmarks is None:
            self._history.clear()   # reset on lost detection
            return None

        self._history.append(landmarks)

        smoothed = {}
        for name in landmarks:
            xs = [h[name][0] for h in self._history if name in h]
            ys = [h[name][1] for h in self._history if name in h]
            zs = [h[name][2] for h in self._history if name in h]
            n  = len(xs)
            smoothed[name] = (
                int(sum(xs) / n),
                int(sum(ys) / n),
                sum(zs) / n,
            )
        return smoothed


# ── Pose detector ──────────────────────────────────────────────────────────────

class PoseDetector:
    """
    Detects human pose landmarks using MediaPipe Tasks PoseLandmarker.

    Parameters
    ----------
    model_path                    : str   path to pose_landmarker_full.task
    min_pose_detection_confidence : float
    min_pose_presence_confidence  : float
    min_tracking_confidence       : float
    smooth_window                 : int   smoothing window size (0 = disabled)
    """

    def __init__(
        self,
        model_path="pose_landmarker_full.task",
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        smooth_window=5,
    ):
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker    = mp_vision.PoseLandmarker.create_from_options(options)
        self._start_time_ms = int(time.time() * 1000)
        self._smoother      = LandmarkSmoother(smooth_window) if smooth_window > 0 else None

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, bgr_frame):
        """
        Run pose estimation on a BGR frame.

        Returns
        -------
        mediapipe.tasks.python.vision.PoseLandmarkerResult
        """
        rgb_frame    = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image     = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000) - self._start_time_ms
        return self._landmarker.detect_for_video(mp_image, timestamp_ms)

    def draw_skeleton(self, bgr_frame, result):
        """Draw the full pose skeleton onto bgr_frame in-place."""
        if not result.pose_landmarks:
            return bgr_frame

        h, w = bgr_frame.shape[:2]

        for pose_landmarks in result.pose_landmarks:
            pts = [
                (int(lm.x * w), int(lm.y * h))
                for lm in pose_landmarks
            ]
            for a, b in _POSE_CONNECTIONS:
                if a < len(pts) and b < len(pts):
                    cv2.line(bgr_frame, pts[a], pts[b], _BONE_COLOUR, 2, cv2.LINE_AA)
            for pt in pts:
                cv2.circle(bgr_frame, pt, 4, _JOINT_COLOUR, -1, cv2.LINE_AA)

        return bgr_frame

    def get_landmarks(self, result, frame_width, frame_height, center_zone=0.6):
        """
        Extract named landmarks as 3D pixel-scale coordinates.

        Returns (x_px, y_px, z_px) for each landmark, where z is scaled
        to the same units as x so the dot-product angle formula is consistent.

        Parameters
        ----------
        center_zone : float (0-1)
            Only track a person whose hip midpoint falls within this fraction
            of the frame width, centred on the frame. Default 0.6 = middle 60%.
            Set to 1.0 to disable.

        Returns None if:
          - no pose detected
          - the person is not centred in the frame
          - neither side has sufficient landmark visibility
        """
        if not result.pose_landmarks:
            return None

        lm_list = result.pose_landmarks[0]

        # ── Centre-person filter ──────────────────────────────────────────────
        # Use the midpoint of both hips to determine where the person is.
        left_hip_x  = lm_list[LANDMARK_IDS["left_hip"]].x
        right_hip_x = lm_list[LANDMARK_IDS["right_hip"]].x
        hip_mid_x   = (left_hip_x + right_hip_x) / 2   # normalised 0-1

        margin = (1.0 - center_zone) / 2
        if not (margin <= hip_mid_x <= 1.0 - margin):
            return None

        # ── Visibility filter ─────────────────────────────────────────────────
        # From a side view the far side is occluded, so we only require that
        # at least one complete side (left OR right) has sufficient visibility.
        def _side_visible(side):
            return all(
                lm_list[LANDMARK_IDS[f"{side}_{j}"]].visibility >= VISIBILITY_THRESHOLD
                for j in ("hip", "knee", "ankle")
            )

        if not (_side_visible("left") or _side_visible("right")):
            return None

        # ── Build 3D coords dict ──────────────────────────────────────────────
        coords = {}
        for name, idx in LANDMARK_IDS.items():
            lm = lm_list[idx]
            coords[name] = (
                int(lm.x * frame_width),
                int(lm.y * frame_height),
                lm.z * frame_width,          # z in pixel-equivalent units
            )

        # ── Apply smoothing ───────────────────────────────────────────────────
        if self._smoother:
            coords = self._smoother.update(coords)

        return coords

    def release(self):
        """Clean up the PoseLandmarker instance."""
        self._landmarker.close()
