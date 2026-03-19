"""
exercise_analyzer.py
---------------------
Analyses squat form and counts reps from body landmark coordinates.

State machine
-------------
    STANDING  ──(knee_angle < DOWN_THRESHOLD)──►  DESCENDING
    DESCENDING──(knee_angle < BOTTOM_THRESHOLD)──► AT_BOTTOM
    AT_BOTTOM ──(knee_angle > UP_THRESHOLD)──────► ASCENDING
    ASCENDING ──(knee_angle > STAND_THRESHOLD)───► STANDING  (+1 rep)
"""

from angle_calculator import calculate_angle

# ── Angle thresholds (degrees) ────────────────────────────────────────────────
STAND_THRESHOLD  = 160  # knee angle considered "standing"
DOWN_THRESHOLD   = 145  # start of descent
BOTTOM_THRESHOLD = 125  # must reach this to count as a squat bottom
UP_THRESHOLD     = 140  # must extend back past this before rep is counted

# ── Form quality rules ────────────────────────────────────────────────────────
GOOD_DEPTH_ANGLE = 120  # knee angle ≤ this = good depth
BACK_ANGLE_MIN = 40  # torso-vertical angle must stay above this (degrees from vertical)


# ── States ────────────────────────────────────────────────────────────────────
class State:
    STANDING = "standing"
    DESCENDING = "descending"
    AT_BOTTOM = "at_bottom"
    ASCENDING = "ascending"


class SquatAnalyzer:
    """
    Tracks squat repetitions and evaluates form on every frame.

    Parameters
    ----------
    side : str
        "left" or "right" — which side of the body to use for angle calculation.
        Defaults to "left"; automatically falls back to "right" if landmarks
        for the chosen side are missing.
    """

    def __init__(self, side="left"):
        self.side = side
        self.state = State.STANDING
        self.rep_count = 0
        self.deepest_angle = 180.0  # track deepest point in current rep

        # Per-frame outputs (populated by analyse())
        self.knee_angle = None
        self.hip_angle = None
        self.back_angle = None
        self.form_score = 10
        self.feedback = []

        # Internal: pixel y-coords for hip-below-knee check
        self._hip_px = None
        self._knee_px = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyse(self, landmarks):
        """
        Process one frame of landmark coordinates.

        Parameters
        ----------
        landmarks : dict | None
            Output from PoseDetector.get_landmarks().
            Each value is (x_px, y_px, z_px).

        Returns
        -------
        dict with keys: knee_angle, hip_angle, back_angle,
                        rep_count, state, form_score, feedback
        """
        if landmarks is None:
            return self._result()

        # Choose side, fall back to opposite if primary side missing
        side = self._choose_side(landmarks)
        if side is None:
            return self._result()

        shoulder = landmarks[f"{side}_shoulder"]
        hip = landmarks[f"{side}_hip"]
        knee = landmarks[f"{side}_knee"]
        ankle = landmarks[f"{side}_ankle"]

        # Store for use in form evaluation (pixel y is index 1)
        self._hip_px = hip[1]
        self._knee_px = knee[1]

        # ── Compute angles ────────────────────────────────────────────────────
        # Knee angle: hip → knee → ankle
        self.knee_angle = calculate_angle(hip, knee, ankle)

        # Hip angle: shoulder → hip → knee
        self.hip_angle = calculate_angle(shoulder, hip, knee)

        # Back (torso) angle relative to vertical
        # We approximate by measuring shoulder → hip vector vs. straight down (hip → hip+1 pixel)
        self.back_angle = self._torso_lean_angle(shoulder, hip)

        # ── Rep state machine ─────────────────────────────────────────────────
        self._update_state()

        # ── Form evaluation ───────────────────────────────────────────────────
        self.feedback, self.form_score = self._evaluate_form()

        return self._result()

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _choose_side(self, landmarks):
        """Return the side whose landmarks are available, or None."""
        for s in (self.side, "left", "right"):
            if all(
                f"{s}_{j}" in landmarks for j in ("shoulder", "hip", "knee", "ankle")
            ):
                return s
        return None

    def _torso_lean_angle(self, shoulder, hip):
        """
        Angle between the torso (shoulder→hip) and vertical.
        0° = perfectly upright, 90° = horizontal.
        """
        import math

        dx = hip[0] - shoulder[0]
        dy = hip[1] - shoulder[1]  # y increases downward in image coords
        # angle from vertical
        angle_from_vertical = math.degrees(math.atan2(abs(dx), abs(dy)))
        return angle_from_vertical

    def _update_state(self):
        """Advance the rep state machine based on current knee angle."""
        ka = self.knee_angle

        if self.state == State.STANDING:
            if ka < DOWN_THRESHOLD:
                self.state = State.DESCENDING
                self.deepest_angle = ka

        elif self.state == State.DESCENDING:
            self.deepest_angle = min(self.deepest_angle, ka)
            if ka < BOTTOM_THRESHOLD:
                self.state = State.AT_BOTTOM
            elif ka > STAND_THRESHOLD:
                # Stood back up without reaching depth
                self.state = State.STANDING
                self.deepest_angle = 180.0

        elif self.state == State.AT_BOTTOM:
            if ka > UP_THRESHOLD:
                self.state = State.ASCENDING

        elif self.state == State.ASCENDING:
            if ka > STAND_THRESHOLD:
                # Completed rep
                self.rep_count += 1
                self.state = State.STANDING
                self.deepest_angle = 180.0

    def _evaluate_form(self):
        """
        Score the current frame's form out of 10 and collect feedback strings.

        Returns
        -------
        (list[str], int) : feedback messages, score
        """
        feedback = []
        deductions = 0

        # Only give form feedback during active squat (not while just standing)
        active = self.state in (State.DESCENDING, State.AT_BOTTOM, State.ASCENDING)

        if active:
            # 1. Depth
            if self.knee_angle > GOOD_DEPTH_ANGLE:
                feedback.append("Go lower")
                deductions += 2

            # 2. Back angle (forward lean)
            if self.back_angle > 45:
                feedback.append("Keep your back straighter")
                deductions += 2
            elif self.back_angle > 30:
                feedback.append("Slight forward lean — engage core")
                deductions += 1

            # 3. Knees too far forward (hip angle check)
            if self.hip_angle is not None and self.hip_angle < 60:
                feedback.append("Knees too far forward")
                deductions += 1

            # 4. Hip depth — hips must drop below knees
            # In image coords y increases downward, so hip_y > knee_y means hips are lower
            if self._hip_px is not None and self._knee_px is not None:
                if self._hip_px <= self._knee_px:
                    feedback.append("Drop your hips lower")
                    deductions += 2

        if not feedback and active:
            feedback.append("Good squat!")

        score = max(0, 10 - deductions)
        return feedback, score

    def _result(self):
        return {
            "knee_angle": round(self.knee_angle, 1)
            if self.knee_angle is not None
            else None,
            "hip_angle": round(self.hip_angle, 1)
            if self.hip_angle is not None
            else None,
            "back_angle": round(self.back_angle, 1)
            if self.back_angle is not None
            else None,
            "rep_count": self.rep_count,
            "state": self.state,
            "form_score": self.form_score,
            "feedback": self.feedback,
        }
