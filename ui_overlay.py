"""
ui_overlay.py
-------------
All OpenCV drawing helpers for the real-time HUD overlay.

Responsibilities
----------------
- Rep counter panel
- Form score bar
- Feedback text
- Angle labels drawn at each joint
- Demo mode banner
"""

import cv2
import numpy as np

# ── Colour palette (BGR) ──────────────────────────────────────────────────────
GREEN   = (0,   220,  80)
YELLOW  = (0,   200, 255)
RED     = (0,    60, 255)
WHITE   = (255, 255, 255)
BLACK   = (0,     0,   0)
DARK_BG = (20,   20,  20)
CYAN    = (255, 200,   0)

# ── Font settings ─────────────────────────────────────────────────────────────
FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX


def _score_colour(score):
    """Return a BGR colour representing form quality."""
    if score >= 8:
        return GREEN
    if score >= 5:
        return YELLOW
    return RED


def draw_center_zone(frame, center_zone=0.6):
    """
    Draw a subtle vertical guide showing the active tracking zone.
    The person should stand inside this region.
    """
    h, w = frame.shape[:2]
    margin = int(w * (1.0 - center_zone) / 2)
    x0, x1 = margin, w - margin

    overlay = frame.copy()
    # Dim the areas outside the zone
    cv2.rectangle(overlay, (0, 0),  (x0, h), (0, 0, 0), -1)
    cv2.rectangle(overlay, (x1, 0), (w,  h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

    # Zone border lines
    cv2.line(frame, (x0, 0), (x0, h), (0, 200, 255), 1, cv2.LINE_AA)
    cv2.line(frame, (x1, 0), (x1, h), (0, 200, 255), 1, cv2.LINE_AA)

    # Label
    label = "Stand here"
    (tw, _), _ = cv2.getTextSize(label, FONT_SMALL, 0.5, 1)
    cv2.putText(frame, label, ((x0 + x1 - tw) // 2, 20),
                FONT_SMALL, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    return frame


def draw_hud(frame, analysis, demo_mode=False):
    """
    Draw the complete heads-up display onto *frame* in-place.

    Parameters
    ----------
    frame    : np.ndarray  BGR frame from OpenCV
    analysis : dict        output from SquatAnalyzer.analyse()
    demo_mode: bool        if True, use larger text suitable for demos
    """
    h, w = frame.shape[:2]

    if demo_mode:
        _draw_demo_banner(frame, w)

    _draw_stats_panel(frame, analysis, w, h, demo_mode)
    _draw_feedback(frame, analysis["feedback"], w, h, demo_mode)

    return frame


def draw_angle_labels(frame, landmarks, analysis):
    """
    Render joint-angle numbers next to the knee and hip joints.

    Parameters
    ----------
    landmarks : dict | None   pixel coords from PoseDetector.get_landmarks()
    analysis  : dict          output from SquatAnalyzer.analyse()
    """
    if landmarks is None:
        return frame

    label_map = {
        "left_knee":  ("knee_angle",  analysis.get("knee_angle")),
        "left_hip":   ("hip_angle",   analysis.get("hip_angle")),
        "left_shoulder": ("back_angle", analysis.get("back_angle")),
    }

    for joint, (_, value) in label_map.items():
        if value is None or joint not in landmarks:
            continue
        x, y = landmarks[joint][0], landmarks[joint][1]
        label = f"{int(value)}\u00b0"   # e.g.  "87°"
        # Small dark background rectangle for readability
        (tw, th), _ = cv2.getTextSize(label, FONT_SMALL, 0.55, 1)
        cv2.rectangle(frame, (x + 8, y - th - 4), (x + 8 + tw + 4, y + 4), DARK_BG, -1)
        cv2.putText(frame, label, (x + 10, y), FONT_SMALL, 0.55, CYAN, 1, cv2.LINE_AA)

    return frame


# ── Private helpers ────────────────────────────────────────────────────────────

def _draw_stats_panel(frame, analysis, w, h, demo_mode):
    """Top-left stats box: reps, state, form score bar."""
    scale     = 1.2 if demo_mode else 0.75
    thickness = 2   if demo_mode else 1
    pad       = 15
    line_h    = 45  if demo_mode else 28

    # Semi-transparent background
    panel_w = 280 if demo_mode else 210
    panel_h = line_h * 4 + pad * 2
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), DARK_BG, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    y = pad + line_h

    # Reps
    rep_text = f"Reps: {analysis['rep_count']}"
    cv2.putText(frame, rep_text, (pad, y), FONT, scale, WHITE, thickness, cv2.LINE_AA)
    y += line_h

    # State
    state_text = f"State: {analysis['state'].replace('_', ' ').title()}"
    cv2.putText(frame, state_text, (pad, y), FONT_SMALL, scale * 0.75, YELLOW, 1, cv2.LINE_AA)
    y += line_h

    # Form score  e.g.  "Form: ███████░░░  7/10"
    score = analysis["form_score"]
    colour = _score_colour(score)
    score_text = f"Form: {score}/10"
    cv2.putText(frame, score_text, (pad, y), FONT, scale, colour, thickness, cv2.LINE_AA)
    y += line_h

    # Score bar (10 segments)
    bar_x, bar_y = pad, y
    seg_w, seg_h = 18 if demo_mode else 14, 12 if demo_mode else 8
    for i in range(10):
        filled = i < score
        seg_colour = colour if filled else (60, 60, 60)
        x0 = bar_x + i * (seg_w + 2)
        cv2.rectangle(frame, (x0, bar_y - seg_h), (x0 + seg_w, bar_y), seg_colour, -1)


def _draw_feedback(frame, feedback_list, w, h, demo_mode):
    """Bottom-centre feedback messages."""
    if not feedback_list:
        return

    scale     = 1.0 if demo_mode else 0.7
    thickness = 2   if demo_mode else 1
    line_h    = 38  if demo_mode else 26

    # Stack messages upward from the bottom
    start_y = h - 20
    for msg in reversed(feedback_list):
        # Choose colour: green for "Good", red for corrections
        colour = GREEN if "Good" in msg else RED

        (tw, th), _ = cv2.getTextSize(msg, FONT, scale, thickness)
        x = (w - tw) // 2
        y = start_y

        # Background pill
        cv2.rectangle(frame,
                       (x - 10, y - th - 8),
                       (x + tw + 10, y + 8),
                       DARK_BG, -1)
        cv2.rectangle(frame,
                       (x - 10, y - th - 8),
                       (x + tw + 10, y + 8),
                       colour, 1)

        cv2.putText(frame, msg, (x, y), FONT, scale, colour, thickness, cv2.LINE_AA)
        start_y -= line_h


def _draw_demo_banner(frame, w):
    """Large title banner for symposium demo mode."""
    title = "AI FITNESS COACH"
    scale = 1.4
    thick = 2
    (tw, _), _ = cv2.getTextSize(title, FONT, scale, thick)
    x = (w - tw) // 2

    # Background strip
    cv2.rectangle(frame, (0, 0), (w, 50), DARK_BG, -1)
    cv2.putText(frame, title, (x, 38), FONT, scale, GREEN, thick, cv2.LINE_AA)
