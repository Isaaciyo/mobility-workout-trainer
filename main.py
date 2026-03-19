"""
main.py
-------
AI Fitness Form Analyzer — entry point.

Usage
-----
    python main.py              # normal mode
    python main.py --demo       # symposium demo mode (large text)
    python main.py --camera 1   # use a different webcam index
"""

import argparse
import sys
import cv2

from pose_detector    import PoseDetector
from exercise_analyzer import SquatAnalyzer
from ui_overlay       import draw_hud, draw_angle_labels, draw_center_zone


# ── CLI arguments ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="AI Fitness Form Analyzer")
    parser.add_argument("--demo",   action="store_true",
                        help="Enable demo mode with larger UI for presentations")
    parser.add_argument("--camera", type=int, default=0,
                        help="Webcam device index (default: 0)")
    parser.add_argument("--width",  type=int, default=1280,
                        help="Capture width  (default: 1280)")
    parser.add_argument("--height", type=int, default=720,
                        help="Capture height (default: 720)")
    return parser.parse_args()


# ── Main loop ──────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Open webcam ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {args.camera}.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── Initialise modules ────────────────────────────────────────────────────
    detector = PoseDetector(
        model_path="pose_landmarker_full.task",
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    analyzer = SquatAnalyzer(side="left")

    print("[INFO] AI Fitness Form Analyzer running. Press 'q' to quit, 'r' to reset reps.")
    if args.demo:
        print("[INFO] DEMO MODE enabled.")

    # ── Demo mode instruction banner (shown for first 5 seconds) ─────────────
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to read frame — retrying...")
            continue

        # Mirror so the view feels natural (like a mirror)
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # ── Pose detection ────────────────────────────────────────────────────
        results   = detector.detect(frame)
        landmarks = detector.get_landmarks(results, w, h)

        # Draw MediaPipe skeleton
        detector.draw_skeleton(frame, results)

        # ── Exercise analysis ─────────────────────────────────────────────────
        analysis = analyzer.analyse(landmarks)

        # ── Overlay ───────────────────────────────────────────────────────────
        draw_center_zone(frame)
        draw_angle_labels(frame, landmarks, analysis)
        draw_hud(frame, analysis, demo_mode=args.demo)

        # Show demo instructions for the first ~150 frames (~5 s at 30 fps)
        if args.demo and frame_count < 150:
            _draw_instructions(frame, w, h)

        # ── Display ───────────────────────────────────────────────────────────
        cv2.imshow("AI Fitness Form Analyzer", frame)
        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            analyzer.rep_count = 0
            print("[INFO] Rep counter reset.")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    detector.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Session ended. Total reps: {analyzer.rep_count}")


# ── Demo instruction overlay ───────────────────────────────────────────────────

def _draw_instructions(frame, w, h):
    """
    Overlay a semi-transparent instruction panel in the centre of the frame.
    Shown during the first few seconds of demo mode.
    """
    import cv2
    lines = [
        "Stand in front of the camera",
        "Perform a squat",
        "Keep your full body visible",
        "Press  'q'  to quit",
    ]
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.9
    thick = 1
    pad   = 20
    lh    = 42

    panel_h = len(lines) * lh + pad * 2
    panel_w = 460
    px = (w - panel_w) // 2
    py = (h - panel_h) // 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h), (0, 220, 80), 2)

    for i, line in enumerate(lines):
        tw = cv2.getTextSize(line, font, scale, thick)[0][0]
        tx = px + (panel_w - tw) // 2
        ty = py + pad + (i + 1) * lh - 8
        cv2.putText(frame, line, (tx, ty), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


if __name__ == "__main__":
    main()
