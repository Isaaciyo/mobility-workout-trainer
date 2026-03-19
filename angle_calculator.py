"""
angle_calculator.py
-------------------
Utility functions for computing joint angles from 3D/2D landmark coordinates.
"""

import numpy as np
import math


def calculate_angle(a, b, c):
    """
    Calculate the angle (in degrees) at joint B, formed by points A-B-C.

    Uses the dot-product formula:
        angle = arccos( (BA · BC) / (|BA| * |BC|) )

    Parameters
    ----------
    a, b, c : array-like of length 2 or 3
        Coordinates of the three joints.
        b is the vertex (the joint whose angle we measure).

    Returns
    -------
    float : angle in degrees, clamped to [0, 180].
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b  # vector from vertex to point A
    bc = c - b  # vector from vertex to point C

    dot_product = np.dot(ba, bc)
    magnitude = np.linalg.norm(ba) * np.linalg.norm(bc)

    # Guard against division by zero when two points overlap
    if magnitude == 0:
        return 0.0

    # Clamp cosine to [-1, 1] to avoid arccos domain errors from float rounding
    cos_angle = np.clip(dot_product / magnitude, -1.0, 1.0)
    angle_rad = math.acos(cos_angle)
    return math.degrees(angle_rad)


def get_landmark_coords(landmark, frame_width, frame_height):
    """
    Convert a normalised MediaPipe landmark to pixel coordinates.

    Parameters
    ----------
    landmark : mediapipe NormalizedLandmark
    frame_width, frame_height : int

    Returns
    -------
    tuple : (x_pixels, y_pixels)
    """
    x = int(landmark.x * frame_width)
    y = int(landmark.y * frame_height)
    return (x, y)
