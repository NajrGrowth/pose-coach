"""Find body joints in one photo with MediaPipe Pose, draw them, and print them.

Usage (from the project folder):
    pose_coach/.venv/bin/python pose_coach/detect_joints.py path/to/photo.png

It saves a copy of the photo with the joints drawn on it next to the original,
named <photo>_joints.<same extension>, and prints the main joints.

"Left" and "right" are the person's own left and right, not the left and right
side of the photo. Visibility is MediaPipe's own guess, from 0 to 1, of how
likely the joint is to be visible (not hidden behind the body or outside the
photo). A low number means "probably hidden, the position is a guess".
"""

import sys
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (PoseLandmark, PoseLandmarker,
                                           PoseLandmarkerOptions,
                                           PoseLandmarksConnections)

MODEL = Path(__file__).parent / "models" / "pose_landmarker_heavy.task"

# The 12 main joints, in the order they are printed.
MAIN_JOINTS = [
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE",
]


def colour(visibility):
    """Green for a joint MediaPipe is sure about, orange in between, red when unsure (BGR)."""
    if visibility >= 0.8:
        return (0, 200, 0)
    if visibility >= 0.5:
        return (0, 165, 255)
    return (0, 0, 255)


def main():
    if len(sys.argv) != 2:
        sys.exit("Give one photo: pose_coach/.venv/bin/python pose_coach/detect_joints.py photo.png")
    photo = Path(sys.argv[1])
    image = cv2.imread(str(photo))  # OpenCV reads photos as BGR
    if image is None:
        sys.exit(f"Could not read {photo} as an image")
    height, width = image.shape[:2]

    # Run MediaPipe Pose on the photo. It wants RGB, so convert from BGR first.
    options = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), num_poses=1)
    with PoseLandmarker.create_from_options(options) as detector:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if not result.pose_landmarks:
        sys.exit(f"{photo.name}: MediaPipe found no person in this photo")
    points = result.pose_landmarks[0]  # 33 points, x and y from 0 to 1

    def pixel(i):
        return int(points[i].x * width), int(points[i].y * height)

    # Draw the lines between joints, then the joints themselves.
    thickness = max(2, width // 300)
    for connection in PoseLandmarksConnections.POSE_LANDMARKS:
        cv2.line(image, pixel(connection.start), pixel(connection.end), (255, 255, 255), thickness)
    for name in MAIN_JOINTS:
        i = PoseLandmark[name].value
        cv2.circle(image, pixel(i), thickness * 3, colour(points[i].visibility), -1)

    out = photo.with_name(f"{photo.stem}_joints{photo.suffix}")
    cv2.imwrite(str(out), image)

    print(f"{photo.name}: {width} x {height} pixels")
    print(f"  {'joint':16s} {'x (px)':>7s} {'y (px)':>7s} {'visibility':>11s}")
    for name in MAIN_JOINTS:
        i = PoseLandmark[name].value
        x, y = pixel(i)
        print(f"  {name.lower():16s} {x:7d} {y:7d} {points[i].visibility:11.2f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
