"""Compare the joint angles in my photo with a folder of reference photos.

Usage (from the project folder):
    pose_coach/.venv/bin/python pose_coach/compare_pose.py pose_coach/test_photos/back_lat_spread.png pose_coach/references/rear_relaxed

For every photo it runs MediaPipe Pose (the same model as detect_joints.py),
keeps only joints with visibility >= 0.7, and measures five angles in degrees:

    left/right elbow     the angle at the elbow between upper arm and forearm
                         (180 = arm straight)
    left/right shoulder  the angle at the shoulder between the upper arm and
                         the side of the torso (shoulder to hip on the same side)
                         (0 = arm hanging along the body, 90 = arm straight out)
    shoulder tilt        the angle of the line from the left to the right
                         shoulder against horizontal; positive when the right
                         shoulder is higher in the picture

Angles are measured in pixels, so a photo that is wider than it is high is not
stretched. "Left" and "right" are the person's own.

It saves every reference photo with the joints drawn on it into
pose_coach/references_joints/, and prints a table for my photo against the
references. It gives numbers only, no advice.
"""

import math
import statistics
import sys
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (PoseLandmark, PoseLandmarker,
                                           PoseLandmarkerOptions,
                                           PoseLandmarksConnections)

from detect_joints import MAIN_JOINTS, MODEL, colour

# ---------------------------------------------------------------------------
# Settings you can change
# ---------------------------------------------------------------------------

# What to leave out of the reference numbers, after checking the pictures in
# references_joints/ with your own eyes. Each line: a part of the reference
# file name, and the angles to leave out for that photo. The angle names are:
# "left elbow", "right elbow", "left shoulder", "right shoulder", "shoulder tilt".
EXCLUDE = [
    ("18.58.14", ["right elbow"]),  # reference 5: right elbow dot between lat and elbow
    ("18.56.36", ["left elbow"]),   # reference 2: left wrist dot on the upper arm, not on the hand
    ("IMG_3760", ["left elbow", "right elbow", "left shoulder", "right shoulder", "shoulder tilt"]),
    ("IMG_3766", ["left elbow", "right elbow", "left shoulder", "right shoulder", "shoulder tilt"]),
]

# True for a pose where the back faces the camera. Then the person's left is
# always on the left of the picture, and when MediaPipe has it the other way
# round (it thinks the person faces the camera), left and right are swapped back.
BACK_POSE = True

MIN_VISIBILITY = 0.7

# ---------------------------------------------------------------------------

OUT = Path(__file__).parent / "references_joints"
EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Each angle: its name and the three joints (the middle one is where the angle is).
ANGLES = [
    ("left elbow", "LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
    ("right elbow", "RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"),
    ("left shoulder", "LEFT_ELBOW", "LEFT_SHOULDER", "LEFT_HIP"),
    ("right shoulder", "RIGHT_ELBOW", "RIGHT_SHOULDER", "RIGHT_HIP"),
]
TILT = "shoulder tilt"
NAMES = [a[0] for a in ANGLES] + [TILT]


def angle_at(a, b, c):
    """The angle at point b between the lines b-a and b-c, in degrees (0 to 180)."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def find_joints(detector, photo, back_pose=None, draw_legs=True):
    """Run MediaPipe on one photo. Returns (image, joints, notes).

    joints: {name: (x_px, y_px, visibility)} for the 12 main joints of the
    largest person found. notes: remarks about this photo.
    back_pose: True for a pose where the back faces the camera (then left and
    right are swapped back when MediaPipe has them the wrong way round), False
    for a pose where it does not. None uses the BACK_POSE setting above.
    draw_legs: False leaves the knees, ankles, heels and feet out of the
    picture (only the drawing; the joints and angles are the same).
    """
    if back_pose is None:
        back_pose = BACK_POSE
    image = cv2.imread(str(photo))
    if image is None:
        return None, None, ["could not be read as an image"]
    height, width = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    notes = []
    if not result.pose_landmarks:
        return image, None, ["MediaPipe found no person"]

    def size(points):
        xs = [p.x for p in points]
        ys = [p.y for p in points]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    people = result.pose_landmarks
    if len(people) > 1:
        notes.append(f"MediaPipe found {len(people)} people; the largest one is used")
    points = max(people, key=size)

    joints = {}
    for name in MAIN_JOINTS:
        p = points[PoseLandmark[name].value]
        joints[name] = (p.x * width, p.y * height, p.visibility)
        if not (0 <= p.x <= 1 and 0 <= p.y <= 1):
            notes.append(f"{name.lower()} is outside the picture (cut off)")

    # In a back pose the person's left shoulder is on the left of the picture.
    # If MediaPipe has it on the right, it mixed up left and right: swap them back.
    if back_pose and joints["LEFT_SHOULDER"][0] > joints["RIGHT_SHOULDER"][0]:
        joints = {name: joints[swap_side(name)] for name in joints}
        notes.append("left and right were swapped back (MediaPipe thought the person faces the camera)")

    # Draw it, as in detect_joints.py.
    thickness = max(2, width // 300)

    def pixel(i):
        return int(points[i].x * width), int(points[i].y * height)
    first_leg_point = PoseLandmark.LEFT_KNEE.value  # knees, ankles, heels and feet come after the hips
    for connection in PoseLandmarksConnections.POSE_LANDMARKS:
        if not draw_legs and max(connection.start, connection.end) >= first_leg_point:
            continue
        cv2.line(image, pixel(connection.start), pixel(connection.end), (255, 255, 255), thickness)
    for name in MAIN_JOINTS:
        i = PoseLandmark[name].value
        if not draw_legs and i >= first_leg_point:
            continue
        cv2.circle(image, pixel(i), thickness * 3, colour(points[i].visibility), -1)
    return image, joints, notes


def swap_side(name):
    """LEFT_ELBOW <-> RIGHT_ELBOW, and so on."""
    if name.startswith("LEFT_"):
        return "RIGHT_" + name[5:]
    return "LEFT_" + name[6:]


def measure(joints):
    """The five angles of one photo. Returns ({angle: degrees}, {angle: reason it was skipped})."""
    values, skipped = {}, {}
    for name, a, b, c in ANGLES:
        low = [j for j in (a, b, c) if joints[j][2] < MIN_VISIBILITY]
        if low:
            skipped[name] = "low visibility: " + ", ".join(f"{j.lower()} {joints[j][2]:.2f}" for j in low)
        else:
            values[name] = angle_at(joints[a][:2], joints[b][:2], joints[c][:2])
    left, right = joints["LEFT_SHOULDER"], joints["RIGHT_SHOULDER"]
    low = [n for n, j in (("left_shoulder", left), ("right_shoulder", right)) if j[2] < MIN_VISIBILITY]
    if low:
        skipped[TILT] = "low visibility: " + ", ".join(low)
    else:
        # y grows downwards in a picture, so the right shoulder is higher when its y is smaller.
        values[TILT] = math.degrees(math.atan2(left[1] - right[1], abs(right[0] - left[0])))
    return values, skipped


def excluded(photo):
    """The angles the EXCLUDE list leaves out for this photo."""
    out = []
    for part, angles in EXCLUDE:
        if part in photo.name:
            out += angles
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: compare_pose.py <my photo> <reference folder>")
    mine, folder = Path(sys.argv[1]), Path(sys.argv[2])
    references = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)
    OUT.mkdir(exist_ok=True)
    for part, angles in EXCLUDE:
        unknown = [a for a in angles if a not in NAMES]
        if unknown:
            sys.exit(f"EXCLUDE: unknown angle name {unknown}; use one of {NAMES}")
        if not any(part in p.name for p in references):
            print(f"note: EXCLUDE line '{part}' matches no reference photo")

    options = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), num_poses=3)
    with PoseLandmarker.create_from_options(options) as detector:
        _, my_joints, my_notes = find_joints(detector, mine)
        if my_joints is None:
            sys.exit(f"{mine.name}: {my_notes[0]}")
        my_values, my_skipped = measure(my_joints)

        print(f"Reference photos in {folder}: {len(references)}\n")
        per_ref = []  # one {angle: degrees} per reference photo, after skipping and excluding
        for i, photo in enumerate(references, start=1):
            image, joints, notes = find_joints(detector, photo)
            print(f"ref{i}: {photo.name}")
            if joints is None:
                print(f"  skipped: {notes[0]}\n")
                per_ref.append({})
                continue
            out = OUT / f"ref{i}_{photo.stem}_joints{photo.suffix}"
            cv2.imwrite(str(out), image)
            values, skipped = measure(joints)
            for name in excluded(photo):
                if name in values:
                    del values[name]
                    skipped[name] = "left out by the EXCLUDE list"
            for note in notes:
                print(f"  note: {note}")
            for name in NAMES:
                if name in skipped:
                    print(f"  {name} skipped: {skipped[name]}")
            print(f"  saved {out.name}\n")
            per_ref.append(values)

    print(f"My photo: {mine.name}")
    for note in my_notes:
        print(f"  note: {note}")
    for name in NAMES:
        if name in my_skipped:
            print(f"  {name} skipped: {my_skipped[name]}")
    print()

    refs = [f"ref{i}" for i in range(1, len(references) + 1)]
    print(f"{'angle':15s} {'mine':>6s} " + " ".join(f"{r:>6s}" for r in refs)
          + f" {'used':>5s} {'average':>8s} {'median':>7s} {'range':>15s} {'mine-avg':>9s}")
    for name in NAMES:
        values = [v[name] for v in per_ref if name in v]
        me = f"{my_values[name]:6.1f}" if name in my_values else f"{'-':>6s}"
        singles = " ".join(f"{v[name]:6.1f}" if name in v else f"{'-':>6s}" for v in per_ref)
        if values:
            avg = statistics.mean(values)
            rng = f"{min(values):.1f} to {max(values):.1f}"
            diff = f"{my_values[name] - avg:+9.1f}" if name in my_values else f"{'-':>9s}"
            print(f"{name:15s} {me} {singles} {len(values):5d} {avg:8.1f} {statistics.median(values):7.1f} {rng:>15s} {diff}")
        else:
            print(f"{name:15s} {me} {singles} {0:5d} {'-':>8s} {'-':>7s} {'-':>15s} {'-':>9s}")
    print(f"\n'-' = skipped (visibility below {MIN_VISIBILITY} or in the EXCLUDE list). "
          f"'used' = how many references gave that angle. mine-avg = my angle minus the average.")


if __name__ == "__main__":
    main()
