"""Turn the angle comparison into simple coaching tips.

Usage (from the project folder):
    pose_coach/.venv/bin/python pose_coach/feedback.py pose_coach/test_photos/back_lat_spread.png "rear relaxed"

It measures the same angles as compare_pose.py (same visibility limit) and
compares my angle with the range of the reference values in
reference_ranges.json (made by build_references.py), lowest to highest. Inside
the range, or less than TOLERANCE degrees outside it, that part is good;
further outside, it prints one short tip. The left/right swap follows the
pose's back_pose flag in that file.
"""

import json
import sys
from pathlib import Path

from compare_pose import NAMES, TILT, find_joints, measure
from pose_model import make_detector

RANGES = Path(__file__).resolve().parent / "reference_ranges.json"
FLAT_PHOTO_WARNING = ("This feedback is based on a flat photo, so it can be less accurate "
                      "if the camera angle or distance is different.")

TOLERANCE = 5        # degrees outside the reference range that still count as good
MIN_REFERENCES = 4   # fewer reference photos than this: "not sure about this one"

# What each angle is called in a tip, and what to say when it is too big or too small.
# Elbow: bigger = straighter arm. Shoulder: bigger = arm further from the body.
# Shoulder tilt: bigger = right shoulder higher than the left.
TIPS = {
    "left elbow": ("your left elbow", "Bend your left elbow a bit more.", "Straighten your left arm a little."),
    "right elbow": ("your right elbow", "Bend your right elbow a bit more.", "Straighten your right arm a little."),
    "left shoulder": ("your left arm position", "Bring your left arm slightly closer to your body.",
                      "Move your left arm slightly further from your body."),
    "right shoulder": ("your right arm position", "Bring your right arm slightly closer to your body.",
                       "Move your right arm slightly further from your body."),
    TILT: ("your shoulder line", "Lower your right shoulder a little.", "Lower your left shoulder a little."),
}


def load_ranges(path=RANGES):
    """{pose: {"back_pose": bool, "angles": {angle: [degrees, ...]}}} from reference_ranges.json."""
    return json.loads(Path(path).read_text())


def tip(name, mine, refs):
    """One line of feedback for one angle."""
    label, too_big, too_small = TIPS[name]
    if mine is None:
        return f"{label[0].upper() + label[1:]} could not be checked: it is not clearly visible in the photo."
    if not refs:
        return f"{label[0].upper() + label[1:]} could not be checked."
    unsure = " (not sure about this one)" if len(refs) < MIN_REFERENCES else ""
    if mine > max(refs) + TOLERANCE:
        return too_big + unsure
    if mine < min(refs) - TOLERANCE:
        return too_small + unsure
    return f"{label[0].upper() + label[1:]} looks good.{unsure}"


def main():
    ranges = load_ranges()
    if len(sys.argv) != 3 or sys.argv[2] not in ranges:
        sys.exit(f"Usage: feedback.py <my photo> <pose>, with a pose from reference_ranges.json: {list(ranges)}")
    mine, pose = Path(sys.argv[1]), ranges[sys.argv[2]]

    with make_detector() as detector:
        _, joints, notes = find_joints(detector, mine, back_pose=pose["back_pose"])
    if joints is None:
        sys.exit(f"{mine.name}: {notes[0]}")
    my_values, _ = measure(joints)

    print(f"Feedback for {mine.name}:\n")
    for name in NAMES:
        print(f"- {tip(name, my_values.get(name), pose['angles'][name])}")
    print(f"\n{FLAT_PHOTO_WARNING}")


if __name__ == "__main__":
    main()
