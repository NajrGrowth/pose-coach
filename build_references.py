"""Measure the reference photos once and save only the numbers.

Usage (from the project folder):
    pose_coach/.venv/bin/python pose_coach/build_references.py

For every pose in poses.py that has a reference folder, it measures the joint
angles of all its reference photos with the code of compare_pose.py (the same
EXCLUDE list and visibility limit, and the pose's own back_pose flag) and
writes reference_ranges.json:

    {"rear relaxed": {"back_pose": true,
                      "angles": {"left elbow": [105.7, 116.7], ...}},
     ...}

The file holds only numbers: no file names and no images. The app reads it
instead of the photos, so the photos never have to be published. After adding
or changing reference photos, run this script again.
"""

import json
from pathlib import Path

from compare_pose import EXTENSIONS, NAMES, excluded, find_joints, measure
from pose_model import make_detector
from poses import POSES

HERE = Path(__file__).resolve().parent
OUT = HERE / "reference_ranges.json"


def reference_values(detector, folder, back_pose):
    """{angle: [degrees, one per reference photo that gave it]}, after skipping and EXCLUDE."""
    values = {name: [] for name in NAMES}
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)
    for photo in photos:
        _, joints, _ = find_joints(detector, photo, back_pose=back_pose)
        if joints is None:
            continue
        angles, _ = measure(joints)
        for name in excluded(photo):
            angles.pop(name, None)
        for name, value in angles.items():
            values[name].append(value)
    return values, len(photos)


def main():
    ranges = {}
    with make_detector() as detector:
        for pose, settings in POSES.items():
            if settings["folder"] is None:
                continue
            folder = HERE / settings["folder"]
            values, n_photos = reference_values(detector, folder, settings["back_pose"])
            ranges[pose] = {"back_pose": settings["back_pose"], "angles": values}
            print(f"{pose}: {n_photos} reference photos")
            for name in NAMES:
                print(f"  {name:15s} {len(values[name]):3d} values")
    OUT.write_text(json.dumps(ranges, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
