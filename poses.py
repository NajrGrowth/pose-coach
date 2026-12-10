"""The poses of the posing coach, in one place.

For each pose:
    folder     the folder of reference photos (inside pose_coach), or None when
               there is no feedback for this pose yet
    back_pose  True when the back faces the camera. Then the person's left is
               on the left of the picture, and left and right are swapped back
               when MediaPipe has them the wrong way round.

To add feedback for a pose: put its reference photos in a folder, write the
folder here, and run build_references.py again. The app itself only reads
reference_ranges.json, so it does not need the photos.
"""

POSES = {
    "rear relaxed":       {"folder": "references/rear_relaxed", "back_pose": True},
    "back lat spread":    {"folder": None, "back_pose": True},
    "back double biceps": {"folder": "references/back_double_biceps", "back_pose": True},
    "side chest":         {"folder": None, "back_pose": False},
    "side triceps":       {"folder": None, "back_pose": False},
}
