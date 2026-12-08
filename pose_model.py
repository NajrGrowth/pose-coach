"""The MediaPipe pose model: download it when it is missing, then open it.

The model file (about 30 MB) is not in git. The first time it is needed it is
downloaded from Google's official MediaPipe address into models/, and after
that the copy on disk is used.
"""

import urllib.request

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions

from detect_joints import MODEL

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")


def ensure_model():
    """Download the model file if it is not there yet. Returns its path."""
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        partial = MODEL.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.rename(MODEL)  # only a complete download gets the real name
    return MODEL


def make_detector():
    """A PoseLandmarker that can find up to 3 people, like compare_pose.py uses."""
    options = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ensure_model())),
                                    num_poses=3)
    return PoseLandmarker.create_from_options(options)
