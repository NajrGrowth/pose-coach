"""The MediaPipe pose model: download it when it is missing, then open it.

The model file (about 30 MB) is not in git. The first time it is needed it is
downloaded from Google's official MediaPipe address into models/, and after
that the copy on disk is used.
"""

import os
import tempfile
import urllib.request

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions

from detect_joints import MODEL

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")


def ensure_model():
    """Download the model file if it is not there yet. Returns its path.

    Safe when two sessions start at the same time: each downloads into its own
    temporary file in models/, and only a complete download is moved onto the
    real name. If another session already put the model there, that file is
    used and the extra download is thrown away.
    """
    if MODEL.exists():
        return MODEL
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=MODEL.parent, prefix="pose_landmarker_", suffix=".part")
    os.close(fd)
    try:
        urllib.request.urlretrieve(MODEL_URL, temp)
        if MODEL.exists():
            os.remove(temp)  # another session finished first: use its file
        else:
            os.replace(temp, MODEL)  # one step, so nobody ever sees half a file
    except BaseException:
        if os.path.exists(temp):
            os.remove(temp)
        raise
    return MODEL


def make_detector():
    """A PoseLandmarker that can find up to 3 people, like compare_pose.py uses."""
    options = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ensure_model())),
                                    num_poses=3)
    return PoseLandmarker.create_from_options(options)
