"""Posing coach: choose your pose, upload a photo and get feedback.

Start it from the folder that holds pose_coach with:
    pose_coach/.venv/bin/streamlit run pose_coach/app.py

Everything it needs is inside pose_coach:
    classifier/              the Assignment 1 classifier (model.onnx, model.json,
                             and prepare_image in prepare.py)
    reference_ranges.json    the reference angles, made by build_references.py
                             (only numbers; the reference photos are not needed)
    models/                  the MediaPipe pose model, downloaded on first start
"""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

from classifier.prepare import prepare_image
from compare_pose import NAMES, find_joints, measure
from feedback import FLAT_PHOTO_WARNING, load_ranges, tip
from pose_model import MODEL, ensure_model, make_detector
from poses import POSES

HERE = Path(__file__).resolve().parent

# The classifier from Assignment 1, as exported for the web page.
CLASSIFIER = HERE / "classifier" / "model.onnx"
LABELS = json.loads((HERE / "classifier" / "model.json").read_text())["labels"]


@st.cache_resource
def classifier_session():
    return ort.InferenceSession(str(CLASSIFIER), providers=["CPUExecutionProvider"])


@st.cache_resource(show_spinner=False)
def model_file():
    """Download the MediaPipe model once per server (see pose_model.ensure_model)."""
    return ensure_model()


@st.cache_resource
def pose_detector():
    model_file()
    return make_detector()


@st.cache_data
def ranges():
    """The reference angles of every pose that has feedback, from reference_ranges.json."""
    return load_ranges()


def classify(photo):
    """(label, confidence) for one photo, with the Assignment 1 preparation."""
    x = prepare_image(Image.open(photo))[None]
    logits = classifier_session().run(["logits"], {"image": x})[0][0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    best = int(probs.argmax())
    return LABELS[best], float(probs[best])


def analyse(photo, pose):
    """Everything the page shows for one photo and the pose I chose, as a dict.

    The feedback follows my choice. The classifier's guess is only extra
    information and never blocks the feedback. A pose has feedback when it is
    in reference_ranges.json; its back_pose flag there decides the left/right swap.
    """
    reference = ranges().get(pose)
    back_pose = reference["back_pose"] if reference else POSES[pose]["back_pose"]
    label, confidence = classify(photo)
    drawn, joints, _ = find_joints(pose_detector(), photo, back_pose=back_pose)
    result = {"label": label, "confidence": confidence, "drawn": drawn, "tips": [], "message": None}
    if joints is None:
        result["message"] = "No person was found in this photo. Try a photo where your whole upper body is clearly visible."
    elif reference is None:
        result["message"] = "Feedback for this pose is not available yet."
    else:
        mine, _ = measure(joints)
        result["tips"] = [tip(name, mine.get(name), reference["angles"][name]) for name in NAMES]
    return result


def page():
    st.title("Posing coach")
    if MODEL.exists():
        model_file()
    else:
        with st.spinner("Downloading the pose model (about 30 MB). This only happens the first time..."):
            model_file()

    pose = st.selectbox("Which pose is in your photo?", list(POSES))
    upload = st.file_uploader("Upload a photo of your pose", type=["png", "jpg", "jpeg"])
    if upload is None:
        return

    # MediaPipe reads a file, so keep the upload in a temporary file while analysing it.
    with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix) as f:
        f.write(upload.getvalue())
        f.flush()
        with st.spinner("Looking at your photo..."):
            result = analyse(f.name, pose)

    left, right = st.columns(2)
    left.image(upload.getvalue(), caption="Your photo", width="stretch")
    if result["drawn"] is not None:
        right.image(cv2.cvtColor(result["drawn"], cv2.COLOR_BGR2RGB), caption="Detected joints",
                    width="stretch")

    st.subheader(f"Pose: {pose}")
    st.caption(f"The classifier thinks: {result['label'].replace('_', ' ')} ({result['confidence']:.0%}). "
               "The classifier does not know rear relaxed yet.")
    if result["message"]:
        st.warning(result["message"])
    else:
        st.subheader("Feedback")
        for line in result["tips"]:
            st.write(f"- {line}")
    st.caption(FLAT_PHOTO_WARNING)


if __name__ == "__main__":
    page()
