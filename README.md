# Posing coach

A prototype posing coach for bodybuilding. You choose your pose and upload a
photo. The app:

- draws the body joints it finds (MediaPipe Pose),
- compares your joint angles (elbows, arms against the body, shoulder line)
  with the range of good reference poses, and gives short tips such as
  "Bend your left elbow a bit more",
- shows what my image classifier from Assignment 1 (MAS1004 Data & AI, a
  ResNet18 for four poses) thinks the pose is, as extra information.

Feedback is available for **rear relaxed** and **back double biceps**. The
other poses are in the list as "coming soon" and get feedback once they have
reference values. For back double biceps (one of the classifier's four poses),
the app also gently asks "Did you pick the right pose?" when the classifier is
at least 70% sure the photo shows a different pose; the feedback is shown
either way.

The feedback is based on a flat photo, so it can be less accurate if the
camera angle or distance is different.

## Run it on your own computer

You need Python 3.12. In this folder:

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Then open http://localhost:8501. The first start downloads the MediaPipe pose
model (about 30 MB) into `models/`; after that it is used from there.

## What is in this folder

| file | what it does |
|---|---|
| `app.py` | the Streamlit app |
| `poses.py` | the list of poses, with the reference folder and back-pose flag of each |
| `reference_ranges.json` | the reference angles per pose: only numbers, no photos |
| `build_references.py` | measures the reference photos and writes `reference_ranges.json` |
| `feedback.py` | turns my angles and the reference ranges into tips |
| `compare_pose.py` | finds the joints, measures the angles, and holds the EXCLUDE list for reference photos with wrong joints |
| `detect_joints.py`, `pose_model.py` | MediaPipe: drawing joints, and downloading the model |
| `classifier/` | the Assignment 1 classifier: `model.onnx`, `model.json`, `prepare.py` |
| `requirements.txt`, `packages.txt` | Python packages, and system packages for Streamlit Community Cloud |

The reference photos themselves are other people's photos. They stay on my
own computer (`references/`, ignored by git) and are not needed to run the app.

## Adding feedback for another pose

1. Put good reference photos of the pose in a folder in `references/`.
2. Write that folder in `poses.py`.
3. Run `build_references.py` and check the drawn joints with `compare_pose.py`;
   add photos with wrong joints to its EXCLUDE list and run it again.

## Streamlit Community Cloud

Choose Python 3.12 in the app's advanced settings. `requirements.txt` installs
the Python packages, and `packages.txt` the system libraries that OpenCV and
MediaPipe need on Linux.
