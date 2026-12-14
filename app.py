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
    drawn, joints, _ = find_joints(pose_detector(), photo, back_pose=back_pose, draw_legs=False)
    result = {"label": label, "confidence": confidence, "drawn": drawn, "tips": [], "message": None,
              "angles": {}, "reference": {}, "overlay": None}
    if joints is None:
        result["message"] = "No person was found in this photo. Try a photo where your whole upper body is clearly visible."
    elif reference is None:
        result["message"] = "Feedback for this pose is not available yet."
    else:
        mine, _ = measure(joints)
        result["tips"] = [tip(name, mine.get(name), reference["angles"][name]) for name in NAMES]
        result["angles"] = mine                      # my measured angles, for the numbers on the cards
        result["reference"] = reference["angles"]    # the reference values of this pose
        result["overlay"] = colour_joints(drawn, joints, result["tips"])
    return result


# ---------------------------------------------------------------------------
# The look of the page. Only display: the analysis above is unchanged.
# ---------------------------------------------------------------------------

# The name of each body part on its result card, in the order of NAMES.
BODY_PARTS = {
    "left elbow": "Left elbow",
    "right elbow": "Right elbow",
    "left shoulder": "Left arm",
    "right shoulder": "Right arm",
    "shoulder tilt": "Shoulder line",
}
UNSURE = " (not sure about this one)"

PHOTO_TIPS = """
- **Whole upper body in the frame**, from your head to below your hips.
- **Nobody else** in the picture.
- **Stand straight**, with your back to the camera for back poses.
- **Camera at chest height**, about 2 to 3 metres away.
- **Hold the phone straight**, not tilted.
- **Good light**, without a bright window behind you.
"""

# The messages of analyse(), as short friendly lines.
FRIENDLY = {
    "No person was found": "We couldn't find you in this photo. Try one with your whole upper body in view.",
    "Feedback for this pose": "Feedback for this pose is coming soon. Choose another pose to try it now.",
}


def friendly(message):
    for start, text in FRIENDLY.items():
        if message.startswith(start):
            return text
    return message


def status(line):
    """("good" | "improve" | "unsure" | "unknown", text) for one tip line from feedback.tip()."""
    if "could not be checked" in line:
        return "unknown", line
    if line.endswith(UNSURE):
        return "unsure", line[: -len(UNSURE)]
    if line.endswith("looks good."):
        return "good", line
    return "improve", line


# Colours of the joints picture, in BGR (OpenCV's order): the card colours.
OVERLAY_COLOURS = {
    "good": (80, 200, 80),        # green
    "improve": (0, 140, 255),     # orange
    "unsure": (170, 170, 170),    # grey
    "unknown": (170, 170, 170),   # grey
}
OVERLAY_LEGEND = "Green = good · Orange = improve · Grey = not sure / could not check"


def colour_joints(drawn, joints, tips):
    """A copy of the joints picture with the checked body parts in their card colour.

    Rings around the elbows (elbow cards), the upper arms (arm position cards)
    and the line between the shoulders (shoulder line card). The colour comes
    from status() of each tip, so it always matches the cards.
    """
    image = drawn.copy()
    height, width = image.shape[:2]
    thick = max(4, round(min(width, height) / 90))
    radius = max(14, round(min(width, height) / 22))
    colour = {name: OVERLAY_COLOURS[status(line)[0]] for name, line in zip(NAMES, tips)}

    def point(joint):
        x, y, _ = joints[joint]
        return round(x), round(y)

    cv2.line(image, point("LEFT_SHOULDER"), point("RIGHT_SHOULDER"), colour["shoulder tilt"], thick)
    for side in ("LEFT", "RIGHT"):
        name = side.lower()
        cv2.line(image, point(f"{side}_SHOULDER"), point(f"{side}_ELBOW"), colour[f"{name} shoulder"], thick)
        cv2.circle(image, point(f"{side}_ELBOW"), radius, colour[f"{name} elbow"], thick)
    return image


def careful(text):
    """The tip of a not-sure card, worded carefully: "Maybe bend your left elbow a bit more."."""
    return "Maybe " + text[0].lower() + text[1:]


BADGES = {
    "good": ("Good", ":material/check_circle:", "green"),
    "improve": ("Improve", ":material/trending_up:", "orange"),
    "unsure": ("Not sure", ":material/help:", "gray"),
    "unknown": ("Could not check", ":material/visibility_off:", "gray"),
}


def pose_label(pose):
    """The pose's name in the menu, with "(coming soon)" when it has no feedback yet."""
    return pose if pose in ranges() else f"{pose} (coming soon)"


# The classifier's guess is shown as a gentle check when it is at least this
# sure about a different pose than the one chosen. It never blocks the feedback.
CHECK_CONFIDENCE = 0.70


def pose_check(result, pose):
    """The "did you pick the right pose?" line, or None.

    Only for poses the classifier knows (its labels, like back_double_biceps),
    and only when it is at least CHECK_CONFIDENCE sure about another one.
    """
    chosen = pose.replace(" ", "_")
    if chosen not in LABELS or result["label"] == chosen or result["confidence"] < CHECK_CONFIDENCE:
        return None
    return (f"The classifier thinks this looks more like {result['label'].replace('_', ' ')}. "
            "Did you pick the right pose?")


# Width of the photos in pixels: small enough that a portrait photo fits about
# one phone screen, and the same on a laptop.
PHOTO_WIDTH = 300


# With this many body parts that could not be checked, the summary asks for a
# clearer photo instead of saying "Looks good!" or "N things to improve".
TOO_MANY_UNKNOWN = 3


def summary(statuses):
    """(kind, line) for the summary above the cards.

    kind is "unclear" when too many parts could not be checked, "improve" when
    there is something to improve, or "good". The line counts the five statuses.
    """
    count = {k: sum(kind == k for kind, _ in statuses) for k in ("good", "improve", "unsure", "unknown")}
    if count["unknown"] >= TOO_MANY_UNKNOWN:
        checked = len(statuses) - count["unknown"]
        return "unclear", (f"We could only check {checked} of {len(statuses)} body parts. "
                           "Try a clearer photo: whole upper body in view, nothing in front of you.")
    if count["improve"]:
        kind, line = "improve", f"{count['improve']} thing{'s' * (count['improve'] != 1)} to improve"
    else:
        kind, line = "good", "Looks good!"
    if count["unsure"]:
        line += f" · {count['unsure']} not sure"
    if count["unknown"]:
        line += f" · {count['unknown']} could not be checked"
    return kind, line


def show_photos(result, photo_bytes):
    """The joints picture, with the original photo in a second tab."""
    if result["drawn"] is not None:
        joints_tab, photo_tab = st.tabs(["Your pose", "Original photo"])
        picture = result["overlay"] if result.get("overlay") is not None else result["drawn"]
        joints_tab.image(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), width=PHOTO_WIDTH)
        if result.get("overlay") is not None:
            joints_tab.caption(OVERLAY_LEGEND)
        photo_tab.image(photo_bytes, width=PHOTO_WIDTH)
    else:
        st.image(photo_bytes, width=PHOTO_WIDTH)


def angle_numbers(name, kind, result):
    """The small caption under a card: my angle and the reference range, or None."""
    mine = result["angles"].get(name)
    refs = result["reference"].get(name)
    if kind == "unknown" or mine is None or not refs:
        return None
    photos = f"{len(refs)} photo{'s' * (len(refs) != 1)}"
    return f"Your angle: {mine:.0f}° · reference range: {min(refs):.0f}° to {max(refs):.0f}° ({photos})"


def show_result(result, photo_bytes, pose):
    """The result: pose check, summary, the photos, one compact card per body part, and the extras."""
    check = pose_check(result, pose)
    if check:
        st.info(check, icon=":material/help:")
    if result["message"]:
        st.warning(friendly(result["message"]), icon=":material/info:")
        show_photos(result, photo_bytes)
    else:
        statuses = [status(line) for line in result["tips"]]
        kind, line = summary(statuses)
        if kind == "good":
            st.success(line, icon=":material/check_circle:")
        elif kind == "improve":
            st.warning(line, icon=":material/trending_up:")
        else:
            st.warning(line, icon=":material/visibility_off:")
        show_photos(result, photo_bytes)
        for name, (kind, text) in zip(NAMES, statuses):
            label, icon, colour = BADGES[kind]
            with st.container(border=True, gap="small"):
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    st.markdown(f"**{BODY_PARTS[name]}**")
                    st.badge(label, icon=icon, color=colour)
                st.write(careful(text) if kind == "unsure" else text)
                numbers = angle_numbers(name, kind, result)
                if numbers:
                    st.caption(numbers)

    with st.expander("What my Assignment 1 classifier thinks"):
        st.write(f"The classifier thinks: {result['label'].replace('_', ' ')} ({result['confidence']:.0%}).")
        if pose == "rear relaxed":
            st.caption("It does not know rear relaxed yet.")
    with st.expander("About the accuracy"):
        st.write("The numbers on the cards are joint angles measured in the flat 2D photo. "
                 "Each one is compared with the range of the reference photos of that pose, "
                 "lowest to highest, with a tolerance of 5 degrees.")
        st.write(FLAT_PHOTO_WARNING)


def page():
    st.set_page_config(page_title="Posing Coach", page_icon=":material/fitness_center:", layout="centered")
    st.title("Posing Coach")
    st.write("Photograph your pose and get clear feedback on what to change.")

    if MODEL.exists():
        model_file()
    else:
        with st.spinner("Getting ready: downloading the pose model (about 30 MB), only the first time..."):
            model_file()

    pose = st.selectbox("Your pose", list(POSES), format_func=pose_label)
    if pose not in ranges():
        st.info(friendly("Feedback for this pose"), icon=":material/schedule:")
        return

    with st.expander("How to take a good photo"):
        st.markdown(PHOTO_TIPS)
    upload = st.file_uploader("Take or upload a photo", type=["png", "jpg", "jpeg"])
    st.caption("Your photo is only used for this analysis and is not saved.")
    if upload is None:
        return

    # MediaPipe reads a file, so keep the upload in a temporary file while analysing it.
    with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix) as f:
        f.write(upload.getvalue())
        f.flush()
        with st.spinner("Looking at your pose..."):
            result = analyse(f.name, pose)
    show_result(result, upload.getvalue(), pose)


if __name__ == "__main__":
    page()
