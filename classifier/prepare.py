"""prepare_image from Assignment 1 (src/data.py), copied unchanged.

The classifier in model.onnx was trained on photos prepared exactly like this,
so the app prepares every photo the same way: shorter side to 256, the 224 x
224 square in the middle, values divided by 255 and normalised per channel.
"""

import numpy as np
from PIL import Image

RESIZE = 256                    # the shorter side is resized to this
CROP = 224                      # then the square in the middle is cut out
MEAN = (0.485, 0.456, 0.406)    # red, green, blue
STD = (0.229, 0.224, 0.225)     # red, green, blue


def prepare_image(image):
    """Turn one picture into the numbers ResNet18 expects.

    Argument
        image  a PIL.Image, in any mode and of any size

    Returns np.float32 of shape (3, CROP, CROP), that is (3, 224, 224)

    Do these six steps, in this order:
        1. Convert to RGB with image.convert("RGB"). Some of your files are
           grayscale, and some are PNGs with transparency.
        2. Resize so that the shorter side is RESIZE pixels and the picture
           keeps its shape, with bilinear interpolation. A 1000 x 500 photo
           becomes 512 x 256.
        3. Cut out the CROP x CROP square in the middle. Whatever sticks out
           on the long side is thrown away.
        4. Divide by 255, so that every value is between 0.0 and 1.0.
        5. For each channel c, subtract MEAN[c] and then divide by STD[c].
        6. Put the channels first: shape (3, 224, 224), not (224, 224, 3).
           Row 0 is red, row 1 is green, row 2 is blue.

    torchvision.transforms can do steps 2 to 6 for you (Resize, CenterCrop,
    ToTensor, Normalize). If you use it, check that the result matches this
    list, and return a numpy array, not a torch tensor.

    The web page does these same six steps in JavaScript. If your version is
    different, the self test badge at the top of your page turns red.
    """
    # 1. RGB, whatever the file was.
    image = image.convert("RGB")

    # 2. Shorter side to RESIZE, keeping the shape. torchvision rounds the
    #    longer side down, so do the same to get the same pixels.
    width, height = image.size
    if width <= height:
        size = (RESIZE, int(RESIZE * height / width))
    else:
        size = (int(RESIZE * width / height), RESIZE)
    image = image.resize(size, Image.BILINEAR)

    # 3. The CROP x CROP square in the middle.
    width, height = image.size
    left = int(round((width - CROP) / 2.0))
    top = int(round((height - CROP) / 2.0))
    image = image.crop((left, top, left + CROP, top + CROP))

    # 4. Values between 0.0 and 1.0.
    x = np.asarray(image, dtype=np.float32) / 255.0

    # 5. Each channel minus its mean, divided by its standard deviation.
    x = (x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)

    # 6. Channels first: (224, 224, 3) becomes (3, 224, 224).
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)
