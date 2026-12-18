"""Run the trained CIFAR-10 model. Needs only ONNX Runtime, not PyTorch."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL = Path(__file__).parent / "model" / "classifier.onnx"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], np.float32)


def prepare(image):
    """Crop to a centred square and shrink to the 32 x 32 pixels the model was trained on."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.fit(image, (32, 32), Image.Resampling.LANCZOS)


class Classifier:
    def __init__(self, path=MODEL):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def __call__(self, image):
        """Return [(class, probability)], most likely first."""
        pixels = (np.asarray(prepare(image), np.float32) / 255 - MEAN) / STD
        scores = self.session.run(None, {"image": pixels.transpose(2, 0, 1)[None]})[0][0]
        odds = np.exp(scores - scores.max())
        odds /= odds.sum()
        return [(CLASSES[i], float(odds[i])) for i in np.argsort(-odds)]
