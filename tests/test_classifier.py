import json

import numpy as np
import pytest
from PIL import Image

from classifier import CLASSES, MODEL, Classifier, prepare


@pytest.fixture(scope="module")
def classifier():
    return Classifier()


@pytest.mark.parametrize("mode,size", [("RGB", (640, 480)), ("RGBA", (50, 300)), ("L", (32, 32)), ("P", (10, 10))])
def test_any_picture_becomes_32_by_32(mode, size):
    small = prepare(Image.new(mode, size))
    assert small.size == (32, 32) and small.mode == "RGB"


def test_probabilities_are_sorted_and_sum_to_one(classifier):
    pixels = np.random.default_rng(0).integers(0, 255, (80, 60, 3), np.uint8)
    results = classifier(Image.fromarray(pixels))
    odds = [p for _, p in results]
    assert {name for name, _ in results} == set(CLASSES)
    assert sum(odds) == pytest.approx(1, abs=1e-5) and odds == sorted(odds, reverse=True)


def test_published_accuracy_matches_the_confusion_table():
    metrics = json.loads((MODEL.parent / "metrics.json").read_text())
    table = np.array(metrics["confusion"])
    assert metrics["classes"] == CLASSES and table.sum() == 10_000
    assert table.trace() / table.sum() == pytest.approx(metrics["test_accuracy"], abs=1e-6)
