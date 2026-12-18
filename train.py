"""Train the CIFAR-10 classifier and export it for the app.

    pip install -r requirements-train.txt
    python train.py                     # downloads CIFAR-10 with torchvision
    python train.py --images folder     # or use train/ and test/ image folders

The 50,000 training images are split 45,000 / 5,000 for training and validation.
The 10,000 test images are only used once, after training has finished.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
OUT = Path(__file__).parent / "model"


def conv(inputs, outputs, pool=False):
    layers = [nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU()]
    return nn.Sequential(*layers, *([nn.MaxPool2d(2)] if pool else []))


class Residual(nn.Module):
    """Two convolutions whose output is added back to their input."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(conv(channels, channels), conv(channels, channels))

    def forward(self, x):
        return x + self.body(x)


class SmallResNet(nn.Module):
    """A nine-layer residual network for 32 x 32 images."""

    def __init__(self, width=32, classes=10):
        super().__init__()
        self.features = nn.Sequential(
            conv(3, width), conv(width, width * 2, pool=True), Residual(width * 2),
            conv(width * 2, width * 4, pool=True),
            conv(width * 4, width * 8, pool=True), Residual(width * 8),
            nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Dropout(0.2))
        self.classifier = nn.Linear(width * 8, classes)

    def forward(self, x):
        # Scaling keeps the first predictions small, so training starts smoothly.
        return self.classifier(self.features(x)) * 0.125


def load(train, images):
    if images:
        data = datasets.ImageFolder(Path(images) / ("train" if train else "test"))
        assert data.classes == CLASSES, f"Expected class folders {CLASSES}"
    else:
        data = datasets.CIFAR10("data", train=train, download=True)
    pixels = np.stack([np.asarray(image.convert("RGB")) for image, _ in data])
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255
    x = (x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
    return x, torch.tensor([label for _, label in data])


def augment(x):
    """Random shift of up to four pixels, random mirror, and one erased patch per image."""
    n = len(x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy, dx = torch.randint(0, 9, (2, n, 1, 1))
    rows = dy + torch.arange(32).view(1, 32, 1)
    cols = dx + torch.arange(32).view(1, 1, 32)
    cols = torch.where(torch.rand(n, 1, 1) < 0.5, cols, cols.flip(2))
    out = padded[torch.arange(n).view(n, 1, 1), :, rows, cols].permute(0, 3, 1, 2).clone()
    for i, (top, left) in enumerate(torch.randint(0, 25, (n, 2)).tolist()):
        out[i, :, top:top + 8, left:left + 8] = 0
    return out


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    return torch.cat([model(b.to(device)).softmax(1).cpu() for b in x.split(500)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", help="folder with train/ and test/ subfolders, one folder per class")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    x, y = load(True, args.images)
    order = torch.randperm(len(x))
    val, tr = order[:5000], order[5000:]
    model = SmallResNet().to(device).to(memory_format=torch.channels_last)
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    steps = args.epochs * (len(tr) // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=0.3, total_steps=steps, pct_start=0.25)
    history = []
    for epoch in range(1, args.epochs + 1):
        started, total, correct = time.time(), 0.0, 0
        model.train()
        shuffled = tr[torch.randperm(len(tr))]
        for batch in shuffled.split(args.batch)[: len(tr) // args.batch]:
            xb = augment(x[batch]).to(device).to(memory_format=torch.channels_last)
            yb = y[batch].to(device)
            scores = model(xb)
            loss = F.cross_entropy(scores, yb, label_smoothing=0.1)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(yb)
            correct += (scores.argmax(1) == yb).sum().item()
        seen = len(tr) // args.batch * args.batch
        accuracy = (predict(model, x[val], device).argmax(1) == y[val]).float().mean().item()
        history.append({"epoch": epoch, "loss": total / seen, "train_accuracy": correct / seen,
                        "validation_accuracy": accuracy})
        print(f"epoch {epoch:2d}  loss {total / seen:.3f}  train {correct / seen:.3f}  "
              f"validation {accuracy:.3f}  {time.time() - started:.0f}s", flush=True)

    x_test, y_test = load(False, args.images)
    guess = predict(model, x_test, device).argmax(1)
    confusion = torch.zeros(10, 10, dtype=torch.int64)
    for truth, g in zip(y_test.tolist(), guess.tolist()):
        confusion[truth, g] += 1
    test_accuracy = (guess == y_test).float().mean().item()
    print(f"test accuracy {test_accuracy:.4f}")

    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps({
        "test_accuracy": test_accuracy, "parameters": sum(p.numel() for p in model.parameters()),
        "classes": CLASSES, "confusion": confusion.tolist(), "history": history}, indent=1))
    torch.save(model.state_dict(), "checkpoint.pt")
    export(model.cpu().to(memory_format=torch.contiguous_format))


def export(model):
    model.eval()
    torch.onnx.export(model, (torch.zeros(1, 3, 32, 32),), str(OUT / "classifier.onnx"), input_names=["image"],
                      output_names=["scores"], dynamic_axes={"image": {0: "n"}, "scores": {0: "n"}}, dynamo=False)


if __name__ == "__main__":
    main()
