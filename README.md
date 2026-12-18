# CIFAR-10 Image Classifier

A small neural network that recognises ten kinds of object, with an app to try it on your own photos and see where it goes wrong.

**87.6% correct on the 10,000 CIFAR-10 test images**, up from about 45% validation accuracy in my first version in 2023.

![Which classes the model confuses](docs/mistakes.png)

## What made the difference

- **Residual connections and batch normalisation**, which make a deeper network easier to train.
- **Varied training images**: random shifts, mirroring and erased patches. The first version memorised its training images (81% there, 45% on new ones). This one finished at 89% and 88%.
- **A learning rate that rises, then falls** during training.

The network has 1.6 million parameters and trains in about 35 minutes on a 2-core CPU.

## Where it goes wrong

Cats are hardest, at 72% correct, and 12.5% of them are called dogs. Cars are easiest, at 96%.

## Run the app

Needs Python 3.12 or newer. The trained model is included.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m pytest`.

## Train it yourself

Use a separate virtual environment:

```bash
pip install -r requirements-train.txt
python train.py
```

This downloads CIFAR-10, holds back 5,000 training images for validation, and scores the test images once at the end. The published model was trained on a [JPEG copy of CIFAR-10](https://github.com/YoongiKim/CIFAR-10-images), so your result may differ slightly.

## Limitations

- Photos are shrunk to 32 x 32 pixels, so small or off-centre objects are easily missed.
- It only knows ten classes, and will pick one of them for a photo of anything else.

Dataset: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), Alex Krizhevsky, 2009.
