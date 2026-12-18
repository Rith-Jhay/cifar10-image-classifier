"""Streamlit app: classify a photo, and see where the model goes wrong."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from classifier import CLASSES, MODEL, Classifier, prepare

METRICS = json.loads((MODEL.parent / "metrics.json").read_text())
UNSURE = 0.5

st.set_page_config(page_title="CIFAR-10 Image Classifier", page_icon=":material/image_search:")
st.title("What's in the picture?")
st.write(f"This model knows ten things: {', '.join(CLASSES[:-1])} and {CLASSES[-1]}. "
         f"It got {METRICS['test_accuracy']:.1%} right on 10,000 test images it had never seen.")


@st.cache_resource
def load_classifier():
    return Classifier()


try_tab, mistakes_tab = st.tabs(["Try a photo", "Where it goes wrong"])

with try_tab:
    upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"])
    if upload:
        try:
            image = Image.open(upload)
            small = prepare(image)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            st.error("This file couldn't be opened as a picture. Try a JPG or PNG.")
            st.stop()
        results = load_classifier()(image)
        name, probability = results[0]
        left, right = st.columns(2, gap="large")
        left.image(image, caption="Your photo")
        left.image(small.resize((192, 192), Image.Resampling.NEAREST), caption="What the model sees: 32 x 32 pixels")
        with right:
            if probability < UNSURE:
                st.subheader(f"Not sure, perhaps {name}")
                st.write("It may be something outside the ten classes.")
            else:
                st.subheader(name.capitalize())
            for label, p in results[:4]:
                st.progress(p, text=f"{label.capitalize()}, {p:.0%}")
        st.caption("The model always picks from its ten classes, so a photo of anything else gets a wrong answer, "
                   "sometimes a confident one.")

with mistakes_tab:
    confusion = pd.DataFrame(METRICS["confusion"], index=CLASSES, columns=CLASSES)
    correct = pd.Series({c: confusion.loc[c, c] / confusion.loc[c].sum() for c in CLASSES})
    worst = correct.idxmin()
    mixed = confusion.loc[worst].drop(worst).idxmax()
    st.subheader(f"It finds {worst}s hardest, and most often calls them {mixed}s")
    st.write("Each row is 1,000 test images of one thing. Read across to see what the model called them.")
    st.dataframe(confusion.style.map(lambda v: f"background: rgba(0,95,115,{min(v / 250, 0.3):.2f})" if v >= 20 else ""),
                 width="stretch")
    st.bar_chart((correct.sort_values() * 100).rename("Correct (%)"), horizontal=True, color="#005F73", sort=False,
                 x_label="Correct (%)")
