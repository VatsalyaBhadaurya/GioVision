"""GeoVision Streamlit application.

Run:
    streamlit run app.py

Upload a satellite/aerial image, pick a trained checkpoint, run segmentation,
and inspect/download the result. Checkpoints are discovered under runs/.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from src.common import get_device
from src.inference.predictor import Predictor
from src.taxonomy import Taxonomy
from src.visualization.overlay import blend_overlay, class_proportions

st.set_page_config(page_title="GeoVision", page_icon="🛰️", layout="wide")

CLASSES_CONFIG = "configs/classes.yaml"


@st.cache_resource(show_spinner=False)
def load_predictor(ckpt_path: str):
    return Predictor.from_checkpoint(ckpt_path, device=get_device())


@st.cache_resource(show_spinner=False)
def load_taxonomy(path: str):
    return Taxonomy.from_yaml(path)


def find_checkpoints():
    runs = Path("runs")
    if not runs.exists():
        return []
    return sorted(str(p) for p in runs.glob("**/checkpoints/*.pt"))


def main():
    st.title("🛰️ GeoVision — Geospatial Semantic Segmentation")
    taxonomy = load_taxonomy(CLASSES_CONFIG)

    with st.sidebar:
        st.header("Model")
        ckpts = find_checkpoints()
        if ckpts:
            ckpt_path = st.selectbox("Checkpoint", ckpts)
        else:
            ckpt_path = st.text_input("Checkpoint path (none found under runs/)", "")
        tile = st.checkbox("Tiled inference (large images)", value=False)
        tile_size = st.number_input("Tile size", 256, 1536, 512, step=128) if tile else None
        overlap = st.slider("Tile overlap", 0.0, 0.5, 0.25, 0.05) if tile else 0.25
        alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)

        st.header("Legend")
        for c in taxonomy.classes:
            st.markdown(
                f"<span style='display:inline-block;width:14px;height:14px;"
                f"background:rgb{c.color};margin-right:8px;border:1px solid #333'></span>{c.name}",
                unsafe_allow_html=True,
            )

    uploaded = st.file_uploader("Upload a satellite / aerial image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    if uploaded is None:
        st.info("Upload an image and select a trained checkpoint to begin.")
        return
    if not ckpt_path or not Path(ckpt_path).exists():
        st.warning("Select a valid checkpoint. Train one with `python train.py` first.")
        return

    image = np.array(Image.open(uploaded).convert("RGB"))

    if st.button("Run segmentation", type="primary"):
        with st.spinner("Running inference..."):
            predictor = load_predictor(ckpt_path)
            pred = predictor.predict(
                image, tile_size=int(tile_size) if tile_size else None, overlap=overlap
            )
            mask_rgb = taxonomy.colorize(pred)
            overlay = blend_overlay(image, pred, taxonomy, alpha=alpha)
            props = class_proportions(pred, taxonomy)

        c1, c2, c3 = st.columns(3)
        c1.image(image, caption="Original", use_container_width=True)
        c2.image(mask_rgb, caption="Segmentation", use_container_width=True)
        c3.image(overlay, caption="Overlay", use_container_width=True)

        st.subheader("Class-wise pixel proportions")
        nonzero = {k: v for k, v in sorted(props.items(), key=lambda kv: -kv[1]) if v > 0}
        st.bar_chart(nonzero)

        st.subheader("Downloads")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Segmentation mask (PNG)", _png_bytes(mask_rgb), "geovision_mask.png", "image/png")
        d2.download_button("⬇️ Overlay (PNG)", _png_bytes(overlay), "geovision_overlay.png", "image/png")
        st.download_button(
            "⬇️ Class proportions (JSON)",
            json.dumps(props, indent=2),
            "geovision_proportions.json",
            "application/json",
        )
        st.caption(
            "Note: uploaded images lose any geospatial metadata on upload, so this mask "
            "has no geographic coordinates. Use `predict.py --geotiff` on a source GeoTIFF for georeferenced output."
        )


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    main()
