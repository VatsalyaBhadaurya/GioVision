"""GeoVision Streamlit application.

Run:
    streamlit run app.py

Two modes:
  - Test a location (live): type a place or lat/lon, fetch real Esri satellite
    imagery, and segment it. Imagery is georeferenced, so areas are in m^2.
  - Upload image: run segmentation on your own satellite/aerial image.

Checkpoints are auto-discovered under runs/.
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


@st.cache_data(show_spinner=False)
def fetch_imagery(lat, lon, place, zoom, size):
    from src.geospatial.basemap import fetch_location_image

    return fetch_location_image(lat=lat, lon=lon, place=place, zoom=zoom, size=size)


def find_checkpoints():
    runs = Path("runs")
    if not runs.exists():
        return []
    return sorted(str(p) for p in runs.glob("**/checkpoints/*.pt"))


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def render_results(image, pred, taxonomy, alpha, meta=None):
    """Shared results panel for both upload and location modes."""
    mask_rgb = taxonomy.colorize(pred)
    overlay = blend_overlay(image, pred, taxonomy, alpha=alpha)
    props = class_proportions(pred, taxonomy)

    c1, c2, c3 = st.columns(3)
    c1.image(image, caption="Imagery", use_container_width=True)
    c2.image(mask_rgb, caption="Segmentation", use_container_width=True)
    c3.image(overlay, caption="Overlay", use_container_width=True)

    st.subheader("Class-wise coverage")
    nonzero = {k: v for k, v in sorted(props.items(), key=lambda kv: -kv[1]) if v > 0}

    if meta is not None and meta.get("gsd_m"):
        # Georeferenced imagery -> report real areas.
        px_area = meta["gsd_m"] ** 2
        valid = pred[(pred >= 0) & (pred < taxonomy.num_classes)]
        counts = np.bincount(valid, minlength=taxonomy.num_classes)
        rows = [
            {"class": nm, "coverage %": round(props[nm] * 100, 1),
             "area (m²)": int(counts[i] * px_area)}
            for i, nm in enumerate(taxonomy.names) if counts[i] > 0
        ]
        left, right = st.columns([2, 3])
        left.dataframe(rows, hide_index=True, use_container_width=True)
        right.bar_chart(nonzero)
    else:
        st.bar_chart(nonzero)

    st.subheader("Downloads")
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Mask (PNG)", _png_bytes(mask_rgb), "geovision_mask.png", "image/png")
    d2.download_button("⬇️ Overlay (PNG)", _png_bytes(overlay), "geovision_overlay.png", "image/png")
    d3.download_button("⬇️ Proportions (JSON)", json.dumps(props, indent=2),
                       "geovision_proportions.json", "application/json")
    return mask_rgb, overlay


def location_tab(predictor_path, taxonomy, alpha, tile_size, overlap):
    st.markdown("Type a place **or** lat/lon, fetch live satellite imagery, and segment it.")
    mode = st.radio("Locate by", ["Place name", "Lat / Lon"], horizontal=True)
    col = st.columns(3)
    lat = lon = place = None
    if mode == "Place name":
        place = col[0].text_input("Place", "Changzhou, China")
    else:
        lat = col[0].number_input("Latitude", -85.0, 85.0, 31.8123, format="%.5f")
        lon = col[1].number_input("Longitude", -180.0, 180.0, 119.9692, format="%.5f")
    zoom = col[2].slider("Zoom (18≈0.6 m/px, 19≈0.3 m/px)", 15, 20, 18)

    st.caption("Tip: the baseline was trained on LoveDA (Nanjing / Changzhou / Wuhan, China). "
               "Locations there are in-domain and segment best.")

    if st.button("🛰️ Fetch & segment", type="primary", key="loc_btn"):
        if not predictor_path or not Path(predictor_path).exists():
            st.warning("Select a valid checkpoint in the sidebar first.")
            return
        try:
            with st.spinner("Fetching satellite imagery..."):
                image, meta = fetch_imagery(lat, lon, place, int(zoom), 1024)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not fetch imagery: {e}")
            return
        la, lo = meta["center"]
        st.success(f"Imagery @ ({la:.5f}, {lo:.5f}) · zoom {meta['zoom']} · ~{meta['gsd_m']:.2f} m/px")
        with st.spinner("Running segmentation..."):
            predictor = load_predictor(predictor_path)
            pred = predictor.predict(image, tile_size=int(tile_size), overlap=overlap)
        render_results(image, pred, taxonomy, alpha, meta=meta)
        st.caption(meta["attribution"] + "  ·  Imagery is georeferenced (EPSG:3857); areas are approximate.")


def upload_tab(predictor_path, taxonomy, alpha, tile, tile_size, overlap):
    uploaded = st.file_uploader("Upload a satellite / aerial image",
                                type=["png", "jpg", "jpeg", "tif", "tiff"])
    if uploaded is None:
        st.info("Upload an image to begin.")
        return
    if not predictor_path or not Path(predictor_path).exists():
        st.warning("Select a valid checkpoint in the sidebar first.")
        return
    image = np.array(Image.open(uploaded).convert("RGB"))
    if st.button("Run segmentation", type="primary", key="up_btn"):
        with st.spinner("Running inference..."):
            predictor = load_predictor(predictor_path)
            pred = predictor.predict(image, tile_size=int(tile_size) if tile else None, overlap=overlap)
        render_results(image, pred, taxonomy, alpha, meta=None)
        st.caption("Uploaded images carry no geospatial metadata, so this mask has no coordinates. "
                   "Use the location tab or `predict.py --geotiff` for georeferenced output.")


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
        st.header("Inference")
        tile = st.checkbox("Tiled inference (upload mode)", value=True)
        tile_size = st.number_input("Tile size", 256, 1536, 512, step=128)
        overlap = st.slider("Tile overlap", 0.0, 0.5, 0.25, 0.05)
        alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)

        st.header("Legend")
        for c in taxonomy.classes:
            st.markdown(
                f"<span style='display:inline-block;width:14px;height:14px;"
                f"background:rgb{c.color};margin-right:8px;border:1px solid #333'></span>{c.name}",
                unsafe_allow_html=True,
            )

    tab_loc, tab_up = st.tabs(["📍 Test a location (live)", "📤 Upload image"])
    with tab_loc:
        location_tab(ckpt_path, taxonomy, alpha, tile_size, overlap)
    with tab_up:
        upload_tab(ckpt_path, taxonomy, alpha, tile, tile_size, overlap)


if __name__ == "__main__":
    main()
