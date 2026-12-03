"""Model factory. Keeps architecture choice in config, not scattered in code."""
from __future__ import annotations

from typing import Mapping, Optional

import torch.nn as nn

AVAILABLE_ARCHS = (
    "unet",
    "unetplusplus",
    "attention_unet",
    "deeplabv3plus",
    "fpn",
    "pspnet",
    "segformer",
)


def build_model(model_cfg: Mapping, num_classes: int) -> nn.Module:
    """Construct a segmentation model from a config mapping.

    Expected keys: arch, encoder, encoder_weights, in_channels.
    """
    arch = str(model_cfg["arch"]).lower()
    encoder = str(model_cfg.get("encoder", "resnet34"))
    encoder_weights = model_cfg.get("encoder_weights", "imagenet")
    if encoder_weights in ("null", "none", None, False):
        encoder_weights = None
    in_channels = int(model_cfg.get("in_channels", 3))

    if arch not in AVAILABLE_ARCHS:
        raise ValueError(f"Unknown arch '{arch}'. Available: {AVAILABLE_ARCHS}")

    if arch == "segformer":
        from .segformer import SegFormerB0

        return SegFormerB0(
            num_classes=num_classes,
            pretrained=encoder_weights is not None,
            in_channels=in_channels,
        )

    import segmentation_models_pytorch as smp

    common = dict(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
    )

    if arch == "unet":
        return smp.Unet(**common)
    if arch == "attention_unet":
        # Attention via spatial/channel SCSE gates in the decoder.
        return smp.Unet(decoder_attention_type="scse", **common)
    if arch == "unetplusplus":
        return smp.UnetPlusPlus(**common)
    if arch == "deeplabv3plus":
        return smp.DeepLabV3Plus(**common)
    if arch == "fpn":
        return smp.FPN(**common)
    if arch == "pspnet":
        return smp.PSPNet(**common)

    raise ValueError(f"Unhandled arch '{arch}'.")  # pragma: no cover
