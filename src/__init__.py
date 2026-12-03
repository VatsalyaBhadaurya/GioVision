"""GeoVision: geospatial semantic segmentation."""
import os as _os

# Silence Albumentations' network update check (noisy, and we pin versions).
_os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

__version__ = "0.1.0"
