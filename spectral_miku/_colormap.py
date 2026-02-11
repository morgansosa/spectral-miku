"""Shared color map for PyQtGraph-based viewers."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg

# Magma-like color ramp used across all PyQtGraph viewers
_SPECTROGRAM_COLORS = [
    (0, 0, 0),
    (50, 0, 80),
    (100, 0, 130),
    (180, 20, 120),
    (240, 90, 40),
    (250, 160, 40),
    (245, 220, 170),
]


def get_spectrogram_colormap() -> pg.ColorMap:
    """Return the shared spectrogram color map."""
    return pg.ColorMap(
        pos=np.linspace(0, 1, len(_SPECTROGRAM_COLORS)),
        color=_SPECTROGRAM_COLORS,
    )
