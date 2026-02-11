"""spectral-miku -- Interactive spectral analysis toolkit.

Built for analyzing vocals, especially Vocaloid and human singing.
"""

from __future__ import annotations

__version__ = "0.2.0"

from .audio_loader import AudioLoader, load_audio
from .spectral import SpectralAnalyzer, compute_spectrogram
from .constants import DEFAULT_FREQ_LIMIT, DEFAULT_HOP_LENGTH, DEFAULT_N_FFT

__all__ = [
    "AudioLoader",
    "load_audio",
    "SpectralAnalyzer",
    "compute_spectrogram",
    "DEFAULT_FREQ_LIMIT",
    "DEFAULT_HOP_LENGTH",
    "DEFAULT_N_FFT",
]
