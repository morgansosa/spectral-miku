"""Default constants for spectral analysis."""

from __future__ import annotations

# FFT parameters
DEFAULT_N_FFT: int = 2048
DEFAULT_HOP_LENGTH: int = 512

# Higher resolution FFT for dual-viewer comparisons
DEFAULT_COMPARE_N_FFT: int = 8192

# Display limits
DEFAULT_FREQ_LIMIT: float = 8000.0  # Hz -- typical vocal analysis ceiling

# Spectrogram display
DEFAULT_DB_RANGE: tuple[float, float] = (-80.0, 0.0)

# Playback
PLAYBACK_UPDATE_INTERVAL_MS: int = 16  # ~60 FPS
WAVEFORM_WINDOW_SECONDS: float = 0.5
