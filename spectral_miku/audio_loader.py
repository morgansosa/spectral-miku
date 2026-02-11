"""Audio loading utilities.

Handles loading various audio formats and basic preprocessing.
"""

from __future__ import annotations

import librosa
import numpy as np
from pathlib import Path

__all__ = ["AudioLoader", "load_audio"]


class AudioLoader:
    """Load and preprocess audio files."""

    def __init__(self, filepath: str | Path, sr: int | None = None) -> None:
        """Initialize audio loader.

        Parameters
        ----------
        filepath : str or Path
            Path to audio file.
        sr : int, optional
            Target sample rate. If ``None``, uses the native sample rate.
        """
        self.filepath = Path(filepath)
        self.sr = sr
        self.audio: np.ndarray | None = None
        self.native_sr: int | None = None

        if not self.filepath.exists():
            raise FileNotFoundError(f"Audio file not found: {filepath}")

    def load(self) -> tuple[np.ndarray, int]:
        """Load the audio file.

        Returns
        -------
        audio : np.ndarray
            Audio time series.
        sr : int
            Sample rate.
        """
        print(f"Loading {self.filepath.name}...")
        self.audio, self.native_sr = librosa.load(
            str(self.filepath),
            sr=self.sr,
        )

        # Use native SR if none specified
        if self.sr is None:
            self.sr = self.native_sr

        duration = len(self.audio) / self.sr
        print(f"Loaded: {duration:.2f} seconds at {self.sr} Hz")

        return self.audio, self.sr

    def get_duration(self) -> float:
        """Get audio duration in seconds."""
        if self.audio is None:
            self.load()
        return len(self.audio) / self.sr

    def get_segment(
        self, start_time: float, end_time: float
    ) -> np.ndarray:
        """Extract a time segment from the audio.

        Parameters
        ----------
        start_time : float
            Start time in seconds.
        end_time : float
            End time in seconds.

        Returns
        -------
        segment : np.ndarray
            Audio segment.

        Raises
        ------
        ValueError
            If the time range is invalid.
        """
        if self.audio is None:
            self.load()

        duration = len(self.audio) / self.sr

        if start_time < 0:
            raise ValueError(f"start_time must be >= 0, got {start_time}")
        if end_time <= start_time:
            raise ValueError(
                f"end_time ({end_time}) must be greater than start_time ({start_time})"
            )
        if end_time > duration:
            raise ValueError(
                f"end_time ({end_time:.2f}s) exceeds audio duration ({duration:.2f}s)"
            )

        start_sample = int(start_time * self.sr)
        end_sample = int(end_time * self.sr)

        return self.audio[start_sample:end_sample]


def load_audio(
    filepath: str | Path, sr: int | None = None
) -> tuple[np.ndarray, int]:
    """Convenience function to load audio.

    Parameters
    ----------
    filepath : str or Path
        Path to audio file.
    sr : int, optional
        Target sample rate.

    Returns
    -------
    audio : np.ndarray
        Audio time series.
    sr : int
        Sample rate.
    """
    loader = AudioLoader(filepath, sr=sr)
    return loader.load()
