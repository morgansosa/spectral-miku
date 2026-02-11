"""Spectral analysis utilities.

FFT, STFT, and spectrogram calculations.
"""

from __future__ import annotations

import librosa
import numpy as np

from .constants import DEFAULT_HOP_LENGTH, DEFAULT_N_FFT

__all__ = ["SpectralAnalyzer", "compute_spectrogram"]


class SpectralAnalyzer:
    """Compute various spectral representations of audio."""

    def __init__(
        self,
        audio: np.ndarray,
        sr: int,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
    ) -> None:
        """Initialize spectral analyzer.

        Parameters
        ----------
        audio : np.ndarray
            Audio time series.
        sr : int
            Sample rate.
        n_fft : int
            FFT window size.
        hop_length : int
            Number of samples between successive frames.
        """
        self.audio = audio
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length

        # Cached computations
        self._stft: np.ndarray | None = None
        self._spectrogram: np.ndarray | None = None
        self._spectrogram_db: np.ndarray | None = None

    def compute_stft(self) -> np.ndarray:
        """Compute Short-Time Fourier Transform.

        Returns
        -------
        stft : np.ndarray (complex)
            STFT matrix.
        """
        if self._stft is None:
            self._stft = librosa.stft(
                self.audio,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
        return self._stft

    def compute_spectrogram(self, db_scale: bool = True) -> np.ndarray:
        """Compute magnitude spectrogram.

        Parameters
        ----------
        db_scale : bool
            If True, convert to dB scale.

        Returns
        -------
        spectrogram : np.ndarray
            Magnitude spectrogram (in dB if *db_scale* is True).
        """
        if db_scale and self._spectrogram_db is not None:
            return self._spectrogram_db
        elif not db_scale and self._spectrogram is not None:
            return self._spectrogram

        stft = self.compute_stft()
        mag = np.abs(stft)

        if db_scale:
            self._spectrogram_db = librosa.amplitude_to_db(mag, ref=np.max)
            return self._spectrogram_db
        else:
            self._spectrogram = mag
            return self._spectrogram

    def compute_fft_at_time(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute FFT at a specific time point.

        Parameters
        ----------
        time : float
            Time in seconds.

        Returns
        -------
        frequencies : np.ndarray
            Frequency bins (Hz).
        magnitudes : np.ndarray
            Magnitude at each frequency (dB).
        """
        # Get the time frame index
        frame_idx = librosa.time_to_frames(
            time,
            sr=self.sr,
            hop_length=self.hop_length,
        )

        # Get STFT column for this frame
        stft = self.compute_stft()

        # Handle edge cases
        if frame_idx >= stft.shape[1]:
            frame_idx = stft.shape[1] - 1

        # Get magnitude spectrum for this frame
        magnitude = np.abs(stft[:, frame_idx])
        magnitude_db = librosa.amplitude_to_db(magnitude, ref=np.max)

        # Get frequency bins
        frequencies = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)

        return frequencies, magnitude_db

    def get_time_axis(self) -> np.ndarray:
        """Get time axis for spectrogram.

        Returns
        -------
        times : np.ndarray
            Time values in seconds.
        """
        n_frames = self.compute_stft().shape[1]
        return librosa.frames_to_time(
            np.arange(n_frames),
            sr=self.sr,
            hop_length=self.hop_length,
        )

    def get_freq_axis(self) -> np.ndarray:
        """Get frequency axis for spectrogram.

        Returns
        -------
        frequencies : np.ndarray
            Frequency values in Hz.
        """
        return librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)


def compute_spectrogram(
    audio: np.ndarray,
    sr: int,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    db_scale: bool = True,
) -> np.ndarray:
    """Convenience function to compute spectrogram.

    Parameters
    ----------
    audio : np.ndarray
        Audio time series.
    sr : int
        Sample rate.
    n_fft : int
        FFT window size.
    hop_length : int
        Hop length for STFT.
    db_scale : bool
        Convert to dB scale.

    Returns
    -------
    spectrogram : np.ndarray
        Magnitude spectrogram.
    """
    analyzer = SpectralAnalyzer(audio, sr, n_fft=n_fft, hop_length=hop_length)
    return analyzer.compute_spectrogram(db_scale=db_scale)
