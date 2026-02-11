"""Interactive visualization components (matplotlib backend).

Main spectrogram display with clickable trace, FFT subplot, and zoom/pan controls.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import librosa.display

from .constants import DEFAULT_FREQ_LIMIT, DEFAULT_HOP_LENGTH, DEFAULT_N_FFT
from .spectral import SpectralAnalyzer

__all__ = ["InteractiveSpectrogramViewer", "view_audio_interactive"]


class InteractiveSpectrogramViewer:
    """Interactive spectrogram viewer with FFT trace, waveform display, and zoom controls."""

    def __init__(
        self,
        audio: np.ndarray,
        sr: int,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
    ) -> None:
        """Initialize the interactive viewer.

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
        """
        self.audio = audio
        self.sr = sr
        self.analyzer = SpectralAnalyzer(audio, sr, n_fft=n_fft, hop_length=hop_length)

        # Compute spectral data
        self.spectrogram = self.analyzer.compute_spectrogram(db_scale=True)
        self.times = self.analyzer.get_time_axis()
        self.freqs = self.analyzer.get_freq_axis()

        # Current trace position
        self.current_time = 0.0

        # Zoom/pan state
        self.time_limits = [0, self.times[-1]]
        self.freq_limits = [0, DEFAULT_FREQ_LIMIT]
        self.max_freq = self.freqs[-1]

        # For panning
        self.pan_start: tuple[float, float] | None = None

        # Set up the figure
        self._setup_figure()

    def _setup_figure(self) -> None:
        """Set up the matplotlib figure with all subplots."""
        # Create figure with custom layout
        self.fig = plt.figure(figsize=(14, 10))

        # Create grid for subplots
        gs = self.fig.add_gridspec(3, 1, height_ratios=[3, 1, 1], hspace=0.3)

        # Main spectrogram
        self.ax_spec = self.fig.add_subplot(gs[0])
        self.ax_spec.set_title(
            "Spectrogram (click to analyze | scroll to zoom | right-click drag to pan)",
            fontsize=12,
            fontweight="bold",
        )

        # FFT at trace position
        self.ax_fft = self.fig.add_subplot(gs[1])
        self.ax_fft.set_title("Frequency Spectrum at Trace", fontsize=10)
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.set_ylabel("Magnitude (dB)")

        # Waveform view
        self.ax_wave = self.fig.add_subplot(gs[2])
        self.ax_wave.set_title("Waveform (zoomed to region)", fontsize=10)
        self.ax_wave.set_xlabel("Time (s)")
        self.ax_wave.set_ylabel("Amplitude")

        # Plot initial spectrogram
        self.img = librosa.display.specshow(
            self.spectrogram,
            sr=self.sr,
            hop_length=self.analyzer.hop_length,
            x_axis="time",
            y_axis="hz",
            ax=self.ax_spec,
            cmap="magma",
        )
        self._update_spec_limits()

        # Add colorbar
        self.fig.colorbar(self.img, ax=self.ax_spec, format="%+2.0f dB")

        # Initialize vertical trace line
        self.trace_line = self.ax_spec.axvline(
            x=self.current_time,
            color="cyan",
            linewidth=2,
            alpha=0.7,
            label="Analysis position",
        )

        # Initial FFT and waveform plots
        self._update_trace_plots()

        # Connect events
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        # Add legend with controls info
        self.ax_spec.legend(loc="upper right")

        # Add help text
        help_text = "Controls: Scroll=Zoom | Right-drag=Pan | R=Reset | H=Help"
        self.fig.text(
            0.5,
            0.01,
            help_text,
            ha="center",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    def _update_spec_limits(self) -> None:
        """Update the spectrogram view limits."""
        self.ax_spec.set_xlim(self.time_limits)
        self.ax_spec.set_ylim(self.freq_limits)

    def _on_click(self, event) -> None:
        """Handle click events."""
        if event.inaxes != self.ax_spec or event.xdata is None:
            return

        if event.button == 1:  # Left click -- set trace
            self.current_time = event.xdata
            self._update_trace()
        elif event.button == 3:  # Right click -- start pan
            self.pan_start = (event.xdata, event.ydata)

    def _on_release(self, event) -> None:
        """Handle button release."""
        if event.button == 3:  # Right click release -- end pan
            self.pan_start = None

    def _on_motion(self, event) -> None:
        """Handle mouse motion for panning."""
        if self.pan_start is None or event.inaxes != self.ax_spec:
            return
        if event.xdata is None or event.ydata is None:
            return

        # Calculate pan delta
        dx = self.pan_start[0] - event.xdata
        dy = self.pan_start[1] - event.ydata

        # Update limits
        new_time_min = self.time_limits[0] + dx
        new_time_max = self.time_limits[1] + dx
        new_freq_min = self.freq_limits[0] + dy
        new_freq_max = self.freq_limits[1] + dy

        # Clamp to valid ranges
        if new_time_min >= 0 and new_time_max <= self.times[-1]:
            self.time_limits = [new_time_min, new_time_max]
        if new_freq_min >= 0 and new_freq_max <= self.max_freq:
            self.freq_limits = [new_freq_min, new_freq_max]

        self._update_spec_limits()
        self.fig.canvas.draw()

    def _on_scroll(self, event) -> None:
        """Handle scroll events for zooming."""
        if event.inaxes != self.ax_spec:
            return

        # Zoom factor
        zoom_factor = 1.2 if event.button == "down" else 1 / 1.2

        # Get mouse position as fraction of current view
        if event.xdata is not None and event.ydata is not None:
            # Zoom around mouse position
            time_range = self.time_limits[1] - self.time_limits[0]
            freq_range = self.freq_limits[1] - self.freq_limits[0]

            # Calculate new ranges
            new_time_range = time_range * zoom_factor
            new_freq_range = freq_range * zoom_factor

            # Center on mouse position
            time_frac = (event.xdata - self.time_limits[0]) / time_range
            freq_frac = (event.ydata - self.freq_limits[0]) / freq_range

            new_time_min = event.xdata - new_time_range * time_frac
            new_time_max = event.xdata + new_time_range * (1 - time_frac)
            new_freq_min = event.ydata - new_freq_range * freq_frac
            new_freq_max = event.ydata + new_freq_range * (1 - freq_frac)

            # Clamp to valid ranges
            new_time_min = max(0, new_time_min)
            new_time_max = min(self.times[-1], new_time_max)
            new_freq_min = max(0, new_freq_min)
            new_freq_max = min(self.max_freq, new_freq_max)

            self.time_limits = [new_time_min, new_time_max]
            self.freq_limits = [new_freq_min, new_freq_max]

            self._update_spec_limits()
            self.fig.canvas.draw()

    def _on_key(self, event) -> None:
        """Handle keyboard shortcuts."""
        if event.key == "r":  # Reset view
            self.time_limits = [0, self.times[-1]]
            self.freq_limits = [0, DEFAULT_FREQ_LIMIT]
            self._update_spec_limits()
            self.fig.canvas.draw()
        elif event.key == "h":  # Show help
            help_msg = """
Keyboard Shortcuts:
  R - Reset zoom/pan
  H - Show this help

Mouse Controls:
  Left Click - Set analysis position
  Scroll - Zoom in/out
  Right Click + Drag - Pan view
            """
            print(help_msg)

    def _update_trace(self) -> None:
        """Update the trace line and associated plots."""
        # Update trace line position
        self.trace_line.set_xdata([self.current_time, self.current_time])

        # Update FFT and waveform plots
        self._update_trace_plots()

        # Redraw
        self.fig.canvas.draw()

    def _update_trace_plots(self) -> None:
        """Update the FFT and waveform subplots."""
        # Get FFT at current time
        freqs, mags = self.analyzer.compute_fft_at_time(self.current_time)

        # Update FFT plot
        self.ax_fft.clear()
        self.ax_fft.plot(freqs, mags, color="cyan", linewidth=1.5)
        self.ax_fft.set_xlim(self.freq_limits)  # Match spectrogram freq zoom
        self.ax_fft.set_ylim([mags.min() - 5, mags.max() + 5])
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.set_ylabel("Magnitude (dB)")
        self.ax_fft.set_title(
            f"Frequency Spectrum at {self.current_time:.2f}s", fontsize=10
        )
        self.ax_fft.grid(True, alpha=0.3)

        # Update waveform plot -- show +/-0.5s around current time
        window = 0.5  # seconds
        start_time = max(0, self.current_time - window)
        end_time = min(len(self.audio) / self.sr, self.current_time + window)

        start_sample = int(start_time * self.sr)
        end_sample = int(end_time * self.sr)

        wave_segment = self.audio[start_sample:end_sample]
        time_axis = np.linspace(start_time, end_time, len(wave_segment))

        self.ax_wave.clear()
        self.ax_wave.plot(time_axis, wave_segment, color="cyan", linewidth=0.5)
        self.ax_wave.axvline(
            x=self.current_time, color="yellow", linewidth=2, alpha=0.7
        )
        self.ax_wave.set_xlim([start_time, end_time])
        self.ax_wave.set_xlabel("Time (s)")
        self.ax_wave.set_ylabel("Amplitude")
        self.ax_wave.set_title(f"Waveform (+/-{window}s window)", fontsize=10)
        self.ax_wave.grid(True, alpha=0.3)

    def show(self) -> None:
        """Display the interactive viewer."""
        plt.show()

    def save(self, filename: str) -> None:
        """Save the current view to a file."""
        self.fig.savefig(filename, dpi=150, bbox_inches="tight")
        print(f"Saved to {filename}")


def view_audio_interactive(
    audio: np.ndarray,
    sr: int,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> InteractiveSpectrogramViewer:
    """Convenience function to launch interactive viewer.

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
    """
    viewer = InteractiveSpectrogramViewer(
        audio, sr, n_fft=n_fft, hop_length=hop_length
    )
    viewer.show()
    return viewer
