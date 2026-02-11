"""High-performance interactive spectrogram viewer using PyQtGraph.

Includes audio playback, waveform toggle, and advanced navigation.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore
import librosa

from ._colormap import get_spectrogram_colormap
from .constants import (
    DEFAULT_DB_RANGE,
    DEFAULT_FREQ_LIMIT,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    PLAYBACK_UPDATE_INTERVAL_MS,
    WAVEFORM_WINDOW_SECONDS,
)
from .spectral import SpectralAnalyzer

__all__ = ["FastSpectrogramViewer", "view_audio_interactive_fast"]


class FastSpectrogramViewer(QtWidgets.QMainWindow):
    """Fast interactive spectrogram viewer with audio playback and waveform view."""

    def __init__(
        self,
        audio: np.ndarray,
        sr: int,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
    ) -> None:
        """Initialize the viewer.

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
        super().__init__()

        self.audio = audio
        self.sr = sr
        self.analyzer = SpectralAnalyzer(audio, sr, n_fft=n_fft, hop_length=hop_length)

        # Compute spectral data
        self.spectrogram = self.analyzer.compute_spectrogram(db_scale=True)
        self.times = self.analyzer.get_time_axis()
        self.freqs = self.analyzer.get_freq_axis()

        # Current trace position
        self.current_time = 0.0

        # View mode
        self.view_mode = "spectrogram"  # or 'waveform'

        # Audio playback
        self.is_playing = False
        self.play_timer = QtCore.QTimer()
        self.play_timer.timeout.connect(self._update_playback)
        self.play_start_time = None

        # Setup UI
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the user interface."""
        self.setWindowTitle("Interactive Audio Analyzer")
        self.resize(1400, 900)

        # Main widget and layout
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)

        # Add playback controls
        controls_layout = QtWidgets.QHBoxLayout()

        self.play_button = QtWidgets.QPushButton("Play (Space)")
        self.play_button.clicked.connect(self._toggle_playback)
        controls_layout.addWidget(self.play_button)

        self.play_region_button = QtWidgets.QPushButton("Play 1s Window")
        self.play_region_button.clicked.connect(self._play_region)
        controls_layout.addWidget(self.play_region_button)

        controls_layout.addWidget(QtWidgets.QLabel("|"))

        self.export_button = QtWidgets.QPushButton("Export Clip")
        self.export_button.clicked.connect(self._export_clip)
        controls_layout.addWidget(self.export_button)

        controls_layout.addWidget(QtWidgets.QLabel("|"))

        self.toggle_view_button = QtWidgets.QPushButton("Show Waveform")
        self.toggle_view_button.clicked.connect(self._toggle_view_mode)
        controls_layout.addWidget(self.toggle_view_button)

        controls_layout.addStretch()

        self.time_label = QtWidgets.QLabel(f"Position: {self.current_time:.2f}s")
        controls_layout.addWidget(self.time_label)

        main_layout.addLayout(controls_layout)

        # Create graphics layout widget
        self.graphics_widget = pg.GraphicsLayoutWidget()
        main_layout.addWidget(self.graphics_widget)

        # Add instruction label
        instructions = QtWidgets.QLabel(
            "Controls: Click to analyze | Space to play/pause | "
            "Scroll to zoom | Left/Right: step | Shift+Left/Right: jump | "
            "Export Clip | R to reset"
        )
        instructions.setStyleSheet("padding: 5px; background-color: #f0f0f0;")
        main_layout.addWidget(instructions)

        # Set up initial view (spectrogram)
        self._setup_spectrogram_view()

    def _setup_spectrogram_view(self) -> None:
        """Set up spectrogram view."""
        self.graphics_widget.clear()

        cmap = get_spectrogram_colormap()

        # SPECTROGRAM PLOT
        self.spec_plot = self.graphics_widget.addPlot(
            row=0, col=0, title="Spectrogram"
        )
        self.spec_plot.setLabel("left", "Frequency", units="Hz")
        self.spec_plot.setLabel("bottom", "Time", units="s")

        # Create image item for spectrogram
        self.spec_img = pg.ImageItem()
        self.spec_plot.addItem(self.spec_img)

        # Set up the spectrogram image
        spec_transposed = self.spectrogram.T
        self.spec_img.setImage(spec_transposed, autoLevels=False)
        self.spec_img.setRect(
            QtCore.QRectF(0, 0, self.times[-1], DEFAULT_FREQ_LIMIT)
        )
        self.spec_img.setLookupTable(cmap.getLookupTable())
        self.spec_img.setLevels(list(DEFAULT_DB_RANGE))

        # Set initial view
        self.spec_plot.setYRange(0, DEFAULT_FREQ_LIMIT)
        self.spec_plot.setXRange(0, self.times[-1])

        # Add trace line
        self.trace_line = pg.InfiniteLine(
            pos=self.current_time,
            angle=90,
            pen=pg.mkPen("c", width=2),
            movable=False,
        )
        self.spec_plot.addItem(self.trace_line)

        # FFT PLOT
        self.fft_plot = self.graphics_widget.addPlot(
            row=1, col=0, title="Frequency Spectrum"
        )
        self.fft_plot.setLabel("left", "Magnitude", units="dB")
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.setXRange(0, DEFAULT_FREQ_LIMIT)
        self.fft_curve = self.fft_plot.plot(pen=pg.mkPen("c", width=2))

        # WAVEFORM PLOT
        self.wave_plot = self.graphics_widget.addPlot(
            row=2, col=0, title="Waveform"
        )
        self.wave_plot.setLabel("left", "Amplitude")
        self.wave_plot.setLabel("bottom", "Time", units="s")
        self.wave_curve = self.wave_plot.plot(pen=pg.mkPen("c", width=1))
        self.wave_trace = pg.InfiniteLine(
            pos=self.current_time,
            angle=90,
            pen=pg.mkPen("y", width=2),
            movable=False,
        )
        self.wave_plot.addItem(self.wave_trace)

        # Connect click event
        self.spec_plot.scene().sigMouseClicked.connect(self._on_click)

        # Initial update
        self._update_trace_plots()

    def _setup_waveform_view(self) -> None:
        """Set up waveform view instead of spectrogram."""
        self.graphics_widget.clear()

        # WAVEFORM PLOT (main view)
        self.spec_plot = self.graphics_widget.addPlot(
            row=0, col=0, title="Waveform"
        )
        self.spec_plot.setLabel("left", "Amplitude")
        self.spec_plot.setLabel("bottom", "Time", units="s")

        # Create time axis
        time_axis = np.linspace(0, len(self.audio) / self.sr, len(self.audio))

        # Plot waveform
        self.waveform_curve = self.spec_plot.plot(
            time_axis, self.audio, pen=pg.mkPen("c", width=0.5)
        )

        # Set view
        self.spec_plot.setXRange(0, min(10, self.times[-1]))
        self.spec_plot.setYRange(-1, 1)

        # Add trace line
        self.trace_line = pg.InfiniteLine(
            pos=self.current_time, angle=90, pen=pg.mkPen("y", width=2)
        )
        self.spec_plot.addItem(self.trace_line)

        # FFT PLOT
        self.fft_plot = self.graphics_widget.addPlot(
            row=1, col=0, title="Frequency Spectrum"
        )
        self.fft_plot.setLabel("left", "Magnitude", units="dB")
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.setXRange(0, DEFAULT_FREQ_LIMIT)
        self.fft_curve = self.fft_plot.plot(pen=pg.mkPen("c", width=2))

        # WAVEFORM DETAIL (zoomed)
        self.wave_plot = self.graphics_widget.addPlot(
            row=2, col=0, title="Waveform (zoomed)"
        )
        self.wave_plot.setLabel("left", "Amplitude")
        self.wave_plot.setLabel("bottom", "Time", units="s")
        self.wave_curve = self.wave_plot.plot(pen=pg.mkPen("c", width=1))
        self.wave_trace = pg.InfiniteLine(
            pos=self.current_time, angle=90, pen=pg.mkPen("y", width=2)
        )
        self.wave_plot.addItem(self.wave_trace)

        # Connect click event
        self.spec_plot.scene().sigMouseClicked.connect(self._on_click)

        # Initial update
        self._update_trace_plots()

    def _toggle_view_mode(self) -> None:
        """Toggle between spectrogram and waveform view."""
        if self.view_mode == "spectrogram":
            self.view_mode = "waveform"
            self.toggle_view_button.setText("Show Spectrogram")
            self._setup_waveform_view()
        else:
            self.view_mode = "spectrogram"
            self.toggle_view_button.setText("Show Waveform")
            self._setup_spectrogram_view()

        self._update_trace_plots()

    def _on_click(self, event) -> None:
        """Handle click events on main plot."""
        pos = event.scenePos()
        if self.spec_plot.sceneBoundingRect().contains(pos):
            mouse_point = self.spec_plot.vb.mapSceneToView(pos)
            self.current_time = mouse_point.x()

            # Clamp to valid range
            self.current_time = max(0, min(self.times[-1], self.current_time))

            # If playing, restart from new position
            was_playing = self.is_playing
            if was_playing:
                self._stop_playback()

            self._update_trace()

            if was_playing:
                self._start_playback()

    def _update_trace(self) -> None:
        """Update trace line and plots."""
        self.trace_line.setPos(self.current_time)
        self.time_label.setText(f"Position: {self.current_time:.2f}s")
        self._update_trace_plots()

    def _update_trace_plots(self) -> None:
        """Update FFT and waveform displays."""
        # Get FFT at current time
        freqs, mags = self.analyzer.compute_fft_at_time(self.current_time)

        # Update FFT plot
        self.fft_curve.setData(freqs, mags)
        self.fft_plot.setTitle(f"Frequency Spectrum at {self.current_time:.2f}s")

        # Update waveform detail
        window = WAVEFORM_WINDOW_SECONDS
        start_time = max(0, self.current_time - window)
        end_time = min(len(self.audio) / self.sr, self.current_time + window)

        start_sample = int(start_time * self.sr)
        end_sample = int(end_time * self.sr)

        wave_segment = self.audio[start_sample:end_sample]
        time_axis = np.linspace(start_time, end_time, len(wave_segment))

        self.wave_curve.setData(time_axis, wave_segment)
        self.wave_trace.setPos(self.current_time)
        self.wave_plot.setXRange(start_time, end_time)

    def _toggle_playback(self) -> None:
        """Toggle audio playback."""
        if self.is_playing:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(self) -> None:
        """Start playing audio from current position."""
        import sounddevice as sd

        self.is_playing = True
        self.play_button.setText("Stop (Space)")
        self.play_start_time = QtCore.QTime.currentTime()

        # Get audio from current position to end
        start_sample = int(self.current_time * self.sr)
        audio_to_play = self.audio[start_sample:]

        # Play audio in background thread
        sd.play(audio_to_play, self.sr)

        # Start update timer
        self.play_timer.start(PLAYBACK_UPDATE_INTERVAL_MS)

    def _stop_playback(self) -> None:
        """Stop audio playback."""
        import sounddevice as sd

        self.is_playing = False
        self.play_button.setText("Play (Space)")
        self.play_timer.stop()
        sd.stop()

    def _update_playback(self) -> None:
        """Update trace position during playback."""
        if not self.is_playing:
            return

        # Calculate elapsed time
        elapsed_ms = self.play_start_time.msecsTo(QtCore.QTime.currentTime())
        elapsed_s = elapsed_ms / 1000.0

        # Update current time
        new_time = self.current_time + elapsed_s

        # Stop if we've reached the end
        if new_time >= self.times[-1]:
            self._stop_playback()
            self.current_time = self.times[-1]
        else:
            self.current_time = new_time
            self.play_start_time = QtCore.QTime.currentTime()

        self._update_trace()

        # Auto-scroll to keep trace visible
        x_range = self.spec_plot.viewRange()[0]
        window = x_range[1] - x_range[0]
        if self.current_time > x_range[1] - window * 0.2:
            new_x = [
                self.current_time - window * 0.3,
                self.current_time + window * 0.7,
            ]
            self.spec_plot.setXRange(*new_x, padding=0)

    def _play_region(self) -> None:
        """Play just the 1-second window around current position."""
        import sounddevice as sd

        window = WAVEFORM_WINDOW_SECONDS
        start_time = max(0, self.current_time - window)
        end_time = min(len(self.audio) / self.sr, self.current_time + window)

        start_sample = int(start_time * self.sr)
        end_sample = int(end_time * self.sr)

        audio_segment = self.audio[start_sample:end_sample]

        sd.play(audio_segment, self.sr)

    def _export_clip(self) -> None:
        """Export selected region or 1s window around current position."""
        import soundfile as sf

        window = WAVEFORM_WINDOW_SECONDS
        start_time = max(0, self.current_time - window)
        end_time = min(len(self.audio) / self.sr, self.current_time + window)

        start_sample = int(start_time * self.sr)
        end_sample = int(end_time * self.sr)

        audio_segment = self.audio[start_sample:end_sample]

        # Generate filename with timestamp
        filename = f"clip_{start_time:.2f}s-{end_time:.2f}s.flac"

        # Ask user where to save
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Audio Clip",
            filename,
            "FLAC Files (*.flac);;WAV Files (*.wav);;All Files (*)",
        )

        if file_path:
            try:
                sf.write(file_path, audio_segment, self.sr)
                QtWidgets.QMessageBox.information(
                    self,
                    "Export Successful",
                    f"Exported {end_time - start_time:.2f}s clip to:\n{file_path}",
                )
            except Exception as e:
                QtWidgets.QMessageBox.critical(
                    self,
                    "Export Failed",
                    f"Failed to export clip:\n{e}",
                )

    def _move_trace(self, delta_seconds: float) -> None:
        """Move trace by delta."""
        was_playing = self.is_playing
        if was_playing:
            self._stop_playback()

        self.current_time = max(
            0, min(self.times[-1], self.current_time + delta_seconds)
        )
        self._update_trace()

        # Center on trace
        x_range = self.spec_plot.viewRange()[0]
        window = x_range[1] - x_range[0]
        new_x = [self.current_time - window / 2, self.current_time + window / 2]
        self.spec_plot.setXRange(*new_x, padding=0)

        if was_playing:
            self._start_playback()

    def keyPressEvent(self, event) -> None:
        """Handle keyboard shortcuts."""
        if event.key() == QtCore.Qt.Key_Space:
            self._toggle_playback()
        elif event.key() == QtCore.Qt.Key_Left:
            delta = -10.0 if event.modifiers() & QtCore.Qt.ShiftModifier else -0.1
            self._move_trace(delta)
        elif event.key() == QtCore.Qt.Key_Right:
            delta = 10.0 if event.modifiers() & QtCore.Qt.ShiftModifier else 0.1
            self._move_trace(delta)
        elif event.key() == QtCore.Qt.Key_R:
            # Reset view
            self.spec_plot.setYRange(
                0, DEFAULT_FREQ_LIMIT if self.view_mode == "spectrogram" else 1
            )
            self.spec_plot.setXRange(0, self.times[-1])
            self.fft_plot.setXRange(0, DEFAULT_FREQ_LIMIT)
        elif event.key() == QtCore.Qt.Key_H:
            # Show help
            QtWidgets.QMessageBox.information(
                self,
                "Keyboard Shortcuts",
                "Space - Play/Pause audio\n"
                "Left / Right - Move 0.1s\n"
                "Shift+Left / Shift+Right - Jump 10s\n"
                "R - Reset zoom\n"
                "H - Show this help\n\n"
                "Mouse Controls:\n"
                "Left Click - Set analysis position\n"
                "Scroll - Zoom in/out\n"
                "Right Drag - Pan view",
            )

    def closeEvent(self, event) -> None:
        """Clean up when window closes."""
        import sounddevice as sd

        if self.is_playing:
            sd.stop()
        event.accept()


def view_audio_interactive_fast(
    audio: np.ndarray,
    sr: int,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> FastSpectrogramViewer:
    """Launch the fast PyQtGraph-based viewer with audio playback.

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
    app = pg.mkQApp("Audio Analyzer")
    viewer = FastSpectrogramViewer(audio, sr, n_fft=n_fft, hop_length=hop_length)
    viewer.show()
    app.exec_()
    return viewer
