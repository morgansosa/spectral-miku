"""Dual spectrogram viewer for comparing two audio files.

Features: linked axes, keyboard navigation, auto-scroll, sync point memory,
view locking, and waveform toggle.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore
import librosa

from ._colormap import get_spectrogram_colormap
from .constants import (
    DEFAULT_COMPARE_N_FFT,
    DEFAULT_DB_RANGE,
    DEFAULT_FREQ_LIMIT,
    DEFAULT_HOP_LENGTH,
    PLAYBACK_UPDATE_INTERVAL_MS,
)
from .spectral import SpectralAnalyzer

__all__ = ["DualSpectrogramViewer", "compare_audio_files"]


class DualSpectrogramViewer(QtWidgets.QMainWindow):
    """Dual audio comparison with sync, view locking, and navigation."""

    def __init__(
        self,
        audio1: np.ndarray,
        sr1: int,
        audio2: np.ndarray,
        sr2: int,
        label1: str = "Audio 1",
        label2: str = "Audio 2",
        n_fft: int = DEFAULT_COMPARE_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
    ) -> None:
        """Initialize dual viewer.

        Parameters
        ----------
        audio1, audio2 : np.ndarray
            Audio time series for both files.
        sr1, sr2 : int
            Sample rates.
        label1, label2 : str
            Labels for each audio file.
        n_fft : int
            FFT window size.
        hop_length : int
            Hop length for STFT.
        """
        super().__init__()

        # Audio data
        self.audio1 = audio1
        self.sr1 = sr1
        self.audio2 = audio2
        self.sr2 = sr2
        self.label1 = label1
        self.label2 = label2

        # Analyzers
        self.analyzer1 = SpectralAnalyzer(audio1, sr1, n_fft=n_fft, hop_length=hop_length)
        self.analyzer2 = SpectralAnalyzer(audio2, sr2, n_fft=n_fft, hop_length=hop_length)

        # Compute spectrograms
        self.spec1 = self.analyzer1.compute_spectrogram(db_scale=True)
        self.spec2 = self.analyzer2.compute_spectrogram(db_scale=True)
        self.times1 = self.analyzer1.get_time_axis()
        self.times2 = self.analyzer2.get_time_axis()
        self.freqs1 = self.analyzer1.get_freq_axis()
        self.freqs2 = self.analyzer2.get_freq_axis()

        # Current positions
        self.pos1 = 0.0
        self.pos2 = 0.0

        # Sync state
        self.is_synced = False
        self.sync_offset1 = 0.0
        self.sync_offset2 = 0.0

        # View locking
        self.views_locked = False

        # View mode (spectrogram or waveform)
        self.view_mode = "spectrogram"

        # Playback state
        self.is_playing = False
        self.playing_mode: str | int = "both"  # 'both', 1, or 2
        self.play_timer = QtCore.QTimer()
        self.play_timer.timeout.connect(self._update_playback)
        self.play_start_time = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the user interface."""
        self.setWindowTitle("Dual Audio Comparison")
        self.resize(1600, 1000)

        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)

        # Control panel
        controls = QtWidgets.QHBoxLayout()

        # Playback controls
        self.play_button = QtWidgets.QPushButton("Play Both (Space)")
        self.play_button.clicked.connect(self._toggle_playback)
        controls.addWidget(self.play_button)

        self.play1_button = QtWidgets.QPushButton(f"Play {self.label1}")
        self.play1_button.clicked.connect(lambda: self._play_single(1))
        controls.addWidget(self.play1_button)

        self.play2_button = QtWidgets.QPushButton(f"Play {self.label2}")
        self.play2_button.clicked.connect(lambda: self._play_single(2))
        controls.addWidget(self.play2_button)

        controls.addWidget(QtWidgets.QLabel("|"))

        # Sync controls
        self.sync_button = QtWidgets.QPushButton("Sync Positions")
        self.sync_button.clicked.connect(self._sync_positions)
        controls.addWidget(self.sync_button)

        self.return_sync_button = QtWidgets.QPushButton("Return to Sync")
        self.return_sync_button.clicked.connect(self._return_to_sync)
        self.return_sync_button.setEnabled(False)
        controls.addWidget(self.return_sync_button)

        self.reset_sync_button = QtWidgets.QPushButton("Reset Sync")
        self.reset_sync_button.clicked.connect(self._reset_sync)
        controls.addWidget(self.reset_sync_button)

        controls.addWidget(QtWidgets.QLabel("|"))

        # View controls
        self.lock_views_button = QtWidgets.QPushButton("Lock Views")
        self.lock_views_button.setCheckable(True)
        self.lock_views_button.clicked.connect(self._toggle_lock_views)
        controls.addWidget(self.lock_views_button)

        self.toggle_view_button = QtWidgets.QPushButton("Show Waveform")
        self.toggle_view_button.clicked.connect(self._toggle_view_mode)
        controls.addWidget(self.toggle_view_button)

        controls.addStretch()

        # Position displays
        self.pos1_label = QtWidgets.QLabel(f"{self.label1}: 0.00s")
        self.pos2_label = QtWidgets.QLabel(f"{self.label2}: 0.00s")
        controls.addWidget(self.pos1_label)
        controls.addWidget(QtWidgets.QLabel("|"))
        controls.addWidget(self.pos2_label)

        main_layout.addLayout(controls)

        # Graphics widget
        self.graphics_widget = pg.GraphicsLayoutWidget()
        main_layout.addWidget(self.graphics_widget)

        # Instructions
        instructions = QtWidgets.QLabel(
            "Click: set position | Space: play both | "
            "Left/Right: small step | Shift+Left/Right: 10s jump | "
            "Sync positions to enable linked movement"
        )
        instructions.setStyleSheet(
            "padding: 5px; background-color: #f0f0f0; font-size: 9pt;"
        )
        main_layout.addWidget(instructions)

        # Color map
        self.cmap = get_spectrogram_colormap()

        # Set up both views
        self._setup_audio_view(0, 1)
        self._setup_audio_view(1, 2)

        # Link view changes if locked
        self.spec_plot1.sigRangeChanged.connect(lambda: self._on_view_changed(1))
        self.spec_plot2.sigRangeChanged.connect(lambda: self._on_view_changed(2))

        self._update_displays()

    def _setup_audio_view(self, col: int, audio_num: int) -> None:
        """Set up spectrogram and FFT for one audio."""
        if audio_num == 1:
            spec, times, freqs = self.spec1, self.times1, self.freqs1
            label = self.label1
        else:
            spec, times, freqs = self.spec2, self.times2, self.freqs2
            label = self.label2

        # Spectrogram
        spec_plot = self.graphics_widget.addPlot(
            row=0, col=col, title=f"{label} - Spectrogram"
        )
        spec_plot.setLabel("left", "Frequency", units="Hz")
        spec_plot.setLabel("bottom", "Time", units="s")

        spec_img = pg.ImageItem()
        spec_plot.addItem(spec_img)

        spec_transposed = spec.T
        spec_img.setImage(spec_transposed, autoLevels=False)
        spec_img.setRect(QtCore.QRectF(0, 0, times[-1], DEFAULT_FREQ_LIMIT))
        spec_img.setLookupTable(self.cmap.getLookupTable())
        spec_img.setLevels(list(DEFAULT_DB_RANGE))

        spec_plot.setYRange(0, DEFAULT_FREQ_LIMIT)
        spec_plot.setXRange(0, min(10, times[-1]))

        trace = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("c", width=2))
        spec_plot.addItem(trace)

        # FFT
        fft_plot = self.graphics_widget.addPlot(
            row=1, col=col, title=f"{label} - Spectrum"
        )
        fft_plot.setLabel("left", "Magnitude", units="dB")
        fft_plot.setLabel("bottom", "Frequency", units="Hz")
        fft_plot.setXRange(0, DEFAULT_FREQ_LIMIT)
        fft_curve = fft_plot.plot(pen=pg.mkPen("c", width=2))

        # Store references
        if audio_num == 1:
            self.spec_plot1 = spec_plot
            self.spec_img1 = spec_img
            self.trace1 = trace
            self.fft_plot1 = fft_plot
            self.fft_curve1 = fft_curve
            spec_plot.scene().sigMouseClicked.connect(
                lambda evt: self._on_click(evt, 1)
            )
        else:
            self.spec_plot2 = spec_plot
            self.spec_img2 = spec_img
            self.trace2 = trace
            self.fft_plot2 = fft_plot
            self.fft_curve2 = fft_curve
            spec_plot.scene().sigMouseClicked.connect(
                lambda evt: self._on_click(evt, 2)
            )

    def _on_click(self, event, audio_num: int) -> None:
        """Handle clicks on spectrograms."""
        plot = self.spec_plot1 if audio_num == 1 else self.spec_plot2
        times = self.times1 if audio_num == 1 else self.times2

        pos = event.scenePos()
        if plot.sceneBoundingRect().contains(pos):
            mouse_point = plot.vb.mapSceneToView(pos)
            new_pos = max(0, min(times[-1], mouse_point.x()))

            was_playing = self.is_playing
            play_mode = self.playing_mode

            if was_playing:
                self._stop_playback()

            if self.is_synced and audio_num == 1:
                delta = new_pos - self.pos1
                self.pos1 = new_pos
                self.pos2 = max(0, min(self.times2[-1], self.pos2 + delta))
            elif self.is_synced and audio_num == 2:
                delta = new_pos - self.pos2
                self.pos2 = new_pos
                self.pos1 = max(0, min(self.times1[-1], self.pos1 + delta))
            else:
                if audio_num == 1:
                    self.pos1 = new_pos
                else:
                    self.pos2 = new_pos

            self._update_displays()

            if was_playing:
                if play_mode == "both":
                    self._start_playback(both=True)
                else:
                    self._start_playback(both=False, audio_num=play_mode)

    def _sync_positions(self) -> None:
        """Sync current positions as reference points."""
        self.is_synced = True
        self.sync_offset1 = self.pos1
        self.sync_offset2 = self.pos2
        self.return_sync_button.setEnabled(True)

        QtWidgets.QMessageBox.information(
            self,
            "Positions Synced",
            f"Synced:\n"
            f"  {self.label1}: {self.pos1:.2f}s\n"
            f"  {self.label2}: {self.pos2:.2f}s\n\n"
            f"Moving one trace will now move both.\n"
            f"Use 'Return to Sync' to jump back here.",
        )

    def _return_to_sync(self) -> None:
        """Return to synced reference positions."""
        if self.is_synced:
            self.pos1 = self.sync_offset1
            self.pos2 = self.sync_offset2
            self._update_displays()
            self._center_on_traces()

    def _reset_sync(self) -> None:
        """Clear sync state but keep current positions."""
        self.is_synced = False
        self.sync_offset1 = 0.0
        self.sync_offset2 = 0.0
        self.return_sync_button.setEnabled(False)
        self._update_displays()

    def _toggle_lock_views(self) -> None:
        """Toggle view locking."""
        self.views_locked = self.lock_views_button.isChecked()
        if self.views_locked:
            self.lock_views_button.setText("Unlock Views")
            self._match_views()
        else:
            self.lock_views_button.setText("Lock Views")

    def _toggle_view_mode(self) -> None:
        """Toggle between spectrogram and waveform view."""
        if self.view_mode == "spectrogram":
            self.view_mode = "waveform"
            self.toggle_view_button.setText("Show Spectrogram")
            self._switch_to_waveform_view()
        else:
            self.view_mode = "spectrogram"
            self.toggle_view_button.setText("Show Waveform")
            self._switch_to_spectrogram_view()

    def _switch_to_waveform_view(self) -> None:
        """Switch main plots to show waveforms instead of spectrograms."""
        self.graphics_widget.clear()
        self._setup_waveform_view(0, 1)
        self._setup_waveform_view(1, 2)
        self.spec_plot1.sigRangeChanged.connect(lambda: self._on_view_changed(1))
        self.spec_plot2.sigRangeChanged.connect(lambda: self._on_view_changed(2))
        self._update_displays()

    def _switch_to_spectrogram_view(self) -> None:
        """Switch back to spectrogram view."""
        self.graphics_widget.clear()
        self._setup_audio_view(0, 1)
        self._setup_audio_view(1, 2)
        self.spec_plot1.sigRangeChanged.connect(lambda: self._on_view_changed(1))
        self.spec_plot2.sigRangeChanged.connect(lambda: self._on_view_changed(2))
        self._update_displays()

    def _setup_waveform_view(self, col: int, audio_num: int) -> None:
        """Set up waveform view instead of spectrogram."""
        if audio_num == 1:
            audio, sr, times = self.audio1, self.sr1, self.times1
            label = self.label1
        else:
            audio, sr, times = self.audio2, self.sr2, self.times2
            label = self.label2

        # Main waveform plot
        wave_plot = self.graphics_widget.addPlot(
            row=0, col=col, title=f"{label} - Waveform"
        )
        wave_plot.setLabel("left", "Amplitude")
        wave_plot.setLabel("bottom", "Time", units="s")

        time_axis = np.linspace(0, len(audio) / sr, len(audio))
        wave_plot.plot(time_axis, audio, pen=pg.mkPen("c", width=0.5))

        wave_plot.setXRange(0, min(10, times[-1]))
        wave_plot.setYRange(-1, 1)

        trace = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("y", width=2))
        wave_plot.addItem(trace)

        # FFT plot
        fft_plot = self.graphics_widget.addPlot(
            row=1, col=col, title=f"{label} - Spectrum"
        )
        fft_plot.setLabel("left", "Magnitude", units="dB")
        fft_plot.setLabel("bottom", "Frequency", units="Hz")
        fft_plot.setXRange(0, DEFAULT_FREQ_LIMIT)
        fft_curve = fft_plot.plot(pen=pg.mkPen("c", width=2))

        # Store references
        if audio_num == 1:
            self.spec_plot1 = wave_plot
            self.trace1 = trace
            self.fft_plot1 = fft_plot
            self.fft_curve1 = fft_curve
            wave_plot.scene().sigMouseClicked.connect(
                lambda evt: self._on_click(evt, 1)
            )
        else:
            self.spec_plot2 = wave_plot
            self.trace2 = trace
            self.fft_plot2 = fft_plot
            self.fft_curve2 = fft_curve
            wave_plot.scene().sigMouseClicked.connect(
                lambda evt: self._on_click(evt, 2)
            )

    def _on_view_changed(self, audio_num: int) -> None:
        """Handle view range changes."""
        if not self.views_locked:
            return

        time_offset = (
            self.sync_offset2 - self.sync_offset1 if self.is_synced else 0.0
        )

        if audio_num == 1:
            x_range = self.spec_plot1.viewRange()[0]
            y_range = self.spec_plot1.viewRange()[1]
            offset_x_range = [x_range[0] + time_offset, x_range[1] + time_offset]
            self.spec_plot2.blockSignals(True)
            self.spec_plot2.setXRange(*offset_x_range, padding=0)
            self.spec_plot2.setYRange(*y_range, padding=0)
            self.spec_plot2.blockSignals(False)
        else:
            x_range = self.spec_plot2.viewRange()[0]
            y_range = self.spec_plot2.viewRange()[1]
            offset_x_range = [x_range[0] - time_offset, x_range[1] - time_offset]
            self.spec_plot1.blockSignals(True)
            self.spec_plot1.setXRange(*offset_x_range, padding=0)
            self.spec_plot1.setYRange(*y_range, padding=0)
            self.spec_plot1.blockSignals(False)

    def _match_views(self) -> None:
        """Force views to match with sync offset."""
        x_range = self.spec_plot1.viewRange()[0]
        y_range = self.spec_plot1.viewRange()[1]

        time_offset = (
            self.sync_offset2 - self.sync_offset1 if self.is_synced else 0.0
        )
        offset_x_range = [x_range[0] + time_offset, x_range[1] + time_offset]

        self.spec_plot2.blockSignals(True)
        self.spec_plot2.setXRange(*offset_x_range, padding=0)
        self.spec_plot2.setYRange(*y_range, padding=0)
        self.spec_plot2.blockSignals(False)

    def _center_on_traces(self) -> None:
        """Center view on current trace positions."""
        x_range = self.spec_plot1.viewRange()[0]
        window = x_range[1] - x_range[0]

        new_x1 = [self.pos1 - window / 2, self.pos1 + window / 2]
        new_x2 = [self.pos2 - window / 2, self.pos2 + window / 2]

        self.spec_plot1.setXRange(*new_x1, padding=0)
        self.spec_plot2.setXRange(*new_x2, padding=0)

    def _update_displays(self) -> None:
        """Update all visual elements."""
        self.trace1.setPos(self.pos1)
        self.trace2.setPos(self.pos2)

        self.pos1_label.setText(f"{self.label1}: {self.pos1:.2f}s")
        self.pos2_label.setText(f"{self.label2}: {self.pos2:.2f}s")

        freqs1, mags1 = self.analyzer1.compute_fft_at_time(self.pos1)
        freqs2, mags2 = self.analyzer2.compute_fft_at_time(self.pos2)

        self.fft_curve1.setData(freqs1, mags1)
        self.fft_curve2.setData(freqs2, mags2)

        self.fft_plot1.setTitle(f"{self.label1} - Spectrum at {self.pos1:.2f}s")
        self.fft_plot2.setTitle(f"{self.label2} - Spectrum at {self.pos2:.2f}s")

    def _move_traces(self, delta_seconds: float) -> None:
        """Move traces by delta, respecting sync."""
        was_playing = self.is_playing
        play_mode = self.playing_mode

        if was_playing:
            self._stop_playback()

        if self.is_synced:
            self.pos1 = max(0, min(self.times1[-1], self.pos1 + delta_seconds))
            self.pos2 = max(0, min(self.times2[-1], self.pos2 + delta_seconds))
        else:
            self.pos1 = max(0, min(self.times1[-1], self.pos1 + delta_seconds))

        self._update_displays()

        if was_playing:
            if play_mode == "both":
                self._start_playback(both=True)
            else:
                self._start_playback(both=False, audio_num=play_mode)

    def _toggle_playback(self) -> None:
        """Toggle playback."""
        if self.is_playing:
            self._stop_playback()
        else:
            self._start_playback(both=True)

    def _start_playback(
        self, both: bool = True, audio_num: int | None = None
    ) -> None:
        """Start playback."""
        import sounddevice as sd

        self.is_playing = True
        self.play_button.setText("Stop (Space)")
        self.play_start_time = QtCore.QTime.currentTime()

        if both or audio_num is None:
            self.playing_mode = "both"
        else:
            self.playing_mode = audio_num

        if both or audio_num is None:
            start1 = int(self.pos1 * self.sr1)
            start2 = int(self.pos2 * self.sr2)

            audio1_seg = self.audio1[start1:]
            audio2_seg = self.audio2[start2:]

            if self.sr1 != self.sr2:
                audio2_seg = librosa.resample(
                    audio2_seg, orig_sr=self.sr2, target_sr=self.sr1
                )

            min_len = min(len(audio1_seg), len(audio2_seg))
            stereo = np.column_stack([audio1_seg[:min_len], audio2_seg[:min_len]])

            sd.play(stereo, self.sr1)
        else:
            if audio_num == 1:
                start = int(self.pos1 * self.sr1)
                sd.play(self.audio1[start:], self.sr1)
            else:
                start = int(self.pos2 * self.sr2)
                sd.play(self.audio2[start:], self.sr2)

        self.play_timer.start(PLAYBACK_UPDATE_INTERVAL_MS)

    def _stop_playback(self) -> None:
        """Stop playback."""
        import sounddevice as sd

        self.is_playing = False
        self.play_button.setText("Play Both (Space)")
        self.play_timer.stop()
        sd.stop()

    def _play_single(self, audio_num: int) -> None:
        """Play single track."""
        if self.is_playing:
            self._stop_playback()
        self._start_playback(both=False, audio_num=audio_num)

    def _update_playback(self) -> None:
        """Update during playback."""
        if not self.is_playing:
            return

        elapsed_ms = self.play_start_time.msecsTo(QtCore.QTime.currentTime())
        elapsed_s = elapsed_ms / 1000.0

        self.pos1 += elapsed_s
        self.pos2 += elapsed_s

        if self.pos1 >= self.times1[-1] or self.pos2 >= self.times2[-1]:
            self._stop_playback()
            self.pos1 = min(self.pos1, self.times1[-1])
            self.pos2 = min(self.pos2, self.times2[-1])

        self.play_start_time = QtCore.QTime.currentTime()
        self._update_displays()
        self._auto_scroll()

    def _auto_scroll(self) -> None:
        """Auto-scroll to keep trace in view during playback."""
        x_range1 = self.spec_plot1.viewRange()[0]
        x_range2 = self.spec_plot2.viewRange()[0]

        window1 = x_range1[1] - x_range1[0]
        window2 = x_range2[1] - x_range2[0]

        if self.pos1 > x_range1[1] - window1 * 0.2:
            new_x1 = [self.pos1 - window1 * 0.3, self.pos1 + window1 * 0.7]
            self.spec_plot1.setXRange(*new_x1, padding=0)

        if self.pos2 > x_range2[1] - window2 * 0.2:
            new_x2 = [self.pos2 - window2 * 0.3, self.pos2 + window2 * 0.7]
            self.spec_plot2.setXRange(*new_x2, padding=0)

    def keyPressEvent(self, event) -> None:
        """Keyboard shortcuts."""
        if event.key() == QtCore.Qt.Key_Space:
            self._toggle_playback()
        elif event.key() == QtCore.Qt.Key_Left:
            delta = -10.0 if event.modifiers() & QtCore.Qt.ShiftModifier else -0.1
            self._move_traces(delta)
            self._center_on_traces()
        elif event.key() == QtCore.Qt.Key_Right:
            delta = 10.0 if event.modifiers() & QtCore.Qt.ShiftModifier else 0.1
            self._move_traces(delta)
            self._center_on_traces()
        elif event.key() == QtCore.Qt.Key_R:
            if event.modifiers() & QtCore.Qt.ShiftModifier:
                self._return_to_sync()
            else:
                self._reset_sync()

    def closeEvent(self, event) -> None:
        """Cleanup."""
        import sounddevice as sd

        if self.is_playing:
            sd.stop()
        event.accept()


def compare_audio_files(
    file1: str,
    file2: str,
    label1: str = "Audio 1",
    label2: str = "Audio 2",
) -> DualSpectrogramViewer:
    """Launch dual comparison viewer.

    Parameters
    ----------
    file1, file2 : str
        Paths to audio files.
    label1, label2 : str
        Labels for display.
    """
    from .audio_loader import load_audio

    print(f"Loading {label1}...")
    audio1, sr1 = load_audio(file1)

    print(f"Loading {label2}...")
    audio2, sr2 = load_audio(file2)

    app = pg.mkQApp("Audio Comparison")
    viewer = DualSpectrogramViewer(audio1, sr1, audio2, sr2, label1, label2)
    viewer.show()
    app.exec_()
    return viewer
