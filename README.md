# spectral-miku

Interactive spectral analysis toolkit for vocal analysis -- built for comparing Vocaloid and human singing, studying vocal techniques, and exploring audio source separation.

## Features

- **Interactive spectrogram viewer** -- click anywhere to see the frequency spectrum at that moment
- **Fast PyQtGraph backend** -- smooth zoom, pan, and real-time updates
- **Classic matplotlib backend** -- lightweight alternative
- **Dual audio comparison** -- side-by-side spectrograms with synchronized playback
- **Audio playback** -- play from any position, play 1-second windows, export clips
- **Waveform toggle** -- switch between spectrogram and waveform views
- **View locking & sync** -- lock two spectrograms together for aligned comparison

## Installation

```bash
# Clone the repo
git clone https://github.com/morgansosa/spectral-miku.git
cd spectral-miku

# Install with all features (recommended)
pip install -e ".[all]"

# Or install with only the fast viewer
pip install -e ".[fast]"

# Or only the classic matplotlib viewer
pip install -e ".[classic]"
```

### Core dependencies

- `librosa` -- audio loading and spectral analysis
- `numpy` -- numerical computing
- `soundfile` -- audio file I/O

### Optional dependencies

- `PyQt5` + `pyqtgraph` -- fast interactive viewer (recommended)
- `sounddevice` -- audio playback
- `matplotlib` -- classic viewer

## Usage

### Command line

```bash
# Open the fast interactive viewer (default)
spectral-miku vocals.flac

# Open the classic matplotlib viewer
spectral-miku-classic vocals.flac

# Compare two audio files side-by-side
spectral-miku-compare track_a.flac track_b.flac
spectral-miku-compare track_a.flac track_b.flac "Miku" "Okayu"
```

### Python API

```python
from spectral_miku import AudioLoader, SpectralAnalyzer

# Load audio
loader = AudioLoader("vocals.flac")
audio, sr = loader.load()

# Compute spectrogram
analyzer = SpectralAnalyzer(audio, sr)
spectrogram = analyzer.compute_spectrogram(db_scale=True)

# Get FFT at a specific timestamp
freqs, magnitudes = analyzer.compute_fft_at_time(time=15.0)
```

```python
# Launch the fast viewer directly
from spectral_miku.visualizer_fast import view_audio_interactive_fast
from spectral_miku import load_audio

audio, sr = load_audio("vocals.flac")
view_audio_interactive_fast(audio, sr)
```

## Controls

### Fast viewer (`spectral-miku`)

| Input | Action |
|-------|--------|
| Left click | Set analysis position |
| Scroll | Zoom in/out |
| Right drag | Pan view |
| Space | Play / pause |
| Left / Right | Step 0.1s |
| Shift + Left / Right | Jump 10s |
| R | Reset zoom |
| H | Show help |

### Dual comparison (`spectral-miku-compare`)

| Input | Action |
|-------|--------|
| Left click | Set position on clicked spectrogram |
| Space | Play both (stereo: left/right) |
| Left / Right | Step 0.1s (both if synced) |
| Shift + Left / Right | Jump 10s |
| R | Reset sync |
| Shift + R | Return to sync point |

**Toolbar**: Sync Positions, Return to Sync, Lock Views, Show Waveform, individual play buttons.

## Use cases

- Analyzing vocal techniques (fry, breathiness, screams)
- Comparing human vs Vocaloid vocals
- Studying phonemes and formants
- Evaluating source separation quality (Demucs, Spleeter)
- Music production reference

## Project structure

```
spectral_miku/
  __init__.py          # Public API
  constants.py         # Shared defaults (FFT size, freq limits)
  audio_loader.py      # Audio file loading
  spectral.py          # STFT, spectrogram, FFT computation
  visualizer.py        # Matplotlib-based viewer
  visualizer_fast.py   # PyQtGraph-based viewer (recommended)
  dual_viewer.py       # Side-by-side comparison viewer
  cli.py               # CLI entry points
```

## License

MIT
