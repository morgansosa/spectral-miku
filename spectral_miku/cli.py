"""Command-line entry points for spectral-miku."""

from __future__ import annotations

import sys
from pathlib import Path


def main_fast() -> None:
    """Entry point: ``spectral-miku`` (PyQtGraph viewer -- the default)."""
    if len(sys.argv) < 2:
        print("Usage: spectral-miku <audio_file>")
        print("\nExample:")
        print("  spectral-miku vocals.flac")
        sys.exit(1)

    audio_file = sys.argv[1]

    from .audio_loader import AudioLoader
    from .visualizer_fast import view_audio_interactive_fast

    loader = AudioLoader(audio_file)
    audio, sr = loader.load()

    print("\nLaunching fast interactive viewer...")
    print("Click anywhere on the spectrogram to analyze!")
    print("Scroll to zoom, right-drag to pan, R to reset")

    view_audio_interactive_fast(audio, sr)


def main_classic() -> None:
    """Entry point: ``spectral-miku-classic`` (matplotlib viewer)."""
    if len(sys.argv) < 2:
        print("Usage: spectral-miku-classic <audio_file>")
        print("\nExample:")
        print("  spectral-miku-classic vocals.flac")
        sys.exit(1)

    audio_file = sys.argv[1]

    from .audio_loader import AudioLoader
    from .visualizer import InteractiveSpectrogramViewer

    loader = AudioLoader(audio_file)
    audio, sr = loader.load()

    print("\nLaunching interactive viewer...")
    print("Click anywhere on the spectrogram to see the frequency spectrum at that point!")

    viewer = InteractiveSpectrogramViewer(audio, sr)
    viewer.show()


def main_compare() -> None:
    """Entry point: ``spectral-miku-compare`` (dual viewer)."""
    if len(sys.argv) < 3:
        print("Usage: spectral-miku-compare <audio1> <audio2> [label1] [label2]")
        print("\nExample:")
        print("  spectral-miku-compare vocals_a.flac vocals_b.flac Miku Okayu")
        sys.exit(1)

    file1 = sys.argv[1]
    file2 = sys.argv[2]

    label1 = sys.argv[3] if len(sys.argv) > 3 else Path(file1).stem
    label2 = sys.argv[4] if len(sys.argv) > 4 else Path(file2).stem

    print(f"\nComparing:")
    print(f"  {label1}: {file1}")
    print(f"  {label2}: {file2}")
    print("\nControls:")
    print("  Click either spectrogram to set position")
    print("  Space - Play both in stereo (left/right)")
    print("  'Sync Positions' - Link movement across tracks")
    print("  Individual play buttons - Play one track at a time")

    from .dual_viewer import compare_audio_files

    compare_audio_files(file1, file2, label1, label2)
