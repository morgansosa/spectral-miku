import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import sys

# Check if filename was provided
if len(sys.argv) < 2:
    print("Usage: python analyze_single_track.py <audio_file.flac>")
    sys.exit(1)

filename = sys.argv[1]

# Load your vocal track
print(f"Loading vocals from {filename}...")
vocals, sr = librosa.load(filename, sr=None)
print(f"Loaded: {len(vocals)/sr:.2f} seconds at {sr} Hz")

def analyze_section(vocals, sr, start_time, duration, title="Section", save=True):
    """
    Analyze a specific section of the vocals
    
    Parameters:
    - vocals: audio data
    - sr: sample rate
    - start_time: where to start in seconds
    - duration: how many seconds to analyze
    - title: title for the plot
    - save: whether to save the figure
    """
    # Extract the slice
    start_sample = int(start_time * sr)
    end_sample = int((start_time + duration) * sr)
    section = vocals[start_sample:end_sample]
    
    # Compute spectrogram
    stft = librosa.stft(section)
    db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    img = librosa.display.specshow(db, sr=sr, x_axis='time', y_axis='hz', 
                                   ax=ax, cmap='magma')
    ax.set_title(f'{title} ({start_time}s - {start_time+duration}s)')
    ax.set_ylim([0, 8000])  # Focus on vocal range
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    
    plt.tight_layout()
    
    if save:
        filename = f"spectrogram_{title.replace(' ', '_').lower()}.png"
        plt.savefig(filename, dpi=150)
        print(f"Saved {filename}")
    
    return fig

# Example sections - adjust these to the interesting parts YOU found!
# These are just placeholders - change the times to match what you heard

print("\nGenerating spectrograms...")

# Soft opening
analyze_section(vocals, sr, start_time=5, duration=3, 
                title="Soft Opening")

# THE SCREAM - adjust this to the actual timestamp!
analyze_section(vocals, sr, start_time=15, duration=2, 
                title="The Scream")

# Another intense moment
analyze_section(vocals, sr, start_time=60, duration=3,
                title="Intense Moment")

# A quieter moment for contrast
analyze_section(vocals, sr, start_time=90, duration=3,
                title="Quiet Section")

print("\nDone! Edit the start_time values to focus on the parts you found interesting.")
print("You can also adjust duration to zoom in (shorter) or see more context (longer).")
