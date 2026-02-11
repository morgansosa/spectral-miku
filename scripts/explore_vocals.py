import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Load the vocal tracks
print("Loading Ado vocals...")
ado_vocals, sr_ado = librosa.load('AishiteX3_Ado_(Vocals).flac', sr=None)
print(f"Ado: {len(ado_vocals)/sr_ado:.2f} seconds at {sr_ado} Hz")

print("Loading Miku vocals...")
miku_vocals, sr_miku = librosa.load('AishiteX3_Miku_(Vocals).flac', sr=None)
print(f"Miku: {len(miku_vocals)/sr_miku:.2f} seconds at {sr_miku} Hz")

# If sample rates differ, resample to match
if sr_ado != sr_miku:
    print(f"Resampling to match sample rates...")
    sr = min(sr_ado, sr_miku)
    ado_vocals = librosa.resample(ado_vocals, orig_sr=sr_ado, target_sr=sr)
    miku_vocals = librosa.resample(miku_vocals, orig_sr=sr_miku, target_sr=sr)
else:
    sr = sr_ado

# Function to create and save a spectrogram comparison
def compare_spectrograms(ado, miku, sr, start_time=0, duration=5, title="Comparison"):
    """
    Compare spectrograms of Ado and Miku vocals for a specific time slice
    
    Parameters:
    - start_time: where to start in seconds
    - duration: how many seconds to show
    - title: title for the plot
    """
    # Convert time to samples
    start_sample = int(start_time * sr)
    end_sample = int((start_time + duration) * sr)
    
    # Extract the slice
    ado_slice = ado[start_sample:end_sample]
    miku_slice = miku[start_sample:end_sample]
    
    # Compute spectrograms
    ado_stft = librosa.stft(ado_slice)
    miku_stft = librosa.stft(miku_slice)
    
    ado_db = librosa.amplitude_to_db(np.abs(ado_stft), ref=np.max)
    miku_db = librosa.amplitude_to_db(np.abs(miku_stft), ref=np.max)
    
    # Create figure with two subplots
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Ado spectrogram
    img1 = librosa.display.specshow(ado_db, sr=sr, x_axis='time', y_axis='hz', 
                                     ax=axes[0], cmap='magma')
    axes[0].set_title(f'Ado Vocals - {title}')
    axes[0].set_ylim([0, 8000])  # Focus on vocal range
    fig.colorbar(img1, ax=axes[0], format='%+2.0f dB')
    
    # Miku spectrogram
    img2 = librosa.display.specshow(miku_db, sr=sr, x_axis='time', y_axis='hz',
                                     ax=axes[1], cmap='magma')
    axes[1].set_title(f'Miku Vocals - {title}')
    axes[1].set_ylim([0, 8000])  # Focus on vocal range
    fig.colorbar(img2, ax=axes[1], format='%+2.0f dB')
    
    plt.tight_layout()
    
    # Save the figure
    filename = f"spectrogram_{title.replace(' ', '_').lower()}.png"
    plt.savefig(filename, dpi=150)
    print(f"Saved {filename}")
    
    return fig

# Example usage - analyze a few different moments
# Adjust these times to interesting parts of the song!

# Opening vocals
print("\nGenerating spectrogram for opening...")
compare_spectrograms(ado_vocals, miku_vocals, sr, start_time=10, duration=5, 
                     title="Opening Phrase")

# Chorus (adjust timing as needed)
print("Generating spectrogram for chorus...")
compare_spectrograms(ado_vocals, miku_vocals, sr, start_time=60, duration=5,
                     title="Chorus")

# Intense section (adjust timing as needed)
print("Generating spectrogram for intense section...")
compare_spectrograms(ado_vocals, miku_vocals, sr, start_time=120, duration=5,
                     title="Intense Section")

print("\nDone! Check the generated PNG files.")
print("\nTo explore more, you can:")
print("- Change start_time and duration in the function calls")
print("- Try different frequency ranges with set_ylim")
print("- Add more analysis (spectral centroid, zero-crossing rate, etc.)")
