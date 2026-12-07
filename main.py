"""
main.py

Speech Visualization Assignment
- Loads a speech audio file
- Plots its waveform (time domain)
- Plots its spectrogram (time-frequency domain)
- Bonus: plots a mel spectrogram (closer to how humans hear pitch)
"""

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


# -----------------------------
# SETTINGS
# -----------------------------
AUDIO_FILE = "speech.wav"


# -----------------------------
# LOAD AUDIO
# -----------------------------
def load_audio(file_path):
    """
    Load an audio file.

    Returns:
    - y: audio signal (1-D numpy array of amplitude values)
    - sr: sample rate (samples per second)
    """
    # sr=None keeps the file's original sample rate instead of resampling to 22050 Hz
    y, sr = librosa.load(file_path, sr=None, mono=True)

    # Trim leading/trailing silence so the plots focus on the speech
    y, _ = librosa.effects.trim(y, top_db=30)

    return y, sr


# -----------------------------
# PLOT WAVEFORM
# -----------------------------
def plot_waveform(y, sr):
    """
    Plot the waveform of the audio signal (amplitude over time).
    """
    plt.figure(figsize=(10, 4))

    librosa.display.waveshow(y, sr=sr, color="steelblue")

    plt.title("Waveform of Speech Signal")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("waveform.png", dpi=150)
    plt.show()


# -----------------------------
# PLOT SPECTROGRAM
# -----------------------------
def plot_spectrogram(y, sr):
    """
    Generate and plot a spectrogram (frequency over time, color = intensity).
    """
    # Short-Time Fourier Transform: splits the signal into short overlapping
    # windows and measures how much energy is at each frequency in each window
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))

    # Convert amplitude to decibels so quiet and loud parts are both visible
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    plt.figure(figsize=(10, 4))

    librosa.display.specshow(S_db, sr=sr, hop_length=512,
                             x_axis="time", y_axis="hz", cmap="magma")

    plt.title("Spectrogram of Speech Signal")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")

    plt.colorbar(format="%+2.0f dB", label="Intensity (dB)")

    plt.tight_layout()
    plt.savefig("spectrogram.png", dpi=150)
    plt.show()


# -----------------------------
# BONUS: MEL SPECTROGRAM
# -----------------------------
def plot_mel_spectrogram(y, sr):
    """
    Plot a mel spectrogram, which spaces frequencies the way humans
    perceive pitch. This is the input most speech recognition models use.
    """
    M = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    M_db = librosa.power_to_db(M, ref=np.max)

    plt.figure(figsize=(10, 4))
    librosa.display.specshow(M_db, sr=sr, x_axis="time", y_axis="mel", cmap="magma")

    plt.title("Mel Spectrogram of Speech Signal")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Mel scale, Hz)")
    plt.colorbar(format="%+2.0f dB", label="Intensity (dB)")

    plt.tight_layout()
    plt.savefig("mel_spectrogram.png", dpi=150)
    plt.show()


# -----------------------------
# MAIN
# -----------------------------
def main():
    print("Loading audio file...")

    try:
        y, sr = load_audio(AUDIO_FILE)
    except Exception as e:
        print(f"ERROR: Could not load {AUDIO_FILE} ({e})")
        return

    print(f"Sample rate: {sr} Hz")

    length = len(y) / sr
    print(f"Audio length: {length:.2f} seconds")
    print(f"Number of samples: {len(y)}")

    print("\nGenerating waveform...")
    plot_waveform(y, sr)

    print("Generating spectrogram...")
    plot_spectrogram(y, sr)

    print("Generating mel spectrogram (bonus)...")
    plot_mel_spectrogram(y, sr)

    print("\nDone! Saved waveform.png, spectrogram.png, and mel_spectrogram.png")


if __name__ == "__main__":
    main()
