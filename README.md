# NLP_SpeechVisualization

Loads a short speech recording and visualizes it as a waveform, a spectrogram, and a mel spectrogram using librosa and matplotlib.

## Setup

```bash
pip install -r requirements.txt
```

## Run

Put your recording in this folder as `speech.wav`, then run:

```bash
python main.py
```

## Output
- `waveform.png` – amplitude over time (time domain)
- `spectrogram.png` – frequency over time, color = intensity in dB (time-frequency domain)
- `mel_spectrogram.png` – spectrogram on the mel scale, which matches how humans hear pitch
