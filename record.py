import sounddevice as sd
import soundfile as sf

SR = 16000      # sample rate (16 kHz is standard for speech)
SECONDS = 5     # recording length

input("Press Enter, then say your phrase...")
print("Recording...")
audio = sd.rec(int(SECONDS * SR), samplerate=SR, channels=1)
sd.wait()
sf.write("speech.wav", audio, SR)
print("Saved speech.wav")