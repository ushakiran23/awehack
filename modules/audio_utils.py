import soundfile as sf
import numpy as np
import librosa

def load_audio(path, sr=16000):
    audio, original_sr = sf.read(path)

    # Convert stereo → mono
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)

    # Resample if needed
    if original_sr != sr:
        audio = librosa.resample(audio.astype('float32'), orig_sr=original_sr, target_sr=sr)

    return audio, sr


def save_audio(path, audio, sr=16000):
    sf.write(path, audio.astype('float32'), sr)
