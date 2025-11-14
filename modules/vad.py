import numpy as np

def simple_vad(audio, sr, frame_ms=30, threshold=0.01):
    frame_len = int(sr * frame_ms / 1000)
    hop = frame_len // 2

    segments = []
    active = False
    start = 0
    i = 0

    while i < len(audio):
        frame = audio[i:i+frame_len]
        energy = np.mean(frame ** 2)

        current_time = i / sr

        if energy > threshold and not active:
            active = True
            start = current_time

        if energy <= threshold and active:
            active = False
            end = current_time
            segments.append((start, end))

        i += hop

    # If ended while still active
    if active:
        segments.append((start, len(audio) / sr))

    return segments
