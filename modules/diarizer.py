# modules/diarizer.py
import os
import tempfile
import json
import numpy as np
import soundfile as sf

from .audio_utils import load_audio, save_audio
from .vad import simple_vad

def _write_temp_wav(segment_array, sr):
    """Write a numpy audio segment to a temp wav file and return its path."""
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="seg_")
    os.close(fd)
    # soundfile expects float32
    save_audio(path, segment_array.astype('float32'), sr)
    return path

def diarize_and_label(mixture_path: str,
                      target_path: str,
                      embedder,
                      similarity_threshold: float = 0.75,
                      min_segment_len: float = 0.3,
                      save_target_segments: bool = True):
    """
    Args:
      mixture_path: path to multi-speaker audio
      target_path: path to short target speaker sample
      embedder: instance of SpeakerEmbedder with get_embedding(path) and cosine_similarity(a,b)
      similarity_threshold: threshold above which a segment is labelled Target
      min_segment_len: ignore segments shorter than this (seconds)
      save_target_segments: if True, concatenates and writes target_speaker.wav in current directory

    Returns:
      diarization_list: list of dicts {speaker, start, end, text, confidence}
    """

    # 1) load mixture audio (numpy) and sample rate
    mixture_audio, sr = load_audio(mixture_path, sr=16000)

    # 2) compute target embedding (using target path)
    target_emb = embedder.get_embedding(target_path)

    # 3) find speech segments via VAD
    segments = simple_vad(mixture_audio, sr, frame_ms=30, threshold=0.0006)  # threshold small; tune if needed

    diarization = []
    speaker_counter = 1
    other_speakers_map = {}  # map similarity group id -> label e.g., Speaker_1
    target_segments_audio = []

    for seg in segments:
        start, end = seg
        duration = end - start
        if duration < min_segment_len:
            # skip too short
            continue

        # extract numpy segment
        s_start = int(round(start * sr))
        s_end = int(round(end * sr))
        segment_audio = mixture_audio[s_start:s_end]

        # write temporary wav for embedder to read
        seg_path = _write_temp_wav(segment_audio, sr)

        try:
            seg_emb = embedder.get_embedding(seg_path)
        except Exception as e:
            # if embedding failed, skip
            print(f"Warning: embedding failed for segment {seg_path}: {e}")
            os.remove(seg_path)
            continue

        sim = embedder.cosine_similarity(target_emb, seg_emb)

        if sim >= similarity_threshold:
            speaker_label = "Target"
            confidence = float(round(sim, 3))
            # collect audio for saving
            if save_target_segments:
                target_segments_audio.append(segment_audio)
        else:
            # label as other speaker. For now we assign Speaker_1, Speaker_2 etc. by clustering via cosine to existing
            # we will check similarity to existing other speaker embeddings to keep labels consistent
            assigned = False
            for key, info in other_speakers_map.items():
                # info has 'emb' and 'label'
                other_sim = float(np.dot(seg_emb, info['emb'])/(np.linalg.norm(seg_emb)*np.linalg.norm(info['emb'])+1e-10))
                if other_sim > 0.70:
                    speaker_label = info['label']
                    assigned = True
                    break
            if not assigned:
                label = f"Speaker_{speaker_counter}"
                other_speakers_map[speaker_counter] = {'emb': seg_emb, 'label': label}
                speaker_label = label
                speaker_counter += 1
            confidence = float(round(sim, 3))

        # placeholder ASR text and confidence (replace with real ASR integration if available)
        text = ""  # leave empty now or use an ASR function if you have one
        diarization.append({
            "speaker": speaker_label,
            "start": round(start, 2),
            "end": round(end, 2),
            "text": text,
            "confidence": confidence
        })

        # cleanup temp file
        try:
            os.remove(seg_path)
        except:
            pass

    # Save target_speaker.wav by concatenating target segments
    target_out_path = None
    if save_target_segments and len(target_segments_audio) > 0:
        all_target = np.concatenate(target_segments_audio, axis=0)
        target_out_path = os.path.join(os.getcwd(), "target_speaker.wav")
        save_audio(target_out_path, all_target, sr)
        print(f"Saved target_speaker.wav -> {target_out_path}")

    return diarization, target_out_path
