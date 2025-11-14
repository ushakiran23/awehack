import torch
import torchaudio
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model

class SpeakerEmbedder:
    def __init__(self, device="cpu"):
        self.device = device

        # Using Facebook Wav2Vec2 model for high-quality embeddings
        self.processor = Wav2Vec2Processor.from_pretrained(
            "facebook/wav2vec2-base-960h"
        )
        self.model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-base-960h"
        ).to(device)

    def load_audio(self, path, sr=16000):
        audio, original_sr = torchaudio.load(path)

        if original_sr != sr:
            resampler = torchaudio.transforms.Resample(
                orig_freq=original_sr, new_freq=sr
            )
            audio = resampler(audio)

        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)

        return audio.squeeze(), sr

    def get_embedding(self, path):
        audio, _ = self.load_audio(path)

        inputs = self.processor(
            audio.numpy(), sampling_rate=16000, return_tensors="pt"
        )
        with torch.no_grad():
            outputs = self.model(**inputs.to(self.device))

        # Mean pooling over time for speaker embedding
        emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]
        return emb

    def cosine_similarity(self, e1, e2):
        e1 = np.array(e1)
        e2 = np.array(e2)

        return float(np.dot(e1, e2) /
                     (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-10))
