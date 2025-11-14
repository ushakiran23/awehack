from modules.embedder import SpeakerEmbedder

# Initialize embedder
embedder = SpeakerEmbedder()

# Make sure these files exist in your project folder:
# C:\Users\ushakiran\OneDrive\Documents\AweTales_UnifiedPipeline\target_sample.wav
# C:\Users\ushakiran\OneDrive\Documents\AweTales_UnifiedPipeline\segment.wav

target_path = "target_sample.wav"
segment_path = "segment.wav"

print("Extracting embeddings...")

# Extract embeddings
target_emb = embedder.get_embedding(target_path)
segment_emb = embedder.get_embedding(segment_path)

# Print embedding shapes
print("Target embedding length:", len(target_emb))
print("Segment embedding length:", len(segment_emb))

# Similarity score
sim = embedder.cosine_similarity(target_emb, segment_emb)
print("\nCosine Similarity =", sim)

# Decision
if sim > 0.75:
    print("👉 Same Speaker (Matches Target)")
else:
    print("👉 Different Speaker")
