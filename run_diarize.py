# run_diarize.py
import argparse
import json
from modules.embedder import SpeakerEmbedder
from modules.diarizer import diarize_and_label

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixture", required=True, help="Path to mixture audio (multi-speaker .wav)")
    parser.add_argument("--target", required=True, help="Path to target sample .wav (3-10s)")
    parser.add_argument("--out", default="diarization.json", help="Output JSON path")
    parser.add_argument("--threshold", type=float, default=0.75, help="Similarity threshold for target detection")
    args = parser.parse_args()

    # init embedder
    embedder = SpeakerEmbedder(device="cpu")

    diarization, target_out_path = diarize_and_label(
        args.mixture,
        args.target,
        embedder,
        similarity_threshold=args.threshold,
        min_segment_len=0.35,
        save_target_segments=True
    )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(diarization, f, indent=2)

    print(f"Wrote diarization -> {args.out}")
    if target_out_path:
        print("Saved target audio:", target_out_path)

if __name__ == "__main__":
    main()
