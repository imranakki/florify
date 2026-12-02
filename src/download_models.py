"""Download trained weights so the API runs without retraining.

    python -m src.download_models                 # deployed model only
    python -m src.download_models --all           # every trained model and the reference

Our weights live in a private Hugging Face repo, so log in first with `hf auth login`
(or set HF_TOKEN). Thresholds, vocabularies and flower artifacts are already in git.
"""

import argparse
import json

from huggingface_hub import snapshot_download

from src.emotion_classifier import MODELS_DIR, REFERENCE_MODEL

WEIGHTS_REPO = "imranakki/florify-models"
TRAINED = ["baseline", "bilstm", "transformer_distilroberta_base", "transformer_roberta_base",
           "transformer_roberta_base_weighted", "transformer_roberta_large_weighted"]


def download(folders, include_reference=False):
    snapshot_download(WEIGHTS_REPO, local_dir=MODELS_DIR, allow_patterns=[f"{name}/*" for name in folders])
    if include_reference:
        # Third-party model: fetched from its original repo, never re-hosted by this project.
        snapshot_download(REFERENCE_MODEL, local_dir=MODELS_DIR / "reference_samlowe",
                          allow_patterns=["config.json", "model.safetensors", "tokenizer*", "vocab*", "merges*",
                                          "special_tokens_map.json"])
    return folders


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="download every trained model and the reference")
    args = parser.parse_args()
    deployed = json.loads((MODELS_DIR / "manifest.json").read_text())["emotion_model"]["name"]
    folders = TRAINED if args.all else [deployed]
    print("Downloaded:", download(folders, include_reference=args.all))
