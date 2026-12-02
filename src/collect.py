"""Keep the messages visitors send, for future training, in a private Hugging Face dataset.

Collection is on only when FLORIFY_COLLECT_REPO names a dataset repo and the token in HF_TOKEN can write to it.
Each row holds the message, the request options and what Florify answered. No IP address, no browser details.
Rows go to a local JSONL file first. A background thread commits the folder to the dataset every few minutes,
and once more when the process exits.
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("florify.collect")

# The request options worth keeping next to the message.
OPTIONS = ["occasion", "relationship", "romantic_intensity", "total_stems", "budget", "preferred_colors",
           "excluded_flowers"]


class Collector:
    def __init__(self, repo_id, folder, every_minutes=10):
        from huggingface_hub import CommitScheduler

        folder.mkdir(parents=True, exist_ok=True)
        # One file per process, so two replicas never write to the same file.
        self.path = folder / f"messages-{uuid.uuid4().hex}.jsonl"
        self.scheduler = CommitScheduler(repo_id=repo_id, repo_type="dataset", folder_path=folder,
                                         path_in_repo="data", every=every_minutes, private=True)

    def add(self, record):
        with self.scheduler.lock:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")


def start_collector():
    """A Collector when collection is configured, else None. A failure to start never stops the API."""
    repo_id = os.getenv("FLORIFY_COLLECT_REPO")
    if not repo_id:
        return None
    try:
        folder = Path(os.getenv("FLORIFY_COLLECT_DIR", "/tmp/florify_messages"))
        return Collector(repo_id, folder, every_minutes=float(os.getenv("FLORIFY_COLLECT_MINUTES", "10")))
    except Exception:
        log.exception("Message collection is off: could not open the dataset %s", repo_id)
        return None


def message_record(request, result):
    """One training row: the message, the options sent with it and Florify's answer."""
    bouquet = result.get("bouquet") or {}
    return {
        "id": uuid.uuid4().hex,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "text": request.text,
        "options": {key: getattr(request, key) for key in OPTIONS},
        "emotions": result.get("emotions"),
        "detected_emotions": result.get("detected_emotions"),
        "intent": result.get("intent"),
        "occasion": (result.get("context") or {}).get("occasion"),
        # harmful_message, self_harm, hostile_message or None: flagged rows hold sensitive text.
        "notice": (result.get("notice") or {}).get("code"),
        "flowers": [{"name": f["name"], "color": f["color"], "quantity": f["quantity"]}
                    for f in bouquet.get("flowers", [])],
        "emotion_model": result.get("emotion_model"),
        "model_version": result.get("model_version"),
        "consent": "notice_with_opt_out",
    }
