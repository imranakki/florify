"""Measure API startup, latency, memory and optimization time.

    python -m src.benchmark --device cuda
    python -m src.benchmark --device cpu
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def percentile_summary(values_ms):
    values = np.asarray(values_ms)
    return {"mean_ms": round(float(values.mean()), 1), "p50_ms": round(float(np.percentile(values, 50)), 1),
            "p95_ms": round(float(np.percentile(values, 95)), 1), "max_ms": round(float(values.max()), 1)}


def main(device, requests_per_endpoint=44):
    os.environ["FLORIFY_DEVICE"] = device
    process = psutil.Process()
    rss_before = process.memory_info().rss
    start = time.perf_counter()
    import torch
    from fastapi.testclient import TestClient
    from app import app
    texts = pd.read_csv(Path(__file__).resolve().parent.parent / "data/raw/manual/evaluation_scenarios.csv")["text"].tolist()
    texts = (texts * 3)[:requests_per_endpoint]

    with TestClient(app) as client:
        startup_seconds = time.perf_counter() - start
        rss_loaded = process.memory_info().rss
        for text in texts[:3]:
            client.post("/v1/bouquets/generate", json={"text": text})
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        timings = {}
        for endpoint, payload in [("/v1/emotions", lambda t: {"text": t}),
                                  ("/v1/flowers/recommend", lambda t: {"text": t}),
                                  ("/v1/bouquets/generate", lambda t: {"text": t, "budget": 50, "total_stems": 12})]:
            latencies, solver_ms = [], []
            for text in texts:
                t0 = time.perf_counter()
                response = client.post(endpoint, json=payload(text))
                latencies.append(1000 * (time.perf_counter() - t0))
                if endpoint == "/v1/bouquets/generate" and response.json()["bouquet"]["optimization"]:
                    solver_ms.append(1000 * response.json()["bouquet"]["optimization"]["seconds"])
            timings[endpoint] = percentile_summary(latencies)
            if solver_ms:
                timings["optimization_only"] = percentile_summary(solver_ms)
        model_name = client.get("/health").json()["emotion_model"]

    report = {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "emotion_model": model_name,
        "requests_per_endpoint": len(texts),
        "startup_seconds_including_imports": round(startup_seconds, 2),
        "process_rss_mb_after_startup": round(rss_loaded / 2**20),
        "process_rss_mb_increase_from_startup": round((rss_loaded - rss_before) / 2**20),
        "gpu_peak_allocated_mb_during_requests": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
        "latency": timings,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"benchmark_{device}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    main(args.device)
