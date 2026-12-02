"""Compare every trained emotion model, and averaged ensembles of them, on validation macro F1.

    python -m src.emotion_search           # writes results/emotion_search.csv

Selection uses validation only. Each ensemble averages the members' saved probabilities, then tunes
its own per-label thresholds on validation. Test scores are reported for the record, never used to pick.
"""

import itertools

import numpy as np
import pandas as pd

from src.emotion_classifier import METRICS_DIR, PREDICTIONS_DIR, ROOT, evaluate, load_splits, tune_thresholds

OUT_PATH = ROOT / "results" / "emotion_search.csv"


def trained_models():
    names = [p.stem for p in sorted(METRICS_DIR.glob("transformer_*.json"))]
    return [n for n in names if (PREDICTIONS_DIR / f"{n}_val.npy").exists()]


def score(members, Y_val, Y_test):
    P_val = np.mean([np.load(PREDICTIONS_DIR / f"{m}_val.npy").astype(np.float32) for m in members], axis=0)
    P_test = np.mean([np.load(PREDICTIONS_DIR / f"{m}_test.npy").astype(np.float32) for m in members], axis=0)
    thresholds = tune_thresholds(Y_val, P_val)
    val, test = evaluate(Y_val, P_val, thresholds), evaluate(Y_test, P_test, thresholds)
    return {"members": " + ".join(members), "size": len(members), "val_macro_f1": val["macro_f1"],
            "test_macro_f1": test["macro_f1"], "test_micro_f1": test["micro_f1"]}


def main(max_size=3):
    _, (_, Y_val), (_, Y_test) = load_splits()
    models = trained_models()
    rows = [score(combo, Y_val, Y_test) for size in range(1, max_size + 1)
            for combo in itertools.combinations(models, size)]
    table = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    table.to_csv(OUT_PATH, index=False)
    print(table.head(15).to_string(index=False, float_format="%.4f"))
    return table


if __name__ == "__main__":
    main()
