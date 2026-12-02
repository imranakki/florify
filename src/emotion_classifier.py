"""Train, evaluate and load the three emotion classifiers plus the pretrained reference model.

Every model maps a text T to a probability vector f_theta(T) = e in [0, 1]^28, one sigmoid per
GoEmotions label. Thresholds are tuned per label on the validation split only.

Examples:
    python -m src.emotion_classifier --model baseline
    python -m src.emotion_classifier --model bilstm --mode quick
    python -m src.emotion_classifier --model transformer --pretrained roberta-base
    python -m src.emotion_classifier --model reference
"""

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score

from src.data_collection import GOEMOTIONS_LABELS
from src.preprocessing import load_goemotions_split

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
METRICS_DIR = ROOT / "results" / "metrics"
PREDICTIONS_DIR = ROOT / "results" / "predictions"
SEED = 42

# 'quick' checks that the code runs end to end in minutes. 'full' produces the reported numbers.
CONFIGS = {
    "quick": {"train_rows": 4000, "bilstm_epochs": 2, "transformer_epochs": 1},
    "full": {"train_rows": None, "bilstm_epochs": 10, "transformer_epochs": 4},
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_splits(train_rows=None):
    train, Y_train = load_goemotions_split("train")
    if train_rows:
        train, Y_train = train.iloc[:train_rows], Y_train[:train_rows]
    validation, Y_val = load_goemotions_split("validation")
    test, Y_test = load_goemotions_split("test")
    return (train["text"].tolist(), Y_train), (validation["text"].tolist(), Y_val), (test["text"].tolist(), Y_test)


# Thresholds and metrics

def tune_thresholds(Y_val, P_val, grid=np.arange(0.05, 0.96, 0.05)):
    """Pick, for each label j, the threshold t_j that maximizes F1 on the validation set."""
    thresholds = np.full(Y_val.shape[1], 0.5)
    for j in range(Y_val.shape[1]):
        scores = [f1_score(Y_val[:, j], P_val[:, j] >= t, zero_division=0) for t in grid]
        if max(scores) > 0:
            thresholds[j] = grid[int(np.argmax(scores))]
    return thresholds


def apply_thresholds(P, thresholds):
    """Binary predictions. An example with no label above its threshold gets its top label."""
    predicted = (P >= thresholds).astype(int)
    empty = predicted.sum(axis=1) == 0
    predicted[empty, P[empty].argmax(axis=1)] = 1
    return predicted


def evaluate(Y_true, P, thresholds):
    Y_pred = apply_thresholds(P, thresholds)
    per_label = f1_score(Y_true, Y_pred, average=None, zero_division=0)
    return {
        "micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(Y_true, Y_pred, average="weighted", zero_division=0),
        "micro_precision": precision_score(Y_true, Y_pred, average="micro", zero_division=0),
        "micro_recall": recall_score(Y_true, Y_pred, average="micro", zero_division=0),
        "macro_precision": precision_score(Y_true, Y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(Y_true, Y_pred, average="macro", zero_division=0),
        "hamming_loss": hamming_loss(Y_true, Y_pred),
        "exact_match": float((Y_true == Y_pred).all(axis=1).mean()),
        "per_label_f1": dict(zip(GOEMOTIONS_LABELS, per_label.round(4).tolist())),
    }


def time_inference(predict_fn, texts, repeats=1):
    start = time.perf_counter()
    for _ in range(repeats):
        predict_fn(texts)
    seconds = (time.perf_counter() - start) / repeats
    return 1000 * seconds / len(texts)


def save_results(name, P_val, P_test, Y_val, Y_test, thresholds, extra):
    """Write metrics, thresholds and raw probabilities so notebooks never retrain."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PREDICTIONS_DIR / f"{name}_val.npy", P_val.astype(np.float16))
    np.save(PREDICTIONS_DIR / f"{name}_test.npy", P_test.astype(np.float16))
    result = {
        "model": name,
        "thresholds": dict(zip(GOEMOTIONS_LABELS, thresholds.round(2).tolist())),
        "validation": evaluate(Y_val, P_val, thresholds),
        "test": evaluate(Y_test, P_test, thresholds),
        "test_at_0.5": evaluate(Y_test, P_test, np.full(len(GOEMOTIONS_LABELS), 0.5)),
        **extra,
    }
    (METRICS_DIR / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"{name}: test micro F1 {result['test']['micro_f1']:.3f}, macro F1 {result['test']['macro_f1']:.3f}")
    return result


# Model 1: TF-IDF + one logistic regression per label

def train_baseline(config):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = load_splits(config["train_rows"])
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100_000)
    start = time.perf_counter()
    V_train = vectorizer.fit_transform(X_train)

    # C is the inverse regularization strength. We pick it by validation macro F1.
    best = None
    for C in [1.0, 4.0, 10.0]:
        classifier = OneVsRestClassifier(LogisticRegression(C=C, max_iter=1000, solver="liblinear"))
        classifier.fit(V_train, Y_train)
        P_val = classifier.predict_proba(vectorizer.transform(X_val))
        thresholds = tune_thresholds(Y_val, P_val)
        score = evaluate(Y_val, P_val, thresholds)["macro_f1"]
        print(f"C={C}: validation macro F1 {score:.3f}")
        if best is None or score > best[0]:
            best = (score, C, classifier, P_val, thresholds)
    _, C, classifier, P_val, thresholds = best
    train_seconds = time.perf_counter() - start

    def predict(texts):
        return classifier.predict_proba(vectorizer.transform(texts))

    P_test = predict(X_test)
    out_dir = MODELS_DIR / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, out_dir / "tfidf_logreg.joblib")
    save_thresholds("baseline", thresholds)
    return save_results("baseline", P_val, P_test, Y_val, Y_test, thresholds, {
        "hyperparameters": {"C": C, "ngram_range": [1, 2], "min_df": 2, "max_features": 100_000},
        "train_seconds": round(train_seconds, 1),
        "inference_ms_per_text": round(time_inference(predict, X_test), 4),
    })


# Model 2: word embeddings + BiLSTM

TOKEN_PATTERN = re.compile(r"[a-z0-9']+|[!?.,:;()]|[^\sa-z0-9]")


def tokenize(text):
    """Lowercase word tokens. Punctuation and emoji stay as tokens because they carry emotion."""
    return TOKEN_PATTERN.findall(text.lower())


def build_vocab(texts, min_count=2):
    counts = Counter(token for text in texts for token in tokenize(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, count in counts.most_common():
        if count >= min_count:
            vocab[token] = len(vocab)
    return vocab


def encode(texts, vocab, max_len=64):
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, text in enumerate(texts):
        tokens = [vocab.get(token, 1) for token in tokenize(text)][:max_len]
        ids[i, :len(tokens)] = tokens
    return torch.tensor(ids)


class BiLSTMClassifier(torch.nn.Module):
    """Embedding -> BiLSTM -> max pooling over time -> linear layer with 28 logits."""

    def __init__(self, vocab_size, num_labels, embedding_dim=128, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = torch.nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = torch.nn.Dropout(dropout)
        self.output = torch.nn.Linear(2 * hidden_dim, num_labels)

    def forward(self, token_ids):
        mask = (token_ids != 0).unsqueeze(-1)
        states, _ = self.lstm(self.embedding(token_ids))
        # Padding positions get -inf so max pooling ignores them.
        pooled = states.masked_fill(~mask, float("-inf")).max(dim=1).values
        pooled = torch.nan_to_num(pooled, neginf=0.0)
        return self.output(self.dropout(pooled))


def predict_in_batches(model_fn, inputs, batch_size=256):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            outputs.append(torch.sigmoid(model_fn(inputs[start:start + batch_size])).float().cpu())
    return torch.cat(outputs).numpy()


def train_bilstm(config):
    set_seed()
    device = get_device()
    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = load_splits(config["train_rows"])
    vocab = build_vocab(X_train)
    T_train, T_val = encode(X_train, vocab), encode(X_val, vocab)
    y_train = torch.tensor(Y_train)
    y_val = torch.tensor(Y_val)

    model = BiLSTMClassifier(len(vocab), len(GOEMOTIONS_LABELS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history, best_state, best_val_loss = [], None, float("inf")
    start = time.perf_counter()
    for epoch in range(1, config["bilstm_epochs"] + 1):
        model.train()
        order = torch.randperm(len(T_train))
        epoch_loss = 0.0
        for batch_start in range(0, len(order), 64):
            index = order[batch_start:batch_start + 64]
            logits = model(T_train[index].to(device))
            loss = loss_fn(logits, y_train[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(index)
        model.eval()
        with torch.no_grad():
            val_logits = torch.cat([model(T_val[i:i + 512].to(device)) for i in range(0, len(T_val), 512)])
            val_loss = loss_fn(val_logits, y_val.to(device)).item()
        history.append({"epoch": epoch, "train_loss": epoch_loss / len(T_train), "val_loss": val_loss})
        print(history[-1])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()

    def predict(texts):
        return predict_in_batches(lambda batch: model(batch.to(device)), encode(texts, vocab))

    P_val, P_test = predict(X_val), predict(X_test)
    thresholds = tune_thresholds(Y_val, P_val)
    out_dir = MODELS_DIR / "bilstm"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "bilstm.pt")
    (out_dir / "vocab.json").write_text(json.dumps(vocab))
    save_thresholds("bilstm", thresholds)
    pd.DataFrame(history).to_csv(METRICS_DIR / "bilstm_history.csv", index=False)
    return save_results("bilstm", P_val, P_test, Y_val, Y_test, thresholds, {
        "hyperparameters": {"embedding_dim": 128, "hidden_dim": 128, "dropout": 0.3, "lr": 2e-3,
                            "batch_size": 64, "max_len": 64, "vocab_size": len(vocab),
                            "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1)},
        "history": history,
        "train_seconds": round(train_seconds, 1),
        "inference_ms_per_text": round(time_inference(predict, X_test), 4),
        "device": str(device),
    })


# Model 3: fine-tuned transformer

def transformer_predict_fn(model, tokenizer, device, max_len=64, batch_size=64):
    def predict(texts):
        outputs = []
        model.eval()
        with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
            for start in range(0, len(texts), batch_size):
                batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                  max_length=max_len, return_tensors="pt").to(device)
                outputs.append(torch.sigmoid(model(**batch).logits).float().cpu())
        return torch.cat(outputs).numpy()
    return predict


def train_transformer(config, pretrained="roberta-base", lr=3e-5, batch_size=32, grad_accumulation=1,
                      class_weighting=False, tokenizer_name=None, mixed_precision=True, epochs=None, seed=SEED,
                      optimizer_name="adamw", name=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    device = get_device()
    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = load_splits(config["train_rows"])
    # DeBERTa-v3's spm.model fails to load in transformers 5; a repo with the same vocabulary works.
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or pretrained)
    # Load fp32 weights: transformers 5 keeps a checkpoint's stored dtype, and DeBERTa-v3 is stored in fp16,
    # which overflows to NaN once AdamW updates the weights.
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained, dtype=torch.float32, num_labels=len(GOEMOTIONS_LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(GOEMOTIONS_LABELS)), label2id={l: i for i, l in enumerate(GOEMOTIONS_LABELS)},
    ).to(device)

    epochs = epochs or config["transformer_epochs"]
    steps = epochs * int(np.ceil(len(X_train) / (batch_size * grad_accumulation)))
    if optimizer_name == "adamw8bit":
        # 8-bit optimizer states let 300M+ parameter models fit in 6 GB of GPU memory.
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    # bf16 needs no loss scaling. Older GPUs fall back to fp16 with a GradScaler.
    # DeBERTa-v3 overflows to NaN under autocast, so it trains with mixed_precision=False (full fp32).
    amp_enabled = device.type == "cuda" and mixed_precision
    use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(enabled=amp_enabled and not use_bf16)
    pos_weight = None
    if class_weighting:
        # Rare labels get a larger positive weight: sqrt(negatives / positives), capped at 10.
        positives = Y_train.sum(axis=0).clip(min=1)
        pos_weight = torch.tensor(np.clip(np.sqrt((len(Y_train) - positives) / positives), 1, 10), dtype=torch.float32).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    y_train, y_val = torch.tensor(Y_train), torch.tensor(Y_val)

    def batch_loss(texts, labels):
        batch = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(**batch).logits
        return loss_fn(logits.float(), labels.to(device))

    history, best_val_loss = [], float("inf")
    name = name or "transformer_" + pretrained.split("/")[-1].replace("-", "_").lower() + ("_weighted" if class_weighting else "")
    out_dir = MODELS_DIR / name
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(X_train)).tolist()
        epoch_loss = 0.0
        for step, batch_start in enumerate(range(0, len(order), batch_size)):
            index = order[batch_start:batch_start + batch_size]
            loss = batch_loss([X_train[i] for i in index], y_train[index])
            scaler.scale(loss / grad_accumulation).backward()
            if (step + 1) % grad_accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            epoch_loss += loss.item() * len(index)
        model.eval()
        with torch.no_grad():
            total = sum(batch_loss(X_val[i:i + 128], y_val[i:i + 128]).item() * len(X_val[i:i + 128])
                        for i in range(0, len(X_val), 128))
            val_loss = total / len(X_val)
        history.append({"epoch": epoch, "train_loss": epoch_loss / len(X_train), "val_loss": float(val_loss)})
        print(history[-1], f"{time.perf_counter() - start:.0f}s")
        if not np.isfinite(val_loss):
            raise RuntimeError("Loss became NaN; retry with --no-mixed-precision or a lower learning rate.")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
    train_seconds = time.perf_counter() - start

    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    predict = transformer_predict_fn(model, tokenizer, device)
    P_val, P_test = predict(X_val), predict(X_test)
    thresholds = tune_thresholds(Y_val, P_val)
    save_thresholds(name, thresholds)
    pd.DataFrame(history).to_csv(METRICS_DIR / f"{name}_history.csv", index=False)
    return save_results(name, P_val, P_test, Y_val, Y_test, thresholds, {
        "hyperparameters": {"pretrained": pretrained, "lr": lr, "batch_size": batch_size,
                            "grad_accumulation": grad_accumulation, "epochs": epochs, "max_len": 64,
                            "precision": ("bf16" if use_bf16 else "fp16") if amp_enabled else "fp32",
                            "class_weighting": class_weighting, "seed": seed, "optimizer": optimizer_name,
                            "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1)},
        "history": history,
        "train_seconds": round(train_seconds, 1),
        "inference_ms_per_text": round(time_inference(predict, X_test), 4),
        "device": str(device),
    })


REFERENCE_MODEL = "SamLowe/roberta-base-go_emotions"


def evaluate_reference():
    """Evaluate the published SamLowe model. We did not train it; it is a reference point only."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = get_device()
    _, (X_val, Y_val), (X_test, Y_test) = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(REFERENCE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(REFERENCE_MODEL).to(device)
    # Reorder the model's outputs to our label order in case the two differ.
    order = [model.config.label2id[label] for label in GOEMOTIONS_LABELS]
    base_predict = transformer_predict_fn(model, tokenizer, device)

    def predict(texts):
        return base_predict(texts)[:, order]

    P_val, P_test = predict(X_val), predict(X_test)
    thresholds = tune_thresholds(Y_val, P_val)
    if order == list(range(len(GOEMOTIONS_LABELS))):
        # Same label order as ours, so a local copy loads with load_emotion_model like our models.
        model.save_pretrained(MODELS_DIR / "reference_samlowe")
        tokenizer.save_pretrained(MODELS_DIR / "reference_samlowe")
        save_thresholds("reference_samlowe", thresholds)
    return save_results("reference_samlowe", P_val, P_test, Y_val, Y_test, thresholds, {
        "source": f"https://huggingface.co/{REFERENCE_MODEL}",
        "note": "Pretrained by a third party on the GoEmotions train split. Not trained in this project.",
        "train_seconds": None,
        "inference_ms_per_text": round(time_inference(predict, X_test), 4),
        "device": str(device),
    })


def save_thresholds(name, thresholds):
    path = MODELS_DIR / name / "thresholds.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(zip(GOEMOTIONS_LABELS, thresholds.round(2).tolist())), indent=2))


# Inference: load a saved model once and return a predict function

def load_emotion_model(kind, model_dir=None, device=None):
    """Return (predict_fn, thresholds). predict_fn maps a list of texts to an (n, 28) array."""
    model_dir = Path(model_dir or MODELS_DIR / kind)
    thresholds = json.loads((model_dir / "thresholds.json").read_text())
    thresholds = np.array([thresholds[label] for label in GOEMOTIONS_LABELS])
    device = torch.device(device) if device else get_device()

    if kind == "baseline":
        import joblib
        bundle = joblib.load(model_dir / "tfidf_logreg.joblib")
        return (lambda texts: bundle["classifier"].predict_proba(bundle["vectorizer"].transform(texts))), thresholds

    if kind == "bilstm":
        vocab = json.loads((model_dir / "vocab.json").read_text())
        model = BiLSTMClassifier(len(vocab), len(GOEMOTIONS_LABELS))
        model.load_state_dict(torch.load(model_dir / "bilstm.pt", map_location=device))
        model.to(device).eval()
        return (lambda texts: predict_in_batches(lambda b: model(b.to(device)), encode(texts, vocab))), thresholds

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    return transformer_predict_fn(model, tokenizer, device), thresholds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "bilstm", "transformer", "reference"], required=True)
    parser.add_argument("--mode", choices=list(CONFIGS), default="full")
    parser.add_argument("--pretrained", default="roberta-base")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--class-weighting", action="store_true", help="weight rare labels in the BCE loss")
    parser.add_argument("--tokenizer", default=None, help="load the tokenizer from another repo with the same vocabulary")
    parser.add_argument("--no-mixed-precision", action="store_true", help="train in full fp32")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default="adamw")
    parser.add_argument("--name", default=None, help="model directory name under models/")
    args = parser.parse_args()
    config = CONFIGS[args.mode]
    set_seed()
    if args.model == "baseline":
        train_baseline(config)
    elif args.model == "bilstm":
        train_bilstm(config)
    elif args.model == "transformer":
        train_transformer(config, args.pretrained, args.lr, args.batch_size, args.grad_accumulation,
                          args.class_weighting, args.tokenizer, not args.no_mixed_precision, args.epochs, args.seed,
                          args.optimizer, args.name)
    else:
        evaluate_reference()
