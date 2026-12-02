# Florify

Florify reads a message, works out what the sender wants to say, and returns a bouquet: flowers, colors and stem counts, each one explained with a cited meaning from documented floriography.

Example request:

```bash
curl -s localhost:8000/v1/bouquets/generate -H 'Content-Type: application/json' \
  -d '{"text": "I really appreciate everything she has done for me. She makes me happy, and I want to show her how much I care without being too romantic.", "budget": 40}'
```

Real output from the deployed model (abridged):

```text
Intent: Express gratitude and admiration for thank you
  5 x Pink Rose: documented as 'gentleness' (Old Farmer's Almanac); 'gratitude' (Clemson HGIC); 'appreciation' (Society of American Florists).
      Why: Carries your intended admiration (66% of the bouquet's admiration), gratitude (40% of the bouquet's gratitude), joy (93% of the bouquet's joy).
           Its documented meanings fit admiration and thank you occasions. Serves as a focal flower. Gets 5 of 12 stems because it matches the main emotions most closely.
  5 x Pink Carnation: documented as 'mother's undying love and gratitude' (Clemson HGIC); 'gratitude' (Society of American Florists).
  1 x Jasmine: documented as 'amiability' (Greenaway 1884); 'grace and elegance' (Society of American Florists).
  1 x Coral Rose: documented as 'friendship', 'modesty', 'sympathy' (Old Farmer's Almanac).
Why this bouquet: The bouquet aims to express gratitude (27%), admiration (21%), caring (19%), joy (12%).
  The chosen stems deliver gratitude (27%), admiration (22%), caring (19%), love (14%).
  Also ranked high but left out: Camellia, Stock, White Lily.
Emotional alignment: 0.89 | demonstration price: CAD 33.50
```

Each flower in the API response carries:

- `explanation`: the documented meanings behind the choice, with their sources
- `why_chosen`: which of your intended emotions the flower carries and the flower's share of the bouquet total for each, the occasions its meanings fit, its role (focal, secondary, filler, greenery), and the reason for its stem count
- `reasoning`: the same facts as structured data

The bouquet also has a `reasoning` summary comparing the emotion mix aimed for with the mix delivered, and naming strong candidates left out.

## Results

Emotion classification on the GoEmotions test set (5,427 comments, 28 labels). Thresholds tuned per label on validation; the test set was used once.

| Model | Val macro F1 | Test micro F1 | Test macro F1 | Train time |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.477 | 0.540 | 0.454 | 13 s (CPU) |
| BiLSTM | 0.464 | 0.559 | 0.448 | 30 s |
| DistilRoBERTa | 0.489 | 0.594 | 0.473 | 5.2 min |
| RoBERTa-base | 0.494 | 0.598 | 0.472 | 9.0 min |
| **RoBERTa-base, class-weighted loss (deployed)** | **0.558** | **0.602** | **0.538** | 9.0 min |
| SamLowe RoBERTa (third-party reference, not trained here) | 0.531 | 0.599 | 0.509 | n/a |

GPU: RTX 3060 Laptop, 6 GB. The GoEmotions paper reports macro F1 0.46 for BERT. Class weighting lifted `grief` from F1 0.00 to 0.50.

Bouquets on 44 author-written scenarios (automatic proxy metrics, no human ratings):

| Method | Alignment (NLP vectors) | Occasion fit | Inappropriate stems | All constraints met |
|---|---|---|---|---|
| Random | 0.183 | 0.239 | 15.3% | 48% |
| Rule-based (occasion tags) | 0.243 | 0.909 | 8.5% | 89% |
| Hybrid ranking, even split | 0.292 | 0.858 | 1.1% | 59% |
| Hybrid + CP-SAT (deployed) | 0.284 | 0.820 | 1.5% | 100% |

Hybrid + CP-SAT beats random (p < 0.001) and rule-based (p = 0.002) alignment. The optimizer includes an occasion term tuned on 22 separate development scenarios; the term raised occasion fit from 0.72 to 0.82 (bereavement from 0.58 to 1.00) for 0.02 less alignment. See notebook 09.

API latency (44 requests per endpoint, `POST /v1/bouquets/generate`): mean 44 ms and P95 76 ms on GPU, mean 60 ms and P95 89 ms on CPU. Startup 4 s. Process memory 1.2 GB.

## How the pipeline works

```text
text
 -> emotion classifier            e = f(T) in [0,1]^28        (fine-tuned RoBERTa, GoEmotions labels)
 -> intent rules                  target vector for the bouquet (sadness -> care, anger dropped, occasion added)
 -> flower ranking                cosine(target, f_i) + semantic similarity + occasion fit - penalties
 -> CP-SAT optimizer              integer stems x_i under size, budget, stock, color and diversity limits
 -> JSON with cited explanations
```

| Stage | Code | Notebook |
|---|---|---|
| Data collection | `src/data_collection.py` | `01_data_collection` |
| Cleaning and EDA | `src/preprocessing.py` | `02_exploratory_analysis` |
| TF-IDF + logistic regression | `src/emotion_classifier.py` | `03_baseline_model` |
| BiLSTM | `src/emotion_classifier.py` | `04_neural_network` |
| Transformers and comparison | `src/emotion_classifier.py` | `05_transformer` |
| Flower emotion vectors | `src/recommender.py` | `06_flower_representation` |
| Intent and ranking | `src/intent.py`, `src/recommender.py` | `07_recommendation` |
| Greedy and CP-SAT | `src/optimizer.py` | `08_bouquet_optimization` |
| Bouquet evaluation and benchmarks | `src/evaluation.py`, `src/benchmark.py` | `09_evaluation` |
| End-to-end pipeline | `src/pipeline.py` | |
| REST API | `app.py` | |

Full write-up with equations, design choices, alternatives and limitations: [`docs/report.md`](docs/report.md).

## Data

| Source | Use | License or status |
|---|---|---|
| [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (Demszky et al., 2020) | emotion training data, official splits | Apache 2.0 |
| Greenaway, *Language of Flowers* (1884), [Gutenberg #31591](https://www.gutenberg.org/ebooks/31591) | Victorian meanings | public domain |
| Dumont, *The Language of Flowers* (1852), [Gutenberg #71779](https://www.gutenberg.org/ebooks/71779) | Victorian meanings | public domain |
| [Iowa State Extension](https://yardandgarden.extension.iastate.edu/how-to/flowers-and-their-meanings-language-flowers), [Illinois Extension](https://extension.illinois.edu/blogs/ilriverhort/2014-01-10-meaning-flowers), [Clemson HGIC](https://hgic.clemson.edu/the-secret-language-of-flowers-for-valentines-day/) | modern meanings with colors | copyrighted pages, short facts cited, HTML not redistributed |
| [Society of American Florists](https://safnow.org/aboutflowers/meanings-of-flowers/), [Old Farmer's Almanac](https://www.almanac.com/flower-meanings-language-flowers) | modern meanings with colors | same as above |
| [Bouquet caption sample](https://huggingface.co/datasets/username13579/flower-bouquet-caption-dataset-sample) | bouquet size sanity check | Hugging Face dataset |

Every web source allowed scraping in its `robots.txt` at collection time. The script stores raw HTML under `data/raw/web/` (ignored by git) and parsed records in `data/raw/flower_meanings_raw.csv`.

Hand-written project files, all labeled as such:

- `data/raw/manual/bouquet_catalog.csv`: 72 bouquet flowers with aliases, scientific names, roles and **demonstration prices** (no real price data was available).
- `data/raw/manual/symbolism_rules.json`: meaning-to-emotion and meaning-to-occasion rules.
- `data/raw/manual/evaluation_scenarios.csv`: 44 synthetic test messages.
- `data/raw/manual/dev_scenarios.csv`: 22 separate synthetic messages, used only to tune the optimizer's occasion weight.
- `data/raw/manual/flower_validation.csv`, `difficult_cases.csv`, `emotion_descriptions.json`.
- `data/raw/manual/codex_phrase_labels.csv`: emotion labels for the 357 meaning phrases, proposed offline by Codex as a second annotator. Codex saw only the phrase text (prompt and schema in `docs/`). The API never calls Codex. On the 32-flower check: rules 0.94 top-1, rules and Codex averaged 0.91, Codex alone 0.78.

## Run locally

Python 3.12 or newer. A CUDA GPU with 6 GB is enough for training; inference also runs on CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Data (downloads everything, about a minute)
python -m src.data_collection
python -m src.preprocessing

# 2. Models. --mode quick trains on 4,000 rows to check the code in a minute.
python -m src.emotion_classifier --model baseline
python -m src.emotion_classifier --model bilstm
python -m src.emotion_classifier --model transformer --pretrained distilroberta-base
python -m src.emotion_classifier --model transformer --pretrained roberta-base --lr 2e-5
python -m src.emotion_classifier --model transformer --pretrained roberta-base --lr 2e-5 --class-weighting
python -m src.emotion_classifier --model reference

# 3. Inference artifacts: manifest (picks the best model by validation macro F1), flower vectors
python -m src.pipeline --build-manifest
python -m src.recommender

# 4. Evaluate, benchmark, test
python -m src.evaluation
python -m src.benchmark --device cuda
pytest -q

# 5. Serve
uvicorn app:app --host 0.0.0.0 --port 8000
```

Smaller GPUs: add `--batch-size 16 --grad-accumulation 2`. Google Colab or Kaggle: clone the repo, run the same commands in a cell with `!`.

Model weights are not in git (they total about 1.3 GB). They live in the private Hugging Face repo `imranakki/florify-models`. With access, skip training:

```bash
hf auth login                              # once, with a token allowed to read the repo
python -m src.download_models              # deployed model only (480 MB)
python -m src.download_models --all        # every trained model plus the SamLowe reference
```

Without access, steps 2 and 3 recreate them.

### Configuration

Copy `.env.example` to `.env` or export the variables:

| Variable | Meaning |
|---|---|
| `FLORIFY_DEVICE` | `cpu`, `cuda`, or empty for automatic |
| `FLORIFY_MODEL` | override the manifest model, for example `reference_samlowe` or `baseline` |
| `FLORIFY_MAX_TEXT_LENGTH` | longest accepted message, default 1000 characters |
| `HF_HUB_OFFLINE` | `1` to stop Hugging Face network calls after the first run |

## Docker

```bash
# CPU
docker build -t florify .
docker run -p 8000:8000 florify

# NVIDIA GPU (needs the NVIDIA container toolkit)
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu130 -t florify:gpu .
docker run --gpus all -e FLORIFY_DEVICE=cuda -p 8000:8000 florify:gpu
```

Build after training: the image copies `models/` and needs only the deployed model folder, the flower artifacts and the manifest. The CPU image is 3.2 GB (PyTorch plus the 480 MB model) and starts offline in about 2.5 s.

## API

Swagger UI: `http://localhost:8000/docs`. OpenAPI schema: `/openapi.json`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | status, loaded model, startup time |
| POST | `/v1/emotions` | 28 emotion probabilities and the labels above their tuned thresholds |
| POST | `/v1/flowers/recommend` | ranked flowers with score parts and cited explanations |
| POST | `/v1/bouquets/generate` | optimized bouquet (main endpoint) |
| GET | `/v1/flowers` | flower table, filter by `name`, `color`, `occasion` |
| GET | `/v1/flowers/{id}` | one flower, 404 if unknown |
| GET | `/v1/model/info` | manifest: model, version, labels, thresholds, metrics, dataset hash |

`POST /v1/bouquets/generate` needs only `text`. Optional fields: `occasion`, `relationship`, `romantic_intensity`, `budget`, `currency`, `total_stems` (1 to 100, default 12), `preferred_colors`, `excluded_flowers`, `solver` (`cpsat` or `greedy`), `method`, `max_colors`, `min_flowers`, `max_per_flower`.

Status codes: 200 on success, 422 for invalid input (empty or whitespace text, text over the limit, negative budget, unknown occasion, unknown fields) and for constraints no bouquet satisfies (the body explains why), 404 for an unknown flower id.

Python client:

```python
import requests

response = requests.post("http://localhost:8000/v1/bouquets/generate", json={
    "text": "I'm sad that she lost someone, and I want to comfort her.",
    "budget": 40, "total_stems": 12,
})
for flower in response.json()["bouquet"]["flowers"]:
    print(flower["quantity"], flower["color"], flower["name"], "|", flower["explanation"])
```

Prices: the response always has `"estimated_price": null` and a warning, because no real price data exists. `demo_price_total` shows the demonstration total used for the budget check.

Privacy: the API does not log or store request text. Uvicorn access logs contain only the method, path and status.

## Tests

`pytest -q` runs 45 tests: preprocessing and parsers, intent rules, recommender scoring and exclusions, optimizer hard constraints for both solvers, API endpoints including invalid input, and end-to-end runs checking every cited meaning exists in the flower table.

## Limitations

- 136 flower and color combinations, below the target of 200: no further reliable structured source was found, and no rows were invented.
- Flower meanings come from Victorian English and modern North American sources. Other cultures read flowers differently (white flowers signal mourning in parts of East Asia).
- Flower emotion vectors come from hand-written rules, checked on 32 flowers by the same author who wrote the rules. No florist validated them.
- Prices and stock are demonstration values.
- Intent rules miss sarcasm, paraphrase and long-range negation, and only read English.
- Bouquet quality is measured with automatic proxy metrics only. The human rating form in `results/human_evaluation/` is ready, but no ratings were collected.
