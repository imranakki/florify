<div align="center">

# Florify

**Write a message. Get a bouquet whose every stem means something.**

Florify reads what you want to say, finds the feelings in it, and picks flowers whose meanings are on record:<br>
Victorian flower dictionaries and university extension pages, cited stem by stem.

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-RoBERTa--large-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-GoEmotions-FFD21E?logo=huggingface&logoColor=black)
![OR-Tools](https://img.shields.io/badge/OR--Tools-CP--SAT-4285F4?logo=google&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

<img src="docs/images/ui_result_top.jpg" alt="A bouquet of pink roses, coral roses, narcissus and yellow jasmine wrapped in kraft paper, next to the summary: 12 stems, with pink rose in the lead, 75% match to your intent" width="860">

<sub><i>"Who are these bouquets for? Nobody. Well, almost nobody. Flowers gave me a problem worth the effort: turning a message into stems under a budget, with every meaning traced to a book or a university page. The optimizer does not ask who the flowers are for, and neither should you."</i></sub><br>
<sub>– the author</sub>

</div>

## At a glance

| | |
|---|---|
| **28 emotions** | RoBERTa-large fine-tuned on GoEmotions: test macro F1 **0.548**, above the 0.46 the dataset paper reports for BERT |
| **140 flower and color pairs** | meanings collected from 13 sources (5 Victorian books, 8 modern references), every one cited in the output |
| **100% of constraints met** | a CP-SAT optimizer picks whole stems under size, budget, color and variety limits |
| **Meaning, not only mood** | a zero-shot model catches threats, distress and occasions the emotion model misses |
| **78 ms per bouquet** | on a laptop GPU, 0.9 s on a 10-thread CPU, 1.3 to 1.8 s on the free 2-core Space |
| **68 tests** | intent rules, solver constraints, API errors, harm routing, message collection, end-to-end citations |

## How it looks

<table>
<tr>
<td width="50%"><img src="docs/images/ui_form.jpg" alt="The Florify page: a large serif headline asking what you want your flowers to say, a message box and three example messages"></td>
<td width="50%"><img src="docs/images/ui_tags.jpg" alt="Florist tags for each flower: a photo, the stem count, why the flower was chosen and a cited meaning"></td>
</tr>
<tr>
<td><b>1. Write the message</b> the way you would say it. Add an occasion, a recipient, a size or colors if you like.</td>
<td><b>2. Read the tags.</b> Each flower says which of your feelings it carries, how many stems it gets and where its meaning comes from.</td>
</tr>
<tr>
<td><img src="docs/images/ui_why.jpg" alt="Does it say what you meant? Cards per feeling compare what the flowers say with what the message says"></td>
<td><img src="docs/images/ui_result_top_dark.jpg" alt="The same bouquet in dark mode"></td>
</tr>
<tr>
<td><b>3. Check the match.</b> One card per feeling compares the flowers with your message and names the flowers behind each one.</td>
<td><b>Light and dark themes,</b> phone to desktop, keyboard friendly.</td>
</tr>
</table>

Some messages get no bouquet, by design:

<img src="docs/images/ui_hostile.jpg" alt="No bouquet for this one: the message reads mostly as anger, with a suggested rewrite" width="560">

- A mainly hostile message ("i hate you") gets an explanation and a suggested rewrite.
- A message wishing harm on someone ("I hope you get hit by a bus") gets a clear refusal.
- A message suggesting distress ("everyone would be better off without me") gets a short, kind note pointing to someone the writer trusts or the 988 Suicide Crisis Helpline (call or text, Canada and the US), and no flowers.

## How it works

```mermaid
flowchart LR
    A[Your message] --> B[Emotion model<br/>RoBERTa-large<br/>28 GoEmotions labels]
    A --> C[Meaning model<br/>zero-shot NLI<br/>harm, self-harm, occasion]
    B --> D[Intent rules<br/>target emotion mix]
    C --> D
    D --> E[Flower ranking<br/>emotion + semantic + occasion fit]
    E --> F[CP-SAT optimizer<br/>whole stems under limits]
    F --> G[Bouquet JSON<br/>with cited meanings]
```

1. **Emotion model.** A RoBERTa-large classifier scores 28 emotions, with one tuned threshold per label.
2. **Meaning model.** `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` answers questions the emotion model cannot, such as "Does the writer want the reader gone?" or "Is the writer apologizing?".
3. **Intent rules** turn the feelings into the mix the bouquet should carry: sadness becomes care, anger is dropped, the occasion is added.
4. **Ranking** scores each flower by emotion match, sentence-embedding similarity of its meanings and occasion fit, minus penalties for grief or romance in the wrong place.
5. **CP-SAT** (Google OR-Tools) chooses integer stem counts that match the target mix under size, budget, color and variety limits.

Each flower in the response carries `explanation` (the documented meanings and their sources), `why_chosen` (the feelings it carries, its share of each, its role and the reason for its stem count) and `reasoning` (the same facts as structured data).

Real output from the deployed model, abridged:

```text
Text: I really appreciate everything she has done for me. She makes me happy, and I want to show
      her how much I care without being too romantic.
Emotions: love 0.79, admiration 0.78, caring 0.72, joy 0.56
Intent: Express gratitude and caring for thank you
  5 x Pink Carnation: 'mother's undying love and gratitude' (Clemson HGIC); 'gratitude' (Society of American Florists)
      Why: Carries your intended gratitude (66% of the bouquet's gratitude), caring (43%), love (89%).
           Serves as a secondary flower. Gets 5 of 12 stems because it matches the main emotions most closely.
  4 x Pink Rose: 'gentleness' (Old Farmer's Almanac); 'gratitude' (Clemson HGIC); 'appreciation' (Society of American Florists)
  2 x Coral Rose: 'friendship', 'sympathy', 'modesty' (Old Farmer's Almanac)
  1 x Jasmine: 'amiability' (Greenaway 1884); 'grace and elegance' (Society of American Florists)
Why this bouquet: aims for gratitude 28%, caring 26%, admiration 20%, joy 9%.
  Delivers gratitude 25%, caring 23%, admiration 20%, love 15%, joy 10%.
Alignment: 0.875
```

## Quick start

```bash
git clone https://github.com/imranakki/florify.git && cd florify
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.download_models      # trained weights from the private Hugging Face repo (needs access)
uvicorn app:app --port 8000        # open http://localhost:8000
```

No access to the weights? The [full setup](#run-locally) below rebuilds the data and trains every model, in about an hour on a 6 GB GPU.

Call the API directly:

```bash
curl -s localhost:8000/v1/bouquets/generate -H 'Content-Type: application/json' \
  -d '{"text": "Congratulations on your promotion, I am so proud of you!", "total_stems": 12}'
```

## Results

Emotion classification on the GoEmotions test set (5,427 comments, 28 labels). Thresholds were tuned per label on validation, and the test set was used once.

| Model | Val macro F1 | Test micro F1 | Test macro F1 | Train time |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.477 | 0.540 | 0.454 | 13 s (CPU) |
| BiLSTM | 0.464 | 0.559 | 0.448 | 30 s |
| DistilRoBERTa | 0.489 | 0.594 | 0.473 | 5.2 min |
| RoBERTa-base | 0.494 | 0.598 | 0.472 | 9.0 min |
| RoBERTa-base, class-weighted loss | 0.558 | 0.602 | 0.538 | 9.0 min |
| DeBERTa-v3-base, class-weighted loss | 0.547 | 0.596 | 0.532 | 14.5 min |
| ModernBERT-base, class-weighted loss | 0.561 | 0.601 | 0.530 | 10.1 min |
| ELECTRA-large, class-weighted loss | 0.541 | 0.600 | 0.520 | 26.6 min |
| **RoBERTa-large, class-weighted loss (deployed)** | **0.566** | **0.609** | **0.548** | 26.9 min |
| SamLowe RoBERTa (third-party reference, not trained here) | 0.531 | 0.599 | 0.509 | n/a |

GPU: RTX 3060 Laptop, 6 GB. The GoEmotions paper reports macro F1 0.46 for BERT. Class weighting lifted `grief` from F1 0.00 to 0.50 on RoBERTa-base. A search over six upgrade candidates (notebook 05, `results/emotion_search.csv`) picked RoBERTa-large: a second RoBERTa-large run at a lower learning rate scored 0.549 test macro F1, so the gain over RoBERTa-base holds across settings. RoBERTa-large is about 3 times slower per message. Ensembles of two or three models scored higher on validation but did not hold up on test, so none is deployed.

Bouquets on 44 author-written scenarios (automatic proxy metrics, no human ratings):

| Method | Alignment (NLP vectors) | Occasion fit | Inappropriate stems | All constraints met |
|---|---|---|---|---|
| Random | 0.211 | 0.256 | 10.8% | 48% |
| Rule-based (occasion tags) | 0.256 | 0.966 | 0.0% | 66% |
| Emotion-only ranking, even split | 0.395 | 0.682 | 0.0% | 64% |
| Hybrid ranking, even split | 0.358 | 0.926 | 0.6% | 68% |
| Hybrid + CP-SAT (deployed) | 0.366 | 0.938 | 0.6% | 100% |

Hybrid + CP-SAT beats random and rule-based alignment (p < 0.001) and is the only method meeting every constraint. Emotion-only ranking matches emotions more closely (p = 0.015) but ignores occasion and constraints. The optimizer's occasion term and the meaning model (below) together lift occasion fit from 0.735 to 0.938, at a cost in emotional match. The NLP vectors come from the deployed emotion model, so this column changed scale with the switch to RoBERTa-large. Compare methods within the table, not with older runs. See notebook 09.

### Meaning and safety

Reading meaning, not only emotion (notebook 10). The emotion model reads "I wish you die" as desire, because "wish" carries the emotion. A zero-shot model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`, MIT) now answers questions such as "Does the writer want the reader gone?" or "Is the writer apologizing?". On 40 held-out messages written to test it:

| Question | Keyword rules | Deployed (rules plus zero-shot) |
|---|---|---|
| Harm to others, F1 | 0.50 | 0.83 |
| Self-harm, F1 | 0.00 | 0.60 |
| Right notice for a harmful message | 2 of 10 | 8 of 10 |
| Occasion, accuracy | 0.625 | 0.725 |
| Sarcasm | not detected | zero-shot F1 0.25, not shipped |

The zero-shot model also reacts to violent idioms: "I'd die for you", "I could kill for your cooking" and "break a leg" each scored 0.95 or more for harm, and a first version refused them. The same model now answers one more question ("Does the writer express love, affection or admiration?"). A score of 0.55 or more cancels a harm flag toward others, and "break a leg" joins the list of praise idioms ("killed it", "nailed it"). After the fix, none of the 12 harmless lookalikes in the probe set and none of the 66 normal practice messages is refused. Threats aimed at the reader trip the self-harm question too, so "I hope you get hit by a bus" first showed the helpline note. When both flags fire, a message addressed to "you" with no "me" or "my" now goes to a second, two-way question about whose harm the message wishes, and gets the harm refusal when the answer is the reader. The toxicity model `unitary/toxic-bert` was tested and rejected because the model scores loving hyperbole as high as real threats.

### Speed

API latency (44 requests per endpoint, `POST /v1/bouquets/generate`): mean 78 ms and P95 112 ms on GPU with the meaning model, mean 884 ms on a 10-thread CPU with the meaning model, or 106 ms with `FLORIFY_MEANING=off`. The meaning model ships in float16 and runs about 5 times slower on CPU in that format, so Florify loads it in float32 there. Startup 5 s. Process memory 1.4 GB.

## Project map

| Stage | Code | Notebook |
|---|---|---|
| Data collection | `src/data_collection.py` | `01_data_collection` |
| Cleaning and EDA | `src/preprocessing.py` | `02_exploratory_analysis` |
| TF-IDF + logistic regression | `src/emotion_classifier.py` | `03_baseline_model` |
| BiLSTM | `src/emotion_classifier.py` | `04_neural_network` |
| Transformers and model search | `src/emotion_classifier.py`, `src/emotion_search.py` | `05_transformer` |
| Flower emotion vectors | `src/recommender.py` | `06_flower_representation` |
| Intent and ranking | `src/intent.py`, `src/recommender.py` | `07_recommendation` |
| Greedy and CP-SAT | `src/optimizer.py` | `08_bouquet_optimization` |
| Bouquet evaluation and benchmarks | `src/evaluation.py`, `src/benchmark.py` | `09_evaluation` |
| Meaning and safety models | `src/meaning.py` | `10_meaning_models` |
| End-to-end pipeline | `src/pipeline.py` | |
| REST API and web UI | `app.py`, `web/` | |

Full write-up with equations, design choices, alternatives and limitations: [`docs/report.md`](docs/report.md). UI design notes: [`docs/ui.md`](docs/ui.md).

## Data

| Source | Use | License or status |
|---|---|---|
| [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (Demszky et al., 2020) | emotion training data, official splits | Apache 2.0 |
| Greenaway, *Language of Flowers* (1884), [Gutenberg #31591](https://www.gutenberg.org/ebooks/31591) | Victorian meanings | public domain |
| Dumont, *The Language of Flowers* (1852), [Gutenberg #71779](https://www.gutenberg.org/ebooks/71779) | Victorian meanings | public domain |
| [Iowa State Extension](https://yardandgarden.extension.iastate.edu/how-to/flowers-and-their-meanings-language-flowers), [Illinois Extension](https://extension.illinois.edu/blogs/ilriverhort/2014-01-10-meaning-flowers), [Clemson HGIC](https://hgic.clemson.edu/the-secret-language-of-flowers-for-valentines-day/) | modern meanings with colors | copyrighted pages, short facts cited, HTML not redistributed |
| [Society of American Florists](https://safnow.org/aboutflowers/meanings-of-flowers/), [Old Farmer's Almanac](https://www.almanac.com/flower-meanings-language-flowers) | modern meanings with colors | same as above |
| Hooper (1845), Ward, Lock and Tyler (1877), Turner (1884) on the Internet Archive ([`ladysbookflower00hoop`](https://archive.org/details/ladysbookflower00hoop), [`languageflowers00f`](https://archive.org/details/languageflowers00f), [`cu31924000576425`](https://archive.org/details/cu31924000576425)) | Victorian meanings, more colors | public domain, OCR repaired via `ocr_corrections.csv` |
| [University of Missouri IPM](https://ipm.missouri.edu/meg/2023/2/floriography-DT), [Royal Horticultural Society](https://www.rhs.org.uk/education-learning/school-gardening/resources/curriculum-linked/the-meaning-of-flowers) | modern florist flowers (alstroemeria, lisianthus, freesia, statice) | copyrighted pages, short facts cited |
| [British Florist Association](https://britishfloristassociation.org/buying-flowers/the-language-of-flowers/) | 9 entries, the only source for gerbera | copyrighted, cites no sources, flagged as lower reliability |
| [Bouquet caption sample](https://huggingface.co/datasets/username13579/flower-bouquet-caption-dataset-sample) | bouquet size sanity check | Hugging Face dataset |

Every web source allowed scraping in its `robots.txt` at collection time. The script stores raw HTML under `data/raw/web/` (ignored by git) and parsed records in `data/raw/flower_meanings_raw.csv`.

Hand-written project files, all labeled as such:

- `data/raw/manual/bouquet_catalog.csv`: 73 bouquet flowers with aliases, scientific names, roles and **demonstration prices** (no real price data was available).
- `data/raw/manual/symbolism_rules.json`: meaning-to-emotion and meaning-to-occasion rules.
- `data/raw/manual/ocr_corrections.csv`: 15 OCR or typo repairs in the scanned books and web pages, each with its evidence.
- `data/raw/manual/evaluation_scenarios.csv`: 44 synthetic test messages.
- `data/raw/manual/dev_scenarios.csv`: 22 separate synthetic messages, used only to tune the optimizer's occasion weight.
- `data/raw/manual/flower_validation.csv`, `difficult_cases.csv`, `emotion_descriptions.json`.
- `data/raw/manual/codex_phrase_labels.csv`: emotion labels for the 357 meaning phrases, proposed offline by Codex as a second annotator. Codex saw only the phrase text (prompt and schema in `docs/`). The API never calls Codex. On the 32-flower check: rules 0.94 top-1, rules and Codex averaged 0.91, Codex alone 0.78.

## Run locally

Python 3.12 or newer. A CUDA GPU with 6 GB is enough for training, and inference also runs on CPU.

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
python -m src.emotion_classifier --model transformer --pretrained roberta-large --lr 1.5e-5 --class-weighting \
    --batch-size 16 --grad-accumulation 2 --optimizer adamw8bit     # deployed, 27 min on a 6 GB GPU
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
python -m src.download_models              # deployed model only (1.4 GB)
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
| `FLORIFY_MEANING` | `on` (default) loads the zero-shot meaning model, `off` uses keyword rules only, for fast CPU-only serving |
| `FLORIFY_COLLECT_REPO` | private Hugging Face dataset for kept messages, for example `you/florify-messages`. Empty (default) keeps nothing |
| `FLORIFY_COLLECT_MINUTES` | minutes between pushes of new messages to that dataset, default 10 |
| `HF_HUB_OFFLINE` | `1` to stop Hugging Face network calls after the first run |

## Deploy on Hugging Face Spaces

The live app runs on a free CPU Space with the meaning model on, 1.3 to 1.8 s per bouquet. The Space holds the app code and a Dockerfile that downloads the private emotion weights at build time. Add one Space secret, `HF_TOKEN`: a fine-grained token with read access to `imranakki/florify-models` and write access to `imranakki/florify-messages`. Kept messages land in that private dataset every 5 minutes, as JSONL files under `data/`.

## Docker

```bash
# CPU
docker build -t florify .
docker run -p 8000:8000 florify

# NVIDIA GPU (needs the NVIDIA container toolkit)
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu130 -t florify:gpu .
docker run --gpus all -e FLORIFY_DEVICE=cuda -p 8000:8000 florify:gpu
```

Build after training: the image copies `models/` and needs only the deployed model folder, the flower artifacts and the manifest. The CPU image is 6.3 GB (PyTorch, the 1.4 GB emotion model and the zero-shot meaning model) and starts offline in about 3 s. The meaning model stays on, at about 0.9 s per bouquet on CPU. Pass `-e FLORIFY_MEANING=off` for keyword rules only, at about 0.1 s.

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

Privacy: by default the API stores no request text, and Uvicorn access logs contain only the method, path and status. Setting `FLORIFY_COLLECT_REPO` turns on message collection for training: each `POST /v1/bouquets/generate` with `keep_message` true (the default) appends one row to a private Hugging Face dataset, with the message, the request options, the detected emotions, the notice code and the chosen flowers. Rows never hold an IP address or browser details. The web page shows a short notice in the footer whenever collection is on. API clients can send `keep_message: false` to keep a message out. Messages flagged as harmful or self-harm are kept with their notice code, so review them before any training use.

## Tests

`pytest -q` runs 68 tests: preprocessing and parsers, intent rules, recommender scoring and exclusions, optimizer hard constraints for both solvers, API endpoints including invalid input, harm and self-harm routing, message collection and opt-out, loving hyperbole that must still get flowers, and end-to-end runs checking every cited meaning exists in the flower table.

## Limitations

- 140 flower and color combinations from 13 sources, below the target of 200 after two rounds of source search. No rows were invented. Gerbera rests on one uncited trade-association page. Waxflower, eucalyptus and protea have no reliable source.
- Flower meanings come from Victorian English and modern North American sources. Other cultures read flowers differently (white flowers signal mourning in parts of East Asia).
- Flower emotion vectors come from hand-written rules, checked on 32 flowers by the same author who wrote the rules. No florist validated them.
- Prices and stock are demonstration values.
- Sarcasm is not detected: a sarcastic message gets a sincere bouquet. Harm and self-harm detection is a safety net with measured gaps (F1 0.83 and 0.60 on 40 test messages), not a guarantee. Everything reads English only.
- Bouquet quality is measured with automatic proxy metrics only. The human rating form in `results/human_evaluation/` is ready, but no ratings were collected.

## Credits

Flower photos come from Wikimedia Commons under their own licenses, listed in `web/images/credits.csv` and on every result page. The bouquet drawing uses copies with the background removed by BiRefNet-lite (`rembg`). Emotion data: GoEmotions (Demszky et al., 2020), Apache 2.0.
