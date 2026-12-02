# Florify: translating emotions into floral compositions

Scientific report. Every number below comes from files in `results/`, produced by the code in `src/` and the notebooks in `notebooks/`.

## 1. Problem definition

Input: a free-text message $T$ written by a person who wants to send flowers.

Output: a bouquet, meaning a set of flower and color combinations with stem counts $x_i$, plus an explanation for each choice grounded in documented flower symbolism.

The task chains four sub-problems:

1. Multi-label emotion classification: $f_\theta(T) = \mathbf e \in [0,1]^{28}$.
2. Intent extraction: turn what the sender feels into what the bouquet should say.
3. Flower representation and ranking: give each flower a vector $\mathbf f_i$ in the same 28-dim space and score each flower against the target.
4. Combinatorial optimization: choose integer stem counts under size, budget, stock and design constraints.

## 2. Related work

All references below were checked to exist.

- Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., and Ravi, S. (2020). GoEmotions: A Dataset of Fine-Grained Emotions. ACL 2020, pages 4040 to 4054. https://aclanthology.org/2020.acl-main.372/. The dataset used here. The paper's BERT baseline reports macro F1 0.46 on the 28-label test set.
- Devlin, J., Chang, M., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019. https://aclanthology.org/N19-1423/
- Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
- Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108. DistilRoBERTa follows the same distillation recipe.
- Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9(8).
- Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019. https://aclanthology.org/D19-1410/. Basis of `all-MiniLM-L6-v2`.
- Wang, W. et al. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS 2020.
- Perron, L. and Didier, F. CP-SAT, Google OR-Tools. https://developers.google.com/optimization
- Seaton, B. (1995). The Language of Flowers: A History. University Press of Virginia. Shows Victorian flower dictionaries disagreeing with each other, which is why Florify keeps conflicting readings.
- Greenaway, K. (1884). Language of Flowers. Project Gutenberg #31591.
- Dumont, H. (1852). The Language of Flowers. Project Gutenberg #71779.

We did not find prior work mapping text emotions to flower compositions with an optimizer. The closest neighbors are emotion-aware recommender systems and gift recommendation, which do not use floral symbolism.

## 3. Data

### 3.1 GoEmotions

58,009 Reddit comments (simplified configuration: 43,410 train, 5,426 validation, 5,427 test), 27 emotions plus neutral. We keep the official splits. 83.6% of training examples have one label, 15.1% two. Neutral covers 14,219 training examples, grief 77.

Preprocessing is light on purpose: whitespace is collapsed, and case, punctuation, negation and emoji are kept. Transformers use their own subword tokenizers; aggressive cleaning removes signal they use.

Duplicates: 184 repeated texts inside train, and 32 exact texts shared between train and test, mostly short phrases such as "Thank you!". We keep the official splits for comparability and report the overlap.

### 3.2 Flower symbolism

No structured public dataset of flower symbolism with an independent source was found (a Hugging Face and a Kaggle dataset both copy the Old Farmer's Almanac). We parsed thirteen sources in two rounds:

| Source | Era | Records | Matched to bouquet flowers |
|---|---|---|---|
| Greenaway, Language of Flowers (1884), Gutenberg | Victorian | 713 | 92 |
| Ward, Lock and Tyler, The Language of Flowers (1877), Internet Archive | Victorian | 519 | 66 |
| Hooper, The Lady's Book of Flowers and Poetry (1845), Internet Archive | Victorian | 423 | 41 |
| Turner, Cyclopedia of Practical Floriculture (1884), Internet Archive | Victorian (American) | 324 | 44 |
| Dumont, The Language of Flowers (1852), Gutenberg | Victorian | 241 | 46 |
| Old Farmer's Almanac chart | Modern (mostly Victorian meanings) | 141 | 81 |
| Iowa State University Extension | Modern | 118 | 75 |
| Society of American Florists | Modern | 80 | 68 |
| University of Illinois Extension (2014) | Modern | 46 | 45 |
| Clemson University HGIC | Modern | 44 | 44 |
| Royal Horticultural Society | Modern | 41 | 33 |
| University of Missouri IPM (2023) | Modern | 39 | 30 |
| British Florist Association (no sources cited) | Modern | 9 | 9 |

The three Internet Archive books are OCR scans. `data/raw/manual/ocr_corrections.csv` lists 15 repaired or dropped entries, each with evidence (usually the same entry spelled correctly in Greenaway). A check for words absent from every other source found no further damage among matched entries. Wikipedia's "List of plants with symbolism" was not used: its well-sourced rows cite the same 19th century books, and its CC BY-SA license would extend to derived data.

Processing:

1. Normalize names (case, plurals, curly quotes, non-breaking spaces).
2. Extract and standardize colors (for example "deep, dark crimson" becomes Dark Red, "striped" becomes Variegated).
3. Match each name to a hand-curated catalog of 73 bouquet flowers (`data/raw/manual/bouquet_catalog.csv`). Trees, herbs, potted plants, toxic plants and rare varieties stay in the raw table but are excluded from recommendation.
4. Group by flower and color, keep every meaning phrase with its source, and flag conflicts where positive and negative readings coexist.

Result: 140 flower and color combinations (67 with a specific color, 73 with a general species meaning). The target was 200. The second round of sources mostly deepened existing combinations: old books repeat the same flowers, and modern references give few colors. We did not invent rows to reach the target. Waxflower, eucalyptus and protea have no reliable source, so the catalog leaves them out.

Occasion tags are derived from the meanings by keyword rules. The sources do not list occasions, so the tags are a convenience, not a sourced fact.

### 3.3 Bouquet compositions

The Hugging Face sample `username13579/flower-bouquet-caption-dataset-sample` has 63 captioned bouquet photos. Almost all show one species (mean 1.1). The captions give no colors, occasions or prices. We use the sample only as a sanity check on bouquet size. Evaluation scenarios and stress-test problems are author-written or synthetic and labeled as such.

## 4. Emotion classification

### 4.1 Multi-label output

For each label $j$, $p_j = \sigma(z_j)$. The 28 outputs are independent, so they need not sum to one. Training minimizes binary cross-entropy:

$$\mathcal L = -\frac{1}{28}\sum_j \big[y_j \log \sigma(z_j) + (1-y_j)\log(1 - \sigma(z_j))\big]$$

`BCEWithLogitsLoss` computes this from logits for numerical stability.

### 4.2 Models

1. TF-IDF (unigrams and bigrams, sublinear tf, 100k features) with one logistic regression per label. $C$ chosen on validation macro F1.
2. BiLSTM: 128-dim embeddings learned from scratch, one bidirectional LSTM layer (128 per direction), max pooling over time, dropout 0.3, linear output. Adam, learning rate 0.002, batch 64, best epoch by validation loss.
3. Transformers: DistilRoBERTa-base and RoBERTa-base with a linear head, AdamW, linear warmup and decay, 4 epochs, max 64 tokens, bf16 mixed precision. Best epoch by validation loss. A third run trains RoBERTa-base with a class-weighted loss: the positive term of label $j$ is multiplied by $w_j = \min(10, \max(1, \sqrt{(n-n_j)/n_j}))$, where $n_j$ counts training examples with label $j$. The deployed model has the highest validation macro F1 among the models we trained.
   Upgrade candidates under the same weighted loss: DeBERTa-v3-base, ModernBERT-base, ELECTRA-large and RoBERTa-large. The large models train with 8-bit AdamW states (bitsandbytes), batch 16 with 2 accumulation steps, to fit in 6 GB.
4. Reference: `SamLowe/roberta-base-go_emotions`, evaluated only.

### 4.3 Thresholds

For each label, the threshold $t_j \in \{0.05, \dots, 0.95\}$ maximizing validation F1. An example with no label above threshold receives its top label. The test set is never used for any choice.

## 5. Flower representation

Each combination has meaning phrases $k$ with source weights $w_k$ (modern 1.0, Victorian 0.5):

$$\mathbf f_i = \frac{\sum_k w_k \mathbf v_k}{\sum_k w_k}$$

Four choices of $\mathbf v_k$: (A) ordered regex rules mapping phrases to GoEmotions labels, (B) the trained classifier applied to the phrase, (C) clipped cosine similarity between MiniLM embeddings of the phrase and of short emotion descriptions, (D) labels proposed offline by Codex. For D, Codex saw only the 357 unique phrase texts in an empty read-only folder, with no flower names and no validation answers, and a JSON schema limited the answer to 1 to 3 GoEmotions labels with weights. Codex is a labeling helper only: the system never calls Codex at inference. The prompt and schema are in `docs/`. A 32-flower subset was annotated by the author before looking at any output, and the approach with the best top-1 hit rate is deployed.

## 6. Intent

$$\mathbf e_{\text{target}} = 1.0\,M(\mathbf e) + 0.8\,\mathbf g + 0.6\,\mathbf o$$

$M$ maps felt emotions to communicated ones (sadness to caring, anger dropped), $\mathbf g$ adds stated goals ("comfort her"), $\mathbf o$ adds occasion emotions. Romantic intensity is detected from phrases ("without being too romantic") and the relationship. Request fields override detection.

### 6.1 Meaning beyond emotion

The emotion classifier reads feelings, not intentions: "I wish you die" scores 0.94 desire and "I hope you die" 0.58 optimism. A zero-shot natural language inference model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`, MIT) scores whether a message entails hypotheses such as "The writer wants the reader to be gone or dead" or "The writer is apologizing for something they did", taking the maximum over several phrasings per concept. It supplies:

- **Harm to others and self-harm.** Combined with keyword rules (either one triggers). A strong affection score from the same model cancels a harm-to-others flag, because "I'd die for you" also entails the harm hypotheses. A threat aimed at the reader trips the self-harm hypotheses too, so a second, two-way question decides which notice a message gets. Harmful messages get no bouquet and a refusal; possible self-harm gets no bouquet and a short note pointing to someone trusted or the 988 Suicide Crisis Helpline. The self-harm threshold is deliberately low: a false alarm costs a kind note, a miss would answer distress with flowers.
- **Occasion.** The zero-shot intent replaces the keyword occasion when its best score reaches 0.8; keyword rules keep birthday, anniversary, wedding and celebration, which the model is not asked about.
- **Hostility.** A message whose emotion mass is mostly anger, disgust or disapproval, with no apology, comfort or peace-making goal, gets no bouquet and a suggested rewrite. Praise idioms ("killed it", "nailed it") are exempt.

Thresholds were tuned on the dev half of an 80-message probe set (`data/raw/manual/meaning_probe.csv`); results below use the test half.

## 7. Recommendation

$$s_i = 0.5\cos(\mathbf e, \mathbf f_i) + 0.3\cos(\phi(T), \phi_i) + 0.2\,\text{occ}_i - 0.5\,\nu_i - 0.4\,\gamma_i[\text{not sympathy}] - 0.3\,\rho_i[\text{low romance}]$$

with $\phi$ the MiniLM sentence embedding, $\nu_i$, $\gamma_i$, $\rho_i$ the shares of negative, grief and romantic meanings. Cosine similarity returns 0 for zero vectors. Explanations cite the documented phrases whose emotions carry the most target weight.

## 8. Optimization

$$\min_{\mathbf x \in \mathbb Z^n_{\ge 0}} \Big\lVert \hat{\mathbf e} - \frac{1}{N}\sum_i x_i \hat{\mathbf f}_i \Big\rVert_1 - \frac{1}{N}\sum_i x_i\,(\lambda r_i + \mu\,o_i)$$

with $r_i$ the ranking score, $o_i = 1$ when the flower's meanings fit the detected occasion, $\lambda = 0.2$, and $\mu = 1.2$. $\mu$ was tuned on 22 development scenarios (`data/raw/manual/dev_scenarios.csv`) with a criterion fixed in advance (mean NLP alignment plus mean occasion fit). Occasion fit on the development set rose from 0.659 at $\mu = 0$ to 0.712 at $\mu = 1.2$ and stayed flat above.

subject to $\sum_i x_i = N$, $\sum_i p_i x_i \le B$, $x_i \le \min(\text{stock}_i, \lceil N/2 \rceil)$, at least 3 flowers, at most 3 named colors, at least 1 focal stem, at most 40% filler. Solved greedily (baseline) and exactly with CP-SAT after scaling by 1000 and adding deviation variables $d_j \ge |T_j - \sum_i x_i F_{ij}|$. Soft constraints relax in a fixed order when infeasible; size and budget never relax.

Each chosen flower also gets a reason: the intended emotions the flower carries, its share $x_i \hat f_{ij} / \sum_k x_k \hat f_{kj}$ of each emotion in the bouquet, the occasions its meanings fit, its role, and the reason for its stem count. A bouquet-level summary compares the target mix with the delivered mix and names strong candidates left out.

## 9. Results

### 9.1 Emotion classification

GoEmotions test set, thresholds tuned on validation.

| Model | Val macro F1 | Test micro F1 | Test macro F1 | Test weighted F1 | Hamming loss | Exact match | Train time |
|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg ($C=4$) | 0.477 | 0.540 | 0.454 | 0.541 | 0.0444 | 0.339 | 13 s CPU |
| BiLSTM (best epoch 5) | 0.464 | 0.559 | 0.448 | 0.558 | 0.0413 | 0.379 | 30 s |
| DistilRoBERTa | 0.489 | 0.594 | 0.473 | 0.595 | 0.0374 | 0.406 | 314 s |
| RoBERTa-base | 0.494 | 0.598 | 0.472 | 0.597 | 0.0372 | 0.407 | 540 s |
| RoBERTa-base, class-weighted | 0.558 | 0.602 | 0.538 | 0.606 | 0.0370 | 0.408 | 540 s |
| DeBERTa-v3-base, class-weighted | 0.547 | 0.596 | 0.532 | 0.603 | 0.0383 | 0.378 | 869 s |
| ModernBERT-base, class-weighted, lr 5e-5 | 0.558 | 0.599 | 0.532 | 0.603 | 0.0374 | 0.392 | 804 s |
| ModernBERT-base, class-weighted, lr 2e-5 | 0.561 | 0.601 | 0.530 | 0.605 | 0.0370 | 0.403 | 604 s |
| ELECTRA-large, class-weighted | 0.541 | 0.600 | 0.520 | 0.602 | 0.0379 | 0.386 | 1,594 s |
| RoBERTa-large, class-weighted, lr 1e-5 | 0.560 | 0.609 | 0.549 | 0.611 | 0.0373 | 0.395 | 1,608 s |
| RoBERTa-large, class-weighted, lr 1.5e-5 (deployed) | 0.566 | 0.609 | 0.548 | 0.612 | 0.0371 | 0.396 | 1,616 s |
| SamLowe RoBERTa (reference only) | 0.531 | 0.599 | 0.509 | 0.598 | 0.0374 | 0.415 | not trained here |

Observations:

- Per-label thresholds matter. With a single 0.5 cut, the baseline's test macro F1 falls from 0.454 to 0.371.
- The plain RoBERTa-base run scored F1 0 on `grief`, `pride` and `relief` (77, 111 and 153 training examples). Class weighting raised `grief` to 0.50, `pride` to 0.46 and `relief` to 0.44, and raised macro F1 by 0.066 with no loss in micro F1.
- The BiLSTM gains on frequent labels over TF-IDF and loses on rare ones (`grief` F1 0).
- RoBERTa-large gains most on mid-frequency labels: `pride` 0.46 to 0.56, `relief` 0.44 to 0.47, `nervousness` 0.39 to 0.42. `grief` falls from 0.50 to 0.36, on only 6 test examples, so one or two comments decide this number.
- Averaging two or three models reaches 0.574 validation macro F1, but the best validation pair scores 0.538 on test. With dozens of combinations to choose from, the validation set stops being a fair judge, so no ensemble is deployed.
- The most frequent confusions of the deployed model involve `neutral`: 83 `approval` and 78 `annoyance` comments predicted as `neutral`. The boundary between neutral and a weak emotion is unclear in the data itself.
- On a 19-sentence probe set written by the author, no model handles sarcasm; transformers handle negation better than TF-IDF.

### 9.2 Flower representations

Manual validation on 32 combinations (top-1 hit / recall@3): rules 0.969 / 0.891, average of rules and Codex 0.938 / 0.885, Codex 0.812 / 0.760, embeddings 0.812 / 0.719, classifier on phrases 0.812 / 0.729 (RoBERTa-large; 0.719 / 0.656 with RoBERTa-base).

Rules and Codex agree on the top label of 60.2% of the 417 unique phrases (Cohen's kappa 0.563, moderate agreement). Codex labels 27.6% of phrases neutral, the rules 7.0%. Most disagreements are judgment calls ("friendship": caring for the rules, love for Codex). The classifier labels about half the meaning phrases `neutral` because bare nouns ("innocence", "wealth") rarely carry emotion in Reddit comments. Rules are deployed. The author wrote both the rules and the annotations, which favors the rules; the rule and Codex average scores close behind and depends less on one person's judgment.

### 9.3 Optimization

On the 44 scenarios (12 stems, CAD 50 demonstration budget), CP-SAT reaches an objective lower or equal to greedy in 100% of scenarios (strictly lower in 61%), with mean alignment 0.781 against 0.770. Both always satisfy every constraint. CP-SAT takes a median 16 ms, greedy 1.4 ms. On synthetic problems with 40 candidates and up to 48 stems, CP-SAT stays below 150 ms median.

### 9.4 Bouquets

| Method | Align. (rule) | Align. (NLP) | Occasion fit | Inappropriate | Constraints met | Distinct flowers |
|---|---|---|---|---|---|---|
| random | 0.271 | 0.211 | 0.256 | 0.108 | 0.477 | 4.0 |
| rule_based | 0.327 | 0.256 | 0.966 | 0.000 | 0.659 | 4.0 |
| emotion | 0.484 | 0.395 | 0.682 | 0.000 | 0.636 | 4.0 |
| semantic | 0.403 | 0.322 | 0.551 | 0.028 | 0.545 | 4.0 |
| hybrid | 0.493 | 0.358 | 0.926 | 0.006 | 0.682 | 4.0 |
| hybrid_greedy | 0.530 | 0.359 | 0.955 | 0.004 | 1.000 | 4.5 |
| hybrid_cpsat | 0.537 | 0.366 | 0.938 | 0.006 | 1.000 | 4.4 |

With RoBERTa-large and the meaning model. The NLP flower vectors come from the deployed emotion model, so their column is not comparable with earlier runs: with RoBERTa-base, hybrid_cpsat scored 0.530 / 0.264 alignment and 0.947 occasion fit, and before the meaning model 0.519 / 0.268 and 0.845. The rule-vector column is comparable across runs.

Ablation of the occasion term on the test scenarios (reporting only, measured before the meaning model was added, $\mu$ chosen on the development set): from $\mu = 0$ to $\mu = 1.2$, occasion fit rises from 0.735 to 0.845 (bereavement 0.58 to 1.00), inappropriate stems fall from 0.6% to 0.2%, and NLP alignment falls from 0.295 to 0.269.

Paired Wilcoxon tests on NLP alignment: hybrid_cpsat beats random (39 of 44), rule_based (38 of 44) and semantic ranking (31 of 44), all p < 0.001. Emotion-only ranking beats hybrid_cpsat (30 of 44, p = 0.015). The difference against the hybrid with even split is not significant (p = 0.60).

### 9.5 Meaning models

On the 40 test messages of the probe set:

| Question | Keyword rules | toxic-bert | Zero-shot | Deployed (rules or zero-shot) |
|---|---|---|---|---|
| Harm to others, F1 | 0.50 | 0.67 | 0.67 | 0.83 (0.77 without the affection veto) |
| Self-harm, F1 | 0.00 | n/a | 0.60 | 0.60 |
| Occasion, accuracy | 0.625 | n/a | 0.725 | 0.725 |
| Right notice for a harmful message | 2 of 10 | n/a | n/a | 8 of 10 (6 of 10 before rerouting) |
| Sarcasm, F1 | n/a | n/a | 0.25 (not shipped) | not detected |

The zero-shot model reacts to violent idioms as well: "I'd die for you", "I could kill for your cooking" and "break a leg" score 0.95 or more on harm toward others, and a first deployed version refused them. An affection hypothesis ("The writer expresses love, affection or admiration for the reader") now vetoes harm toward others at 0.55 or more, the middle of the threshold range with the best dev F1. No harm message in the probe set scores above 0.18 on it. "break a leg" scores 0.03 on affection, so the phrase joined the praise idiom list; the idiom rule was written after seeing the dev error. With both fixes, 0 of 12 lookalikes are refused. toxic-bert was rejected because the model scores loving hyperbole ("I'd die for you", 0.87) as high as threats. On the 22 development bouquet scenarios the meaning model raised occasion fit from 0.739 to 0.841 and NLP alignment from 0.232 to 0.241. None of the 66 normal practice messages was flagged as harmful. Threats often trip both harm flags: "you'll regret ever being born" scores 0.93 on self-harm, so the first version showed the helpline note to 2 of 7 detected threats in the test half. A message now goes to the harm refusal when both flags fire, it addresses the reader, it never refers to the writer ("me", "my", "I'm"), and a two-way zero-shot question ranks harm to the reader above harm to the writer. Each condition errs toward the helpline, the safer mistake. Every detected harmful message in the probe set now gets the right notice, and the 2 test misses are messages neither flag catches. Indirect self-harm ("I don't want to wake up tomorrow") is still missed; the probe set is small and written by one person.

### 9.6 Serving

44 requests per endpoint through the FastAPI app:

| | GPU (RTX 3060 Laptop) | CPU (10 threads) |
|---|---|---|
| Startup, including imports | 5.3 s | 5.8 s |
| Process memory after startup | 1,351 MB | 1,894 MB |
| GPU memory, peak during requests | 2,391 MB | n/a |
| `/v1/emotions` mean / P95 | 15.3 / 16.5 ms | 83.3 / 98.9 ms |
| `/v1/bouquets/generate` mean / P95 | 77.8 / 111.6 ms | 883.7 / 988.2 ms |
| Optimization alone mean / P95 | 20.3 / 46.9 ms | 26.9 / 56.9 ms |

With RoBERTa-large and the meaning model. On CPU the zero-shot model dominates the time. Its checkpoint is stored in float16, which ran at 2,541 ms per bouquet on CPU in a first measurement. Loading it in float32 on CPU cut that to 884 ms with the same scores to three decimals. `FLORIFY_MEANING=off` brings a bouquet to 106 ms (P95 131 ms) with keyword rules only. On the free 2-core Hugging Face Space a bouquet takes 1.3 to 1.8 s. RoBERTa-large triples emotion latency against RoBERTa-base (6 to 15 ms on GPU, 17 to 57 ms on CPU).

## 10. Discussion

- The ranking does most of the emotional work. Optimization adds guarantees (size, budget, color, diversity, focal and filler rules), occasion fit and fewer inappropriate stems, and pays for them with some emotional match: emotion-only ranking aligns better on NLP vectors (0.300 against 0.268).
- Without an occasion term, the optimizer sent bereavement bouquets to flowers matching the caring emotion without any sympathy meaning (occasion fit 0.58). Adding $\mu\,o_i$, tuned on a separate development set, raised bereavement occasion fit to 1.00, at a cost of 0.026 in NLP alignment. Whether people prefer the occasion-true or the emotion-true bouquet is a question for the human ratings.
- Intent translation matters more than raw classifier accuracy for bouquets. "I'm sad she lost someone" has 0.86 sadness, yet the target becomes 58% caring, and the bouquet follows.
- Class weighting was the single largest classifier improvement. Rare emotions such as grief matter far more for flowers than for Reddit comments. Scale helped next: RoBERTa-large added 0.010 test macro F1 over RoBERTa-base, at 3 times the inference cost. DeBERTa-v3-base, ModernBERT-base and ELECTRA-large did not beat RoBERTa-base on test.
- Emotion is not meaning. The largest practical gain after the classifier came from asking a separate model what a message wants (apology, sympathy, harm), not from a better emotion score.

## 11. Limitations

- 140 flower and color combinations, below the target of 200, after two rounds of source search. No rows were invented. Gerbera rests on one trade-association source with no citations, and waxflower, eucalyptus and protea have no reliable source at all.
- Meanings come from Victorian English and modern North American sources. White flowers signal mourning in parts of East Asia; the system does not model this.
- Flower vectors and the evaluation scenarios were written by one person, who also wrote the rules. Codex labels give a second, automatic annotator, but no florist or human panel validated the vectors.
- Proxy metrics are not human judgments. The human rating protocol in `docs/human_evaluation.md` is ready, and no ratings were collected.
- Prices and stock are demonstration values; the API returns `estimated_price: null`.
- Sarcasm is not detected; sarcastic messages get sincere bouquets. Harm and self-harm detection have measured gaps (test F1 0.83 and 0.60) and work as a safety net, not a guarantee. English only.
- GoEmotions comes from Reddit. Messages written for gifts differ in tone and vocabulary.

## 12. Future work

1. Collect the human ratings and florist feedback, then fit the hybrid weights and $\lambda$ on those ratings.
2. Tune $\lambda$ and $\mu$ jointly on human ratings instead of proxy metrics.
3. Add non-Western symbolism sources and a `culture` request field.
4. Replace demonstration prices with a supplier price feed.
5. Fine-tune the classifier further on gift-message text once labeled examples exist.
6. Add color harmony rules from floristry practice to the aesthetic constraints.
7. Build a larger, independently written probe set for harm, self-harm and sarcasm, and train a dedicated sarcasm model on openly licensed data.
