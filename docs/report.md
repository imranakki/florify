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

No structured public dataset of flower symbolism was found. We parsed seven sources:

| Source | Era | Records |
|---|---|---|
| Greenaway, Language of Flowers (1884) | Victorian | 713 |
| Dumont, The Language of Flowers (1852) | Victorian | 241 |
| Old Farmer's Almanac chart | Modern (mostly Victorian meanings) | 141 |
| Iowa State University Extension | Modern | 118 |
| Society of American Florists | Modern | 80 |
| University of Illinois Extension (2014) | Modern | 46 |
| Clemson University HGIC | Modern | 44 |

Processing:

1. Normalize names (case, plurals, curly quotes, non-breaking spaces).
2. Extract and standardize colors (for example "deep, dark crimson" becomes Dark Red, "striped" becomes Variegated).
3. Match each name to a hand-curated catalog of 72 bouquet flowers (`data/raw/manual/bouquet_catalog.csv`). Trees, herbs, potted plants, toxic plants and rare varieties stay in the raw table but are excluded from recommendation.
4. Group by flower and color, keep every meaning phrase with its source, and flag conflicts where positive and negative readings coexist.

Result: 136 flower and color combinations (65 with a specific color, 71 with a general species meaning). The target was 200. We did not invent rows to reach the target.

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
| RoBERTa-base, class-weighted (deployed) | 0.558 | 0.602 | 0.538 | 0.606 | 0.0370 | 0.408 | 540 s |
| SamLowe RoBERTa (reference only) | 0.531 | 0.599 | 0.509 | 0.598 | 0.0374 | 0.415 | not trained here |

Observations:

- Per-label thresholds matter. With a single 0.5 cut, the baseline's test macro F1 falls from 0.454 to 0.371.
- The plain RoBERTa-base run scored F1 0 on `grief`, `pride` and `relief` (77, 111 and 153 training examples). Class weighting raised `grief` to 0.50, `pride` to 0.46 and `relief` to 0.44, and raised macro F1 by 0.066 with no loss in micro F1.
- The BiLSTM gains on frequent labels over TF-IDF and loses on rare ones (`grief` F1 0).
- The most frequent confusions of the deployed model involve `neutral`: 81 `neutral` comments predicted as `annoyance`, 66 `approval` comments predicted as `neutral`. The boundary between neutral and a weak emotion is unclear in the data itself.
- On a 19-sentence probe set written by the author, no model handles sarcasm; transformers handle negation better than TF-IDF.

### 9.2 Flower representations

Manual validation on 32 combinations (top-1 hit / recall@3): rules 0.938 / 0.911, average of rules and Codex 0.906 / 0.896, embeddings 0.844 / 0.729, Codex 0.781 / 0.760, classifier on phrases 0.688 / 0.656.

Rules and Codex agree on the top label of 62.5% of phrases (Cohen's kappa 0.588, moderate agreement). Codex labels 24.9% of phrases neutral, the rules 6.7%. Most disagreements are judgment calls ("friendship": caring for the rules, love for Codex). The classifier labels about half the meaning phrases `neutral` because bare nouns ("innocence", "wealth") rarely carry emotion in Reddit comments. Rules are deployed. The author wrote both the rules and the annotations, which favors the rules; the rule and Codex average scores close behind and depends less on one person's judgment.

### 9.3 Optimization

On the 44 scenarios (12 stems, CAD 50 demonstration budget), CP-SAT reaches an objective lower or equal to greedy in 98% of scenarios (strictly lower in 75%), with mean alignment 0.774 against 0.755. Both always satisfy every constraint. CP-SAT takes a median 14 ms, greedy 1.4 ms. On synthetic problems with 40 candidates and up to 48 stems, CP-SAT stays below 150 ms median.

### 9.4 Bouquets

| Method | Align. (rule) | Align. (NLP) | Occasion fit | Inappropriate | Constraints met | Distinct flowers |
|---|---|---|---|---|---|---|
| random | 0.266 | 0.183 | 0.239 | 0.153 | 0.477 | 4.0 |
| rule_based | 0.333 | 0.243 | 0.909 | 0.085 | 0.886 | 4.0 |
| emotion | 0.482 | 0.298 | 0.636 | 0.000 | 0.614 | 4.0 |
| semantic | 0.419 | 0.252 | 0.574 | 0.034 | 0.477 | 4.0 |
| hybrid | 0.471 | 0.292 | 0.858 | 0.011 | 0.591 | 4.0 |
| hybrid_greedy | 0.513 | 0.275 | 0.860 | 0.008 | 1.000 | 4.6 |
| hybrid_cpsat | 0.525 | 0.284 | 0.820 | 0.015 | 1.000 | 4.5 |

Before the occasion term ($\mu = 0$), `hybrid_cpsat` scored 0.530 / 0.306 alignment, 0.722 occasion fit (bereavement 0.58) and 0.9% inappropriate stems. With $\mu = 1.2$, bereavement occasion fit reaches 1.00.

Paired Wilcoxon tests on NLP alignment: hybrid_cpsat beats random (37 of 44, p < 0.001), rule_based (32 of 44, p = 0.002) and semantic (29 of 44, p = 0.03). Differences against emotion-only ranking (p = 0.43) and hybrid with even split (p = 0.52) are small, slightly negative and not significant.

### 9.5 Serving

44 requests per endpoint through the FastAPI app:

| | GPU (RTX 3060 Laptop) | CPU (16 threads) |
|---|---|---|
| Startup, including imports | 4.0 s | 3.7 s |
| Process memory after startup | 1,198 MB | 1,037 MB |
| GPU memory, peak during requests | 757 MB | n/a |
| `/v1/emotions` mean / P95 | 5.9 / 6.7 ms | 16.8 / 19.2 ms |
| `/v1/bouquets/generate` mean / P95 | 44.0 / 75.9 ms | 59.6 / 89.1 ms |
| Optimization alone mean / P95 | 20.0 / 47.2 ms | 21.4 / 47.9 ms |

## 10. Discussion

- The ranking does most of the emotional work. Optimization adds guarantees (size, budget, color, diversity, focal and filler rules) and a small, non-significant alignment gain.
- Without an occasion term, the optimizer lowered occasion fit (0.858 to 0.722, bereavement 1.00 to 0.58), because its objective rewarded emotion match only. Adding $\mu\,o_i$, tuned on a separate development set, raised occasion fit to 0.820 and bereavement to 1.00, at a cost of 0.022 in NLP alignment.
- Intent translation matters more than raw classifier accuracy for bouquets. "I'm sad she lost someone" has 0.86 sadness, yet the target becomes 58% caring, and the bouquet follows.
- Class weighting was the single largest classifier improvement. Rare emotions such as grief matter far more for flowers than for Reddit comments.

## 11. Limitations

- 136 flower and color combinations, below the target of 200. No further reliable structured source was found, and no rows were invented. Popular florist flowers such as gerbera appear in no source used.
- Meanings come from Victorian English and modern North American sources. White flowers signal mourning in parts of East Asia; the system does not model this.
- Flower vectors and the evaluation scenarios were written by one person, who also wrote the rules. Codex labels give a second, automatic annotator, but no florist or human panel validated the vectors.
- Proxy metrics are not human judgments. The human rating protocol in `docs/human_evaluation.md` is ready, and no ratings were collected.
- Prices and stock are demonstration values; the API returns `estimated_price: null`.
- Intent rules read English only and miss sarcasm, paraphrase and long-range negation. Sarcastic messages get sincere bouquets.
- GoEmotions comes from Reddit. Messages written for gifts differ in tone and vocabulary.

## 12. Future work

1. Collect the human ratings and florist feedback, then fit the hybrid weights and $\lambda$ on those ratings.
2. Tune $\lambda$ and $\mu$ jointly on human ratings instead of proxy metrics.
3. Add non-Western symbolism sources and a `culture` request field.
4. Replace demonstration prices with a supplier price feed.
5. Fine-tune the classifier further on gift-message text once labeled examples exist.
6. Add color harmony rules from floristry practice to the aesthetic constraints.
