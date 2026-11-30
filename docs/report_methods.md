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

The Hugging Face sample `username13579/flower-bouquet-caption-dataset-sample` has 63 captioned bouquet photos. Almost all show one species (mean 1.1). The captions give no colors, occasions or prices. We use it only as a sanity check on bouquet size. Evaluation scenarios and stress-test problems are author-written or synthetic and labeled as such.

## 4. Emotion classification

### 4.1 Multi-label output

For each label $j$, $p_j = \sigma(z_j)$. The 28 outputs are independent, so they need not sum to one. Training minimizes binary cross-entropy:

$$\mathcal L = -\frac{1}{28}\sum_j \big[y_j \log \sigma(z_j) + (1-y_j)\log(1 - \sigma(z_j))\big]$$

`BCEWithLogitsLoss` computes this from logits for numerical stability.

### 4.2 Models

1. TF-IDF (unigrams and bigrams, sublinear tf, 100k features) with one logistic regression per label. $C$ chosen on validation macro F1.
2. BiLSTM: 128-dim embeddings learned from scratch, one bidirectional LSTM layer (128 per direction), max pooling over time, dropout 0.3, linear output. Adam, learning rate 0.002, batch 64, best epoch by validation loss.
3. Transformers: DistilRoBERTa-base and RoBERTa-base with a linear head, AdamW, linear warmup and decay, 4 epochs, max 64 tokens, bf16 mixed precision. Best epoch by validation loss; the deployed model is the one with the highest validation macro F1.
4. Reference: `SamLowe/roberta-base-go_emotions`, evaluated only.

### 4.3 Thresholds

For each label, the threshold $t_j \in \{0.05, \dots, 0.95\}$ maximizing validation F1. An example with no label above threshold receives its top label. The test set is never used for any choice.

## 5. Flower representation

Each combination has meaning phrases $k$ with source weights $w_k$ (modern 1.0, Victorian 0.5):

$$\mathbf f_i = \frac{\sum_k w_k \mathbf v_k}{\sum_k w_k}$$

Three choices of $\mathbf v_k$: (A) ordered regex rules mapping phrases to GoEmotions labels, (B) the trained classifier applied to the phrase, (C) clipped cosine similarity between MiniLM embeddings of the phrase and of short emotion descriptions. A 32-flower subset was annotated by the author before looking at any output, and the approach with the best top-1 hit rate is deployed.

## 6. Intent

$$\mathbf e_{\text{target}} = 1.0\,M(\mathbf e) + 0.8\,\mathbf g + 0.6\,\mathbf o$$

$M$ maps felt emotions to communicated ones (sadness to caring, anger dropped), $\mathbf g$ adds stated goals ("comfort her"), $\mathbf o$ adds occasion emotions. Romantic intensity is detected from phrases ("without being too romantic") and the relationship. Request fields override detection.

## 7. Recommendation

$$s_i = 0.5\cos(\mathbf e, \mathbf f_i) + 0.3\cos(\phi(T), \phi_i) + 0.2\,\text{occ}_i - 0.5\,\nu_i - 0.4\,\gamma_i[\text{not sympathy}] - 0.3\,\rho_i[\text{low romance}]$$

with $\phi$ the MiniLM sentence embedding, $\nu_i$, $\gamma_i$, $\rho_i$ the shares of negative, grief and romantic meanings. Cosine similarity returns 0 for zero vectors. Explanations cite the documented phrases whose emotions carry the most target weight.

## 8. Optimization

$$\min_{\mathbf x \in \mathbb Z^n_{\ge 0}} \Big\lVert \hat{\mathbf e} - \frac{1}{N}\sum_i x_i \hat{\mathbf f}_i \Big\rVert_1 - \frac{\lambda}{N}\sum_i x_i r_i$$

subject to $\sum_i x_i = N$, $\sum_i p_i x_i \le B$, $x_i \le \min(\text{stock}_i, \lceil N/2 \rceil)$, at least 3 flowers, at most 3 named colors, at least 1 focal stem, at most 40% filler. Solved greedily (baseline) and exactly with CP-SAT after scaling by 1000 and adding deviation variables $d_j \ge |T_j - \sum_i x_i F_{ij}|$. Soft constraints relax in a fixed order when infeasible; size and budget never relax.
