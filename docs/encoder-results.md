# Encoder results

The best observed encoder result is **34.7433% mean five-fold balanced accuracy**, versus Anna's **32.9310% TF-IDF baseline**: a gain of **1.8123 percentage points**. It averages two RoBERTa-base training recipes with fixed equal weights. The stronger individual recipe reaches **34.3001%**.

The comparison uses Anna's unshuffled GroupKFold, frozen as [protocol/anna-groupkfold](../protocol/anna-groupkfold/), ID `27814285d5038e03`: 2,699 texts, 150 prompt groups and 18 classes. The C=50 TF-IDF baseline reproduces the notebook score exactly. [Notebook provenance](../results/tfidf-c50/notebook-provenance.json).

## Complete five-fold results

| Method | Mean fold balanced accuracy | Pooled OOF balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Word + character TF-IDF, LogReg C=50 | 32.93% | 32.93% | 32.34% |
| RoBERTa-base, uniform learning rate, refit | 33.15% | 33.15% | 31.98% |
| RoBERTa-base, discriminative learning rates, refit | 34.30% | 34.30% | 32.61% |
| **Fixed 50/50 mean of the two RoBERTa recipes** | **34.74%** | **34.75%** | **33.36%** |

Both ensemble components are encoders; no TF-IDF or CatBoost predictions enter this result. Each OOF row combines only the two models fitted for its own outer fold. Their training data exclude that row's entire prompt group.

The paired prompt-bootstrap 95% interval for the ensemble's pooled BA gain is **[-0.18, +3.79] percentage points**, using 10,000 resamples and seed42. It crosses zero, so the observed CV improvement is not statistically decisive. Model choices and follow-up comparisons make this exploratory CV. [Exact comparison](../results/roberta-recipe-ensemble/comparison.json), [ensemble inputs and fixed weights](../results/roberta-recipe-ensemble/manifest.json).

Anna's notebook also reports **35.86% pooled OOF BA** for a TF-IDF/CatBoost ensemble whose weights were selected on the reported OOF predictions. That remains above our encoder ensemble. The surpassed target is the listed 32.93% TF-IDF baseline.

| Outer fold | TF-IDF BA | Discriminative RoBERTa BA | Two-recipe encoder ensemble BA | Discriminative selected epochs |
|---|---:|---:|---:|---:|
| 0 | 31.48% | 34.63% | 33.89% | 15 |
| 1 | 31.67% | 34.07% | 29.63% | 14 |
| 2 | 32.41% | 33.89% | 36.85% | 15 |
| 3 | 35.93% | 34.81% | 35.00% | 9 |
| 4 | 33.17% | 34.09% | 38.35% | 15 |

## Recipes and evaluation

Both recipes use `FacebookAI/roberta-base` revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`, maximum length512, batch8/accumulation2, fp32 weights and bf16 computation. Fold seed is42+fold.

- [Uniform recipe](../configs/roberta-base-20ep.json): LR2e-5, selection budget20epochs, selected epochs[8,15,12,11,16].
- [Discriminative recipe](../configs/roberta-base-discriminative.json): top encoder LR1e-5, classifier LR1e-4, layerwise decay0.9, selection budget16epochs. Lower layers and embeddings move more slowly; biases and normalization vectors have no weight decay.

Each fold selects an epoch on96 training/24 validation prompts, then starts again from the original pretrained model and fits all120 outer-training prompts. The refit linear schedule is recalculated for the selected duration. Only the remaining30 prompts are scored. Epoch-selection history and partition identities are preserved in each result directory.

Architecture and optimizer candidates were compared on fold0 inner validation. The final equal-weight recipe blend was declared before inspecting the second full-CV aggregate, with no weight sweep. For deployment on new texts, average all ten checkpoints: five outer folds from each recipe. Do not use that ten-checkpoint average as OOF predictions on the training data.

Two earlier diagnostics scored31.67% (selected inner checkpoints without refit) and32.93% (their fixed50/50 average with the uniform refits). Their [predictions](../results/roberta-base-selected/oof.csv) and [blend results](../results/roberta-base-equal-blend/metrics.json) are retained.

## Verification

All **37 tests pass**, covering prompt separation, dtype loading, accumulation gradients, optimizer groups, refit partitions, OOF integrity, paired comparisons and row/class alignment in ensembles.

All ten refit checkpoints reproduce their held-out probability vectors **exactly offline**: maximum absolute difference0. Shared metrics, class order, partition IDs and model hashes pass. [Uniform checks](../results/roberta-base-refit/offline-verification.json), [discriminative checks](../results/roberta-base-discriminative/offline-verification.json).

An offline end-to-end inference check loaded all ten checkpoints and wrote a valid `id,model` Parquet for the three supplied public example rows. [Smoke record](../results/roberta-recipe-ensemble/inference-smoke.json). No competition submission was uploaded and no hidden-test score is reported. The model weights remain in local training output directories; code, OOF probabilities, metrics and provenance are committed.

## Inner-validation probes

These scores use431 rows from24 prompts in fold0 inner validation. [Candidate ledger](../results/candidate-ledger.json).

| Candidate | Best inner balanced accuracy |
|---|---:|
| DeBERTa-v3-base, up to20 epochs | 28.28% |
| RoBERTa-base, uniform LR, up to20 epochs | 32.90% |
| Frozen [CISR style embeddings](https://huggingface.co/AnnaWegmann/Style-Embedding) + linear head | 29.47% |
| CISR + training-prompt topic projection + classifier search | 29.93% |
| Frozen [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), raw/style-instruction views + linear heads | 18.99% |
| RoBERTa-base, discriminative LRs, up to16 epochs | 34.56% |
| RoBERTa-large, discriminative LRs, up to16 epochs | 33.10% |

Frozen embeddings were computed independently per text. Scalers, projections and classifier heads used only inner-training rows; topic directions came from training-prompt centroids. No test-peer centering was used. These probes do not establish a general ranking of embedding models.

## Reproduction

See [encoder-comparison.md](encoder-comparison.md) for training and offline inference. Complete OOF files are under [results/](../results/). The original shuffled protocol in `protocol/` is preserved.

```bash
python -m name_that_llm.ensemble \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --predictions results/roberta-base-refit/oof.csv results/roberta-base-discriminative/oof.csv \
  --weights 0.5 0.5 --output ~/ai/nlp-project/encoder/ensemble-reproduction

python -m name_that_llm.comparison \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --baseline results/tfidf-c50/oof.csv \
  --candidate results/roberta-recipe-ensemble/oof.csv \
  --output ~/ai/nlp-project/encoder/comparison.json
```
