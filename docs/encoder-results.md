# Encoder results

The comparison uses the unshuffled five-fold GroupKFold from Anna's `01_classical_baselines.ipynb`, frozen as [protocol/anna-groupkfold](../protocol/anna-groupkfold/), ID `27814285d5038e03`. It covers 2,699 texts, 150 prompt groups and 18 classes. The C=50 TF-IDF baseline reproduces the notebook's mean balanced accuracy exactly: **0.3293103448275862**. [Notebook provenance](../results/tfidf-c50/notebook-provenance.json).

## Completed five-fold results

| Method | Mean fold balanced accuracy | Pooled OOF balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Word + character TF-IDF, LogReg C=50 | 32.93% | 32.93% | 32.34% |
| RoBERTa-base, inner epoch selection then full-training refit | **33.15%** | **33.15%** | 31.98% |
| RoBERTa-base, selected inner checkpoints only | 31.67% | 31.67% | 30.67% |
| Fixed 50/50 average of selected checkpoint and refit, paired within each outer fold | 32.93% | 32.93% | 31.44% |

The refit model's mean-fold gain is **0.2209 percentage points**. A paired bootstrap over prompt groups, with 10,000 resamples and seed42, gives a 95% interval of **[-1.78, +2.26] percentage points** for its pooled BA difference. This is a narrow point-estimate gain with an inconclusive interval. Macro-F1 is lower than the sparse baseline. [Exact comparison](../results/roberta-base-refit/comparison.json).

| Outer fold | TF-IDF BA | RoBERTa refit BA | Selected epoch |
|---|---:|---:|---:|
| 0 | 31.48% | 31.85% | 8 |
| 1 | 31.67% | 29.63% | 15 |
| 2 | 32.41% | 35.37% | 12 |
| 3 | 35.93% | 33.52% | 11 |
| 4 | 33.17% | 35.39% | 16 |

Anna's notebook also reports a 35.86% pooled OOF score for TF-IDF/CatBoost, with its weight selected on those OOF predictions. That ensemble remains above the completed encoder results in this table.

## Training and checks

The measured RoBERTa recipe uses [roberta-base-20ep.json](../configs/roberta-base-20ep.json): immutable `FacebookAI/roberta-base` revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`, LR2e-5, a 20-epoch selection budget, maximum length512, batch8/accumulation2, fp32 weights and bf16 computation. Each fold selects its epoch on 96 training /24 validation prompts, then starts from the pretrained model and refits all120 outer-training prompts. The refit linear schedule is recalculated for the selected duration. Only the remaining30 prompts are scored. Fold seed is42+fold.

Architecture probes used fold0 inner validation. The selected-checkpoint and equal-blend diagnostics were evaluated after the initial complete CV, with the blend weight fixed before scoring. These are exploratory CV comparisons; the paired interval is conditional on the chosen predictions. The notebook's regularization and ensemble search is exploratory as well.

All five final refit checkpoints reproduce their 540/539 held-out probability vectors **exactly offline**, with maximum absolute difference0. Shared metrics, label ordering, partition IDs and model hashes pass. [Verification records](../results/roberta-base-refit/offline-verification.json), [fold manifests](../results/roberta-base-refit/fold-manifests.json), [selection histories](../results/roberta-base-refit/inner-selection.json).

## Inner-validation probes

These scores use the same fold0 inner validation:431 rows from24 prompts. [Candidate ledger](../results/candidate-ledger.json).

| Candidate | Best inner balanced accuracy |
|---|---:|
| DeBERTa-v3-base, up to20 epochs | 28.28% |
| RoBERTa-base, uniform LR, up to20 epochs | 32.90% |
| Frozen [CISR style embeddings](https://huggingface.co/AnnaWegmann/Style-Embedding) + linear head | 29.47% |
| CISR + training-prompt topic projection + classifier search | 29.93% |
| Frozen [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), raw/style-instruction views + linear heads | 18.99% |
| RoBERTa-base, discriminative LRs, up to16 epochs | 34.56% |
| RoBERTa-large, discriminative LRs, up to16 epochs | 33.10% |

Frozen embeddings were computed independently per text. Scaling, topic projections and classifier fitting used only inner-training rows. Topic projections used training-prompt centroids; no test-peer centering was used. These probes do not establish a general ranking of embedding models.

## Reproduce the measurements

Training commands are in [encoder-comparison.md](encoder-comparison.md). Complete OOF CSVs and metrics are stored under [results/](../results/); model weights remain in the local training output directories.

```bash
python -m name_that_llm.comparison \
  --data ~/ai/nlp-project/data/train.csv \
  --protocol protocol/anna-groupkfold \
  --baseline results/tfidf-c50/oof.csv \
  --candidate results/roberta-base-refit/oof.csv \
  --output ~/ai/nlp-project/encoder/comparison.json
```

The command validates complete aligned OOF coverage and recomputes both aggregation conventions and the paired prompt-bootstrap interval. The original shuffled protocol in `protocol/` is preserved. No hidden-test or Kaggle leaderboard result is reported.
