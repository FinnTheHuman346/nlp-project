# LLM DAIGT Analyse edge cases: BPE and sparse voting code

Independent source check: **3 supported factual claims**. [Claim verdicts](../claim-verdicts.jsonl) · [Evidence registry](../evidence.jsonl).

Source ID: `db8221cda8b8bb8e` · Authors: batprem · Year: 2024

[Primary source](https://www.kaggle.com/code/batprem/llm-daigt-analyse-edge-cases) · Checked: 2026-12-03 18:43 MSK

## Summary
Representative public sparse pipeline directly linked by a top-team writeup.

## Task and metric
Binary classifier; ROC AUC is discussed but no notebook score is independently adopted here.

## Methods, results and citable claims

- The notebook deduplicates DAIGT-V2 training texts, trains byte-level BPE on test texts, derives vocabulary from test token n-grams and refits TF-IDF statistics on training texts with that fixed vocabulary.
  - Locator: data/llm-bpe-code.cells.md: cells 10–16. Evidence: `6bc0c4f667b9e81c`.

- A soft-voting ensemble combines MultinomialNB, modified-Huber SGD, LightGBM and CatBoost. A small-test guard writes the sample submission instead of fitting the ensemble.
  - Locator: data/llm-bpe-code.cells.md: cell 18. Evidence: `742b91df81016d57`.

- TF-IDF uses BPE-token n-grams spanning 3 through 5 tokens. This is an inspected hyperparameter, not a performance comparison with character features.
  - Locator: data/llm-bpe-code.cells.md: cell 16, both vectorizer constructors. Evidence: `3bdf000e5ddbea55`.

## Limitations and transfer assessment (reader interpretation)
Custom BPE is not ordinary character TF-IDF: tokenizer merges and candidate n-grams depend on test text. Existing prose CV scores lack an audited split, so they are excluded from the comparison table.
For closed-set generator attribution, use identity-labeled examples and prompt-disjoint evaluation; this source supplies no measured performance on the project task.

## Reproducibility and access
Full current notebook read statically; cells numbered from zero in data/llm-bpe-code.cells.md. Original notebook dependencies and outputs not executed.
 Evidence prose is paraphrased; no original code was executed.
