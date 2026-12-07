# Shared evaluation protocol

Use the committed `protocol/folds.csv` and `protocol/metadata.json` for every model. They fix five outer folds by `prompt_id`, seed 42, the class order and the reference dataset fingerprint. Each outer fold has 30 test prompts. Of the remaining 120 prompts, 24 form inner validation and 96 form training. The one incomplete prompt is retained.

## Load a fold

Run from the repository root with the project environment active:

```python
from name_that_llm.protocol import load_data, load_protocol

data = load_data("/path/to/train.csv")
protocol = load_protocol()
fold = 0
split = protocol.split(data, fold)

train = split.train
validation = split.valid
test = split.test
labels = protocol.labels
```

Fit preprocessing and model parameters on `train`; select hyperparameters/checkpoints on `validation`. Once the recipe is fixed, `split.train_full` contains both parts for an optional refit. `test` is the outer evaluation set and must not select the checkpoint or recipe. All three parts are disjoint by prompt. Repeat for folds `0` through `4`.

The frozen data fingerprint is based on IDs, prompts, original texts and labels, independent of row order. Apply text transformations after obtaining the split; always use the original training CSV as the evaluation reference.

## Prediction format

Every outer-test row must contain:

- `id`, `fold`, `protocol_id`, `y_true`, `y_pred`;
- one probability column `p__<model-name>` for every label in `protocol.labels`.

Probabilities must be finite, nonnegative and sum to one. `y_pred` is their argmax in the fixed label order. The helper reorders probabilities from a model's class order:

```python
from name_that_llm.evaluation import prediction_frame

# After selecting/fitting your classifier, inside its outer-fold loop:
probabilities = classifier.predict_proba(split.test["text"])
part = prediction_frame(
    split.test, probabilities, classifier.classes_,
    fold=fold, protocol=protocol,
)
```

For an encoder, define `label2id` from `enumerate(protocol.labels)`, convert logits to softmax probabilities and pass `protocol.labels` as `classes`. Concatenate the five held-out prediction frames and save them as `oof.csv`. Every training ID must appear exactly once. Keep experiment outputs outside Git, for example under `~/ai/nlp-project/outputs/my-model/`.

## Evaluate

```bash
python -m name_that_llm.evaluation \
  --data ~/ai/nlp-project/data/train.csv \
  --predictions ~/ai/nlp-project/outputs/my-model/oof.csv \
  --output ~/ai/nlp-project/outputs/my-model/metrics.json
```

The report contains pooled OOF balanced accuracy and macro-F1, per-fold scores, per-class precision/recall/F1 and the confusion matrix. It also includes 95% percentile intervals from 1,000 bootstrap resamples of entire prompt groups, with seed 42. These intervals describe sampling variability of fixed OOF predictions; training-seed variability is a separate experiment.

For a smoke result containing only one outer fold, add `--fold 0`. The output is explicitly labelled `outer_fold_0`, not OOF. The default evaluation rejects incomplete prediction files. IDs, folds, true labels, probability columns and protocol IDs are checked against the reference; this cannot verify which examples the model actually used during training.

## Reproduction and checks

The committed files are the team contract. To reproduce them on the same data/dependency versions:

```bash
python -m name_that_llm.protocol \
  --data ~/ai/nlp-project/data/train.csv --output protocol
python -m unittest discover -s tests -v
```

An identical protocol is left in place; a different protocol cannot silently replace it. A changed dataset or split requires a new shared protocol and rerunning comparable models.

## Proposed team division

| Person | Model work | Additional responsibility |
|---|---|---|
| Павел | One DeBERTa-v3 or ModernBERT encoder | Shared splits, evaluation contract and final integration |
| Анна | Word/character TF-IDF and linear classifiers | Sparse-model ablations and normalization experiments |
| Владимир | Stylometric features and classifiers | Feature interpretation, provider/class error analysis and shared formatting transformations |

The two teammate assignments are a proposal. Everyone exports the same OOF format and writes their own method/results section. Use one shared transformed/paraphrased dataset when evaluating robustness. A sparse/style or probability blend is a later joint experiment. Branch each model's work from the commit containing this protocol.
