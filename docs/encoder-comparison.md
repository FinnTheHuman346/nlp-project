# Encoder comparison with the classical notebook

Anna's `01_classical_baselines.ipynb` reports mean five-fold balanced accuracy of 0.3293103448275862 for combined word/character TF-IDF with logistic regression, C=50. It uses unshuffled GroupKFold and fits on all 120 outer-training prompts. Its 0.358568 TF-IDF/CatBoost ensemble score is pooled OOF balanced accuracy, a slightly different aggregation; C and ensemble weights were selected on the reported CV scores.

The original shared protocol remains in `protocol/`. For this comparison, [protocol/anna-groupkfold](../protocol/anna-groupkfold/) freezes the notebook's unshuffled outer folds and adds prompt-disjoint inner validation. Its identity is `27814285d5038e03`. Reproduce it with:

```bash
python -m name_that_llm.protocol --data ~/ai/nlp-project/data/train.csv \
  --output protocol/anna-groupkfold --no-shuffle
```

Reproduce the fixed C=50 baseline, including probabilities in the shared OOF format:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python -m name_that_llm.classical_baseline \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --output ~/ai/nlp-project/encoder/beat-baseline/anna-c50
```

## Epoch selection and refit

[encoder_selection.py](../name_that_llm/encoder_selection.py) first trains on 96 inner-training prompts and selects an epoch using 24 inner-validation prompts. The `select` stage never tokenizes or predicts the outer-test texts. It then starts again from the pinned pretrained model and fits all 120 outer-training prompts for the selected number of epochs. The linear schedule and warmup are recalculated for that refit duration. Refit performs no validation or checkpoint selection; it predicts the 30 outer-test prompts once at the end.

The initial longer recipe is [deberta-v3-base-20ep.json](../configs/deberta-v3-base-20ep.json), with 20 maximum selection epochs and learning rate 2e-5. It retains the model revision, precision, batch sizes and seed of the three-epoch pilot. Every fold independently selects its epoch; the held-out fold never participates in that decision.

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false \
  python -m name_that_llm.encoder_selection select \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --config configs/deberta-v3-base-20ep.json \
  --output ~/ai/nlp-project/encoder/beat-baseline/deberta-20ep --folds 0
```

Use `refit` to refit a completed selection, or `run` to select and refit sequentially for the requested `--folds 0 1 2 3 4`. A completed compatible selection is reused; a started refit is never overwritten. Use `collect` with the same arguments after all folds complete. It writes complete OOF metrics; the command prints both pooled BA and mean fold BA for comparison with the notebook.

Each fold records inner partition IDs, the full validation history, selected epoch, refit configuration, outer-training/test IDs, source and data identities, final model/tokenizer, probabilities and metrics. The new workflow identifies runs by source hashes, recipe, environment and data; Git revision remains provenance, so a documentation-only commit does not invalidate the run. Inference uses the existing local-checkpoint command described in [encoder.md](encoder.md).
