# 0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote

Independent source check: **2 supported factual claims**. [Claim verdicts](../claim-verdicts.jsonl) · [Evidence registry](../evidence.jsonl).

- Source ID: `53cdadbe6f8b1cfa`
- Primary source: [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote)
- Authors: Vladislav Lavrentev
- Access: primary page/API snapshot or statically inspected code; captured 2026-12-03 18:41 MSK.

## Findings and evidence

- The current version adds a GPT sibling correction gated by agreement with the trained Qwen reader. It combines a shared reader ensemble with paired GLM likelihood classifiers and reports using the held-out panel during setting selection.
  Evidence `fa606efa26915e6e`; locator: `data/archive/lightningv08__0-730-qwen3-8-27b-pb115-54-feature-glm-vote/v034__scriptVersionId-376807582/source.ipynb: cell[0] Prompt-disjoint validation; cell[28] prefix_variant_stage.py; cell[32] family_update.py; cell[33] final processing (zero-based cell indices)`.
- API version-score snapshot: latest completed version 34 public balanced accuracy 0.727; best completed scored historical version 22 public balanced accuracy 0.730. Metric is competition public-LB mean per-class recall, not local CV; baseline for this descriptive inventory is not applicable. These are retrieved scores, not our reproductions.
  Evidence `137b5ddf8f4f0bfe`; locator: `data/lightningv08__0-730-qwen3-8-27b-pb115-54-feature-glm-vote.scores.json: versions[version_number=34] and versions[version_number=22]`.

## Limitations and course transfer (researcher inference)

A held-out panel used to select settings is a development set. Prefer a sealed final prompt split; the headline best historical score is not the current-version score.
