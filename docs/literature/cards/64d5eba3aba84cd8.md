# Name That LLM | Who am I?

Independent source check: **2 supported factual claims**. [Claim verdicts](../claim-verdicts.jsonl) · [Evidence registry](../evidence.jsonl).

- Source ID: `64d5eba3aba84cd8`
- Primary source: [Name That LLM | Who am I?](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i)
- Authors: Roman Tamrazov
- Access: primary page/API snapshot or statically inspected code; captured 2026-12-03 18:41 MSK.

## Findings and evidence

- The latest code adds a family-only stylometry residual. A grouped cross-validation reliability estimate gates the correction; within-family mixing preserves family probability mass on top of an existing ensemble.
  Evidence `6b90cc18d9198caf`; locator: `data/archive/romantamrazov__name-that-llm-who-am-i/v033__scriptVersionId-363223110/source.ipynb: cell[0] provenance; cell[3] apply_grouped_style_residual; cell[4] inference (zero-based cell indices)`.
- API version-score snapshot: latest completed version 33 public balanced accuracy 0.659; best completed scored historical version 32 public balanced accuracy 0.660. Metric is competition public-LB mean per-class recall, not local CV; baseline for this descriptive inventory is not applicable. These are retrieved scores, not our reproductions.
  Evidence `9cb7e890d41f8542`; locator: `data/romantamrazov__name-that-llm-who-am-i.scores.json: versions[version_number=33] and versions[version_number=32]`.

## Limitations and course transfer (researcher inference)

A compact sibling specialist is a reasonable later ablation, but this score cannot be credited to stylometry alone.
