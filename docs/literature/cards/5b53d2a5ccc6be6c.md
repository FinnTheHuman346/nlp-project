# New here? Grouped CV that tracks the LB, CPU baseline code (LB 0.353), pitfalls, 2xT4 tips

Independent source check: **2 supported factual claims**. [Claim verdicts](../claim-verdicts.jsonl) · [Evidence registry](../evidence.jsonl).

- Source ID: `5b53d2a5ccc6be6c`
- Primary source: [New here? Grouped CV that tracks the LB, CPU baseline code (LB 0.353), pitfalls, 2xT4 tips](https://www.kaggle.com/competitions/name-that-llm/discussion/750390)
- Authors: Adisak Sukul
- Access: primary page/API snapshot or statically inspected code; captured 2026-12-03 18:41 MSK.

## Findings and evidence

- The post provides case-preserving character/word TF-IDF code with vocabulary fitted inside prompt-grouped folds and warns about test-layout tricks, aggressive cleaning and inference constraints.
  Evidence `09d53537d438d22c`; locator: `data/selected-discussions.json: discussion_id=750390; body: CPU baseline code and pitfalls`.
- Author-reported TF-IDF grouped CV 0.3426 (rounded 0.343) and public LB 0.353. Adding clustering plus Hungarian assignment scored 0.344; adding cluster centring scored 0.329. Metric: balanced accuracy; the comparisons are participant-reported, not independently retrieved submission records.
  Evidence `cf7ce487a3584a57`; locator: `data/selected-discussions.json: discussion_id=750390; body: CPU baseline code; A trick that backfired`.

## Limitations and course transfer (researcher inference)

This is a practical follow-on to the smaller official baseline. Its later GPU and data-policy advice is participant guidance; consult official rules for policy.
