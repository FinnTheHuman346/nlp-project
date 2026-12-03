# Forging LLM Authorship Fingerprints with Targeted Rewriting

Independent source check: **4 supported factual claims**. [Claim verdicts](../claim-verdicts.jsonl) · [Evidence registry](../evidence.jsonl).

Source `7bdbfa13e18b21ca` · 2026 · Yuan, Haohan, Chen, Simin, Niu, Xi, Guo, Hanqing, Xu, Depeng, Zhang, Haopeng.

Primary: [arXiv:2609.38831v1 (2026-09-30); primary HTML](https://arxiv.org/html/2609.38831v1). Full text accessible; focused reading of methods, evaluation, results and limitations.

## Summary, scope and method

ForgePrint searches source-to-target rewrite operators, distils selected rewrites, and refines factuality. Attack-development and evaluator corpora have disjoint documents. Frozen held-out attribution evaluators are trained on clean, domain-matched summaries and never queried by the attacker. [evidence `aa4f4bfb8b22a015`; claim `b93d4fdcf72ff686`]

## Numeric evidence (author-reported)

| Result and conditions | Locator | Evidence / claim |
|---|---|---|
| Target attack success rate averaged across held-out evaluators on CNN/DM: ForgePrint-4B 70.15%; ForgePrint Teacher 54.08%; augmented zero-shot Teacher-backbone baseline 39.29%. | Table 2, CNN/DM ASR column; Section 5 metrics | `73d0f66c5d1c1c87` / `3a09d53507bacff9` |
| Across-domain target ASR: ForgePrint-4B 60.81 ± 0.54%; Planner TST student-backbone baseline 33.11 ± 0.40%. AlignScore against source documents: 0.659 versus 0.329; ASR intervals are document-clustered 95% bootstrap half-widths. | Table 2, Macro4 ASR and Align columns | `46df592ea2a532d0` / `e97729f877c6c091` |

## Authors’ conclusion

Predictable fingerprints can be redirected toward a chosen model without authenticating that model as the source. [evidence `3fbdec55b948770f`; claim `76d799b250b3931d`]

## Critical assessment and project transfer (reader inference)

Treat paraphrasing as new authorship intervention. Report original-label retention separately from target attraction and content preservation. This targeted grey-box attack is stronger and costlier than our generic non-candidate paraphraser; do not equate them.

Citable factual theses are the method, result rows and authors’ conclusion above; their claim IDs map to `claims.jsonl`.
