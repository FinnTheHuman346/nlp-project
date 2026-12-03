# Can AI-Generated Text be Reliably Detected?

Independent source check: **4 supported factual claims**. [Claim verdicts](../claim-verdicts.jsonl) · [Evidence registry](../evidence.jsonl).

Source `bb58e1dce57ecd0d` · 2023 · Sadasivan, Vinu Sankar, Kumar, Aounon, Balasubramanian, Sriram, Wang, Wenxiao, Feizi, Soheil.

Primary: [arXiv:2303.11156v4 (2025-01-17), originating in 2023; primary HTML](https://arxiv.org/html/2303.11156v4). Full text accessible; focused reading of methods, evaluation, results and limitations.

## Summary, scope and method

The paper tests recursive paraphrasing and spoofing against binary detectors, and bounds achievable discrimination by distributional total variation. Main attacks use XSum-derived generations and neural paraphrasers; detector training is unchanged during attack evaluation. [evidence `32591487db277d68`; claim `f3274a1b3070932d`]

## Numeric evidence (author-reported)

| Result and conditions | Locator | Evidence / claim |
|---|---|---|
| For watermarked OPT-13B on XSum, watermark-detector TPR at 1% FPR is 99.8% before attack and 80.7% after one DIPPER paraphrase. | Section 2.3; Figures 3–4 | `ab9b3af95ce3c5f2` / `caad2e2d49b31991` |
| On the same watermarked OPT-13B/XSum setup, one LLaMA-2-7B-Chat paraphrase yields 54.6% TPR at 1% FPR, versus 99.8% before attack. | Section 2.3; Figures 3–4 | `57f07c9149cac29d` / `8fc572261d61a78d` |

## Authors’ conclusion

Rewriting can weaken detection; distributional overlap limits any text-only detector. [evidence `ff7e19a64b2082ea`; claim `16dedb9c3b129e53`]

## Critical assessment and project transfer (reader inference)

The bound does not prove that our finite closed-set attribution task is impossible. Preserve semantic fidelity checks and distinguish the original generator from the rewriting model. These watermark scores do not estimate multiclass attribution accuracy.

Citable factual theses are the method, result rows and authors’ conclusion above; their claim IDs map to `claims.jsonl`.
