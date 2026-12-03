# GenAI Content Detection Task 3: Cross-Domain Machine Generated Text Detection Challenge

Independent source check: **4 supported factual claims**. [Claim verdicts](../claim-verdicts.jsonl) · [Evidence registry](../evidence.jsonl).

Source `4aefeea1452b3ed8` · 2025 · Liam Dugan, Andrew Zhu, Firoj Alam, Preslav Nakov, Marianna Apidianaki, Chris Callison-Burch.

Primary: [GenAIDetect 2025 final PDF; title includes “Challenge”](https://aclanthology.org/2025.genaidetect-1.45.pdf). Full text accessible; focused reading of methods, evaluation, results and limitations.

## Summary, scope and method

This RAID shared task trains detectors on a fixed known collection of domains, models and attacks. Test documents and their generations are separated from training. Evaluation is binary TPR at a calibrated false-positive rate, despite some multiclass-trained systems. [evidence `36e93acc135e87b9`; claim `0f11cad65624849d`]

## Numeric evidence (author-reported)

| Result and conditions | Locator | Evidence / claim |
|---|---|---|
| Nonadversarial Subtask A TPR at FPR=5%: Leidos v1.0.3 99.4%; Binoculars baseline 79.0%; test domains and generators are represented in training. | Table 4, p. 381 (PDF p. 5), Total column | `8b9a86632cf8f680` / `16780ed73ee0e0ee` |
| Known-attack Subtask B TPR at FPR=5%: Leidos v1.0.2 97.7%; Binoculars baseline 71.3%; attack families are available during training. | Table 5, p. 382 (PDF p. 6), Total column | `d100f61a402e91d2` / `e4f578b265106176` |

## Authors’ conclusion

High detection performance is achievable when the tested distribution and attacks are represented during development. [evidence `0500223a4a974caa`; claim `972004277f3929af`]

## Critical assessment and project transfer (reader inference)

This supports a strong supervised baseline in our fixed candidate set, not universal detector robustness. Separate known-transformation augmentation from frozen tests on unseen edits or paraphrasers; reported detection scores are not multiclass attribution scores.

Citable factual theses are the method, result rows and authors’ conclusion above; their claim IDs map to `claims.jsonl`.
