# Proposed revision to the Name That LLM project plan

Prepared 3 December 2026. This is a proposal for the next experiment phase; the accepted [project proposal](../proposal.md) and short README remain the reference for the original scope. The supporting analysis is in [the literature review](literature-review.md).

## Decision

Keep the two original questions: which signals identify a generator, and how attribution changes when those signals are altered. Keep TF-IDF, interpretable style features and one fine-tuned encoder as the core comparison. The main changes are a stricter common evaluation protocol, two distinct transformation experiments, and a smaller optional scope.

The reviewed local data has 150 prompt groups with nearly balanced generator counts. The test uses unseen prompts and does not expose their IDs. These conditions favour a controlled comparison of independent-passage classifiers. They do not establish the hidden batch structure needed by peer centring or assignment heuristics. [data audit](https://www.kaggle.com/competitions/name-that-llm/data) ([E:59089e412acc7b68](literature/evidence.jsonl#L111)); [official data description](https://www.kaggle.com/competitions/name-that-llm/data) ([E:48d5cfe4e7cd57b6](literature/evidence.jsonl#L110)); [test-group assumptions](https://www.kaggle.com/competitions/name-that-llm/discussion/750213) ([E:a7cc70aa55ffa0f3](literature/evidence.jsonl#L158)).

## Changes from the original plan

| Keep | Change or add | Defer |
|---|---|---|
| Word/character TF-IDF, style features, one encoder | One saved prompt-to-fold assignment; preprocessing and selection inside training partitions | Broad model/LoRA sweeps |
| Markdown/punctuation removal | Frozen raw-trained evaluation **and** separately labelled matched-view retraining | Treating one transformed score as a complete robustness result |
| Non-candidate paraphrasing | A bounded paired sample with source/rewriter metadata, length and fidelity checks | Large-scale generation or targeted adversarial rewriting |
| Balanced accuracy and macro-F1 | Paired OOF predictions, prompt-group uncertainty, per-class and provider-blocked confusion | Tuning against repeated public submissions |
| Kaggle evaluation as an additional check | Exact notebook/model/data versions and offline output validation | Reproducing a whole high-scoring public ensemble |

These are scope recommendations. The evidence motivates them but does not predict their gains on our dataset. Sparse/style improvements have been reported under official-data-only grouped CV; the more ambitious encoder/blend report includes external pretraining, so its score is not our official-only target. [official-only style baseline](https://www.kaggle.com/competitions/name-that-llm/discussion/750664) ([E:d764099292584160](literature/evidence.jsonl#L89)); [fold-honest encoder protocol](https://www.kaggle.com/competitions/name-that-llm/discussion/761763) ([E:6c3339b2bc2c85aa](literature/evidence.jsonl#L99)); [fold-honest encoder results](https://www.kaggle.com/competitions/name-that-llm/discussion/761763) ([E:548617de2ae6b8d1](literature/evidence.jsonl#L98)).

## Shared evaluation contract

1. Save a deterministic five-fold split by `prompt_id`, checking class coverage and zero prompt overlap. Keep an inner group split for hyperparameter/checkpoint choices. Run a random-row split only as a clearly labelled diagnostic for the same cheap pipeline; never use it to select the final model.
2. Fit vocabulary, IDF, scalers, any feature selection, calibration and pairing rules using training partitions only. Save one OOF prediction row per original example with `id`, fold, true label, predicted label and the full class-score vector in a fixed label order.
3. Compute balanced accuracy and macro-F1 on the same OOF rows for every arm. Report per-class recall and confusion. Estimate uncertainty by resampling prompt groups, keeping all related answers and transformations together.
4. Keep the first comparison official-data-only. If an external-data arm is later added, record generator/version, prompt provenance, date and generation settings, and check overlap with the official prompt groups before training.
5. Measure tokenizer-length coverage before choosing encoder truncation. Add a length-only diagnostic and inspect whether gains are concentrated in formatting or length ranges. Use documented provider labels for the coarse error analysis; do not assume proprietary models share an architecture simply because they share a provider.

The grouping choice follows the actual unseen-prompt target and direct attribution precedents. The five-fold/inner-split/uncertainty choices above are our proposed protocol, not fixed competition requirements. The training labels are already nearly balanced, so inverse-frequency loss weighting is a small optional ablation rather than the main idea. Balanced accuracy does not justify forcing uniform prediction counts. [official data description](https://www.kaggle.com/competitions/name-that-llm/data) ([E:48d5cfe4e7cd57b6](literature/evidence.jsonl#L110)); [TURINGBENCH split](https://aclanthology.org/2021.findings-emnlp.172.pdf) ([E:bf776987506b3fcb](literature/evidence.jsonl#L6)); [data audit](https://www.kaggle.com/competitions/name-that-llm/data) ([E:59089e412acc7b68](literature/evidence.jsonl#L111)); [official evaluation](https://www.kaggle.com/competitions/name-that-llm/overview) ([E:567de14540c1e830](literature/evidence.jsonl#L49)); [AISPACE method](https://aclanthology.org/2024.semeval-1.212.pdf) ([E:595ae1017033c4ac](literature/evidence.jsonl#L20)).

## Core experiments and done criteria

| ID | Experiment | Done criterion | Resource |
|---|---|---|---|
| E0 | Data and evaluation | Dataset hash, saved folds, duplicate/coverage audit, common metric function and OOF format | CPU |
| E1 | Sparse baseline | Word and character TF-IDF individually and combined with a regularized linear classifier; same grouped folds; saved OOF predictions | CPU |
| E2 | Interpretable controls | Style-only, length-only and sparse+style results; feature definitions and examples of major confusions | CPU |
| E3 | One encoder | One DeBERTa-v3 or ModernBERT recipe selected before the main comparison; fold-local adaptation/checkpoint selection; OOF predictions and tokenizer-coverage report | One L40 at a time |
| E4 | Formatting interventions | Frozen tests for every core model; matched-view refits for sparse, style and sparse+style only; per-class deltas and changed-example inspection | CPU plus encoder inference; encoder refits optional |
| E5 | Paraphrase study | Initially 180 paired passages, ten per label; at most one retry per passage; manual fidelity review of 36 pairs; same-subset original/transformed metrics | At most 360 generation attempts and two GPU-hours on one L40 |
| E6 | Deliverable | Reproducible code, comparison and error-analysis tables, 3–5-page course report, 5–7-minute presentation and offline notebook format smoke test | CPU/GPU as required |

Use a small predefined hyperparameter budget. A single well-controlled encoder result is more useful for this deadline than an unfinished search over both encoder families. If an encoder and the sparse branch make complementary errors, add one simple probability blend selected on inner/held-out predictions. The literature and community examples motivate this comparison; a blend is not presumed to win. [TURINGBENCH results](https://aclanthology.org/2021.findings-emnlp.172.pdf) ([E:0a55ecd0e3d9c1ce](literature/evidence.jsonl#L3)); [AISPACE development results](https://aclanthology.org/2024.semeval-1.212.pdf) ([E:2ebfa4dddfb025fa](literature/evidence.jsonl#L19)); [fold-honest encoder results](https://www.kaggle.com/competitions/name-that-llm/discussion/761763) ([E:548617de2ae6b8d1](literature/evidence.jsonl#L98)); [Xu writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/writeups/guanshuo-xu-2nd-place-solution-with-code-and-data) ([E:814d710dc19d0688](literature/evidence.jsonl#L73)).

At the Dec 4 feasibility gate, time one encoder pilot and a small rewriter batch. Allocate at most eight L40 GPU-hours to E3, including pilot/selection and the five outer-fold fits; choose a smaller encoder or narrower selection budget at that gate if necessary. These are proposed resource caps, not measured runtimes. E4 matched-view encoder retraining is outside the core allocation and requires a separate budget.

## Define the two transformation protocols explicitly

| Protocol | Training data | Evaluation data | Question |
|---|---|---|---|
| Frozen-model robustness | Original texts; classifier, vocabulary and scalers fixed | Original and transformed versions of the same held-out texts | How much does an existing model depend on the removed cues? |
| Matched-view recoverability | Transformed training texts; preprocessing and classifier refitted within folds | The same transformation on held-out texts | How much attribution information remains available in that view? |

The required E4 matrix is: sparse, style and sparse+style under both protocols for each of the two transformations; the encoder under the frozen protocol for both transformations. Original-text results are the reference cells. Matched-view encoder refits are optional, so the core schedule does not hide another set of encoder training runs.

Compare each transformed condition with its own original-text reference and preserve group membership. Report changes in text length and inspect whether meaningful content was removed. The fingerprinting study's view-wise results do not establish frozen-model robustness, and the strong peer-centred representation assumes peer test responses that our ordinary input does not provide. [fingerprinting transformed views](https://arxiv.org/html/2610.28434v1) ([E:bacaabd337b61797](literature/evidence.jsonl#L44)); [fingerprinting protocol](https://arxiv.org/html/2610.28434v1) ([E:eb0d4f713b31a4b9](literature/evidence.jsonl#L45)).

For paraphrasing, retain the original label as the upstream origin and separately record the rewriter. Preselect 180 passages, ten per label and spread across prompt groups, before seeing transformed-model performance. Permit one retry for a failed rewrite, for at most 360 attempts. Manually inspect 36 successful pairs, two per label where available. Report missing/failed rewrites and evaluate originals on exactly the successful paired subset; disclose any missing label coverage. A confidence or accuracy change can reflect the rewriter's style or content drift as well as cue removal. [ForgePrint protocol](https://arxiv.org/html/2609.38831v1) ([E:aa4f4bfb8b22a015](literature/evidence.jsonl#L103)); [authorship style probes](https://aclanthology.org/2023.tacl-1.80.pdf) ([E:b0373faa444b681b](literature/evidence.jsonl#L150)); [paraphraser-signature hypothesis](https://arxiv.org/html/2402.11638v1) ([E:b62f83d342547c20](literature/evidence.jsonl#L93)).

At the Dec 4 timing gate, use a locally runnable non-candidate rewriter. If the planned sample will not fit the allocation of two GPU-hours on one L40, reduce the sample to 90 passages, five per label, with at most 180 attempts and an 18-pair manual audit. Make that choice before generation/results, and describe the smaller arm as exploratory. If neither configuration is feasible, renegotiate this arm rather than silently substituting an uncontrolled rewrite. Paid API generation is a separate resource decision.

## Optional work, ordered by value

1. **Small sparse/encoder blend**, if paired errors show complementarity and selection stays inside the evaluation contract.
2. **Frozen open embeddings plus a linear head**, as a cheap representation control if suitable offline weights are available.
3. **One provenance-audited external-data arm**, separating architecture from added-data effects. Inspect overlap, served-model labels and generation settings first. [Open Pool provenance audit](https://www.kaggle.com/competitions/name-that-llm/discussion/752766) ([E:acc83b4abf470420](literature/evidence.jsonl#L269)).
4. **Contrastive pairing inside training folds**, using the same encoder and budget as the CE baseline. The corrected WhosAI comparison does not establish a matched-label win; this remains a hypothesis. [WhosAI subset comparison](https://arxiv.org/pdf/2407.09364v2) ([E:859e648740c57eda](literature/evidence.jsonl#L169)).

Do not put full public-pool reproduction, test-time clustering/centering/assignment, source-conditioned LM training, or probability features for every candidate on the critical path. They change assumptions or cost substantially. Candidate-likelihood work also has uneven access across open and proprietary targets. [batch-trick comparison](https://www.kaggle.com/competitions/name-that-llm/discussion/750390) ([E:cf7ce487a3584a57](literature/evidence.jsonl#L67)); [GLM likelihood source](https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4?scriptVersionId=369113921) ([E:405fff50435f0692](literature/evidence.jsonl#L57)); [ATLAS method](https://arxiv.org/html/2610.19583v1) ([E:6e519f34dd535a21](literature/evidence.jsonl#L225)); [DetectGPT access assumptions](https://arxiv.org/html/2301.11305v2) ([E:7df86e0232fbcf7e](literature/evidence.jsonl#L203)).

## Proposed schedule

Dates are in MSK. Responsibilities below are roles to divide among the three teammates, not assignments already agreed with them.

| Date | Milestone | Parallel responsibility |
|---|---|---|
| Dec 4 | E0 fixed; E1 running; encoder and rewriter timing gates passed, budgets/sample size frozen | Data/evaluation, sparse/style, encoder |
| Dec 5–6 | E1–E3 OOF results available on the common protocol | Each method owner supplies predictions and a short method description |
| Dec 7 | E4 complete; error review; choose the paired paraphrase sample | Robustness lead with model owners |
| Dec 8 | E5 complete; optional blend only if core results are stable | Analysis and notebook packaging |
| Dec 9–10 | Report, figures, reproduction by another teammate and presentation | Shared review; one person owns final integration |
| Dec 11 | Course submission | Final artifact and explanation check |

```mermaid
flowchart LR
    D["E0: data and common folds"] --> S["E1–E2: sparse and style controls"]
    D --> E["E3: one encoder"]
    S --> R["E4: paired formatting tests"]
    E --> R
    R --> P["E5: bounded paraphrase study"]
    E --> B["Optional: small OOF blend"]
    P --> F["E6: report and reproducible notebook"]
    B --> F
```

## What the final report should be able to say

- Which method works best on **our** held-out prompts, with uncertainty and class-level errors.
- Whether formatting and lexical cues explain part of that result, separating frozen-model sensitivity from refitted recoverability.
- What changed after a documented rewriter intervention, including fidelity failures and migration toward other candidate labels.
- Which conclusions hold only for this candidate set and generation/data protocol.

Include the source references and a short AI-assistance statement in the course report. Each method owner should be able to explain the implementation, validation and conclusions during the presentation.

Kaggle packaging is a separate engineering gate: the notebook must run offline within the documented runtime limit and write a valid `submission.parquet`. The preview verifies execution/format only. A competition score is additional evidence, not a substitute for the controlled course experiments. [submission requirements](https://www.kaggle.com/competitions/name-that-llm/overview) ([E:c98835b673dd612c](literature/evidence.jsonl#L52)); [code requirements](https://www.kaggle.com/competitions/name-that-llm/overview/code-requirements) ([E:2509d6fac4faa3c6](literature/evidence.jsonl#L77)); [data audit](https://www.kaggle.com/competitions/name-that-llm/data) ([E:59089e412acc7b68](literature/evidence.jsonl#L111)).
