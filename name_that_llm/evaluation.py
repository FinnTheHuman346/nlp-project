"""Validate OOF probabilities against the shared split and compute common metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .protocol import load_data, load_protocol


def probability_columns(labels):
    return [f"p__{label}" for label in labels]


def _check_probabilities(probabilities, n_rows, n_classes):
    values = np.asarray(probabilities, dtype=float)
    if values.shape != (n_rows, n_classes):
        raise ValueError(f"Expected probability shape {(n_rows, n_classes)}, got {values.shape}")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Probabilities must be finite and between zero and one")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Probability rows must sum to one")
    return values


def prediction_frame(rows, probabilities, classes, *, fold, protocol):
    """Build one outer-test prediction batch, aligning the model's class order."""
    classes = list(classes)
    if len(classes) != len(set(classes)) or set(classes) != set(protocol.labels):
        raise ValueError("Model classes must match the complete protocol label set")
    if not {"id", "prompt_id", "model"}.issubset(rows.columns) or rows.empty:
        raise ValueError("Prediction rows need id, prompt_id and model")
    expected_folds = rows["prompt_id"].map(protocol.fold_by_prompt)
    if fold not in range(protocol.n_splits) or not expected_folds.eq(fold).all():
        raise ValueError("Prediction rows do not belong to the requested outer test fold")
    values = _check_probabilities(probabilities, len(rows), len(classes))
    values = values[:, [classes.index(label) for label in protocol.labels]]
    result = pd.DataFrame({
        "id": rows["id"].to_numpy(), "fold": fold,
        "protocol_id": protocol.protocol_id,
        "y_true": rows["model"].to_numpy(),
        "y_pred": np.asarray(protocol.labels)[values.argmax(axis=1)],
    })
    for i, name in enumerate(probability_columns(protocol.labels)):
        result[name] = values[:, i]
    return result


def _metrics(truth, predicted, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=list(labels), zero_division=0)
    return {
        "n_rows": len(truth),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=list(labels), average="macro", zero_division=0)),
        "per_class": [{"label": label, "support": int(support[i]),
                       "precision": float(precision[i]), "recall": float(recall[i]),
                       "f1": float(f1[i])} for i, label in enumerate(labels)],
        "confusion_matrix": {"labels": list(labels), "counts": confusion_matrix(truth, predicted, labels=list(labels)).tolist()},
    }


def _group_intervals(truth, predicted, groups, labels, *, resamples, seed):
    if resamples <= 0:
        raise ValueError("bootstrap_resamples must be positive")
    group_codes, unique_groups = pd.factorize(groups, sort=True)
    label_ids = {label: i for i, label in enumerate(labels)}
    counts = np.zeros((len(unique_groups), len(labels), len(labels)), dtype=np.int64)
    np.add.at(counts, (group_codes, [label_ids[x] for x in truth], [label_ids[x] for x in predicted]), 1)
    weights = np.random.default_rng(seed).multinomial(
        len(unique_groups), np.full(len(unique_groups), 1 / len(unique_groups)), size=resamples)
    matrices = np.einsum("bg,gij->bij", weights, counts)
    actual_support = matrices.sum(axis=2)
    predicted_support = matrices.sum(axis=1)
    if (actual_support == 0).any():
        raise ValueError("Some group-bootstrap samples lack a class; this interval protocol needs complete class coverage")
    correct = np.diagonal(matrices, axis1=1, axis2=2)
    ba = (correct / actual_support).mean(axis=1)
    macro_f1 = (2 * correct / (actual_support + predicted_support)).mean(axis=1)
    return {"unit": "prompt_id", "resamples": resamples, "seed": seed, "confidence": 0.95,
            "balanced_accuracy": np.quantile(ba, [0.025, 0.975]).tolist(),
            "macro_f1": np.quantile(macro_f1, [0.025, 0.975]).tolist()}


def evaluate_predictions(data, predictions, protocol, *, fold=None, bootstrap_resamples=1000, bootstrap_seed=42):
    protocol.validate_frame(data)
    if fold is not None and fold not in range(protocol.n_splits):
        raise ValueError(f"Unknown fold: {fold}")
    reference = data if fold is None else protocol.split(data, fold).test
    columns = {"id", "fold", "protocol_id", "y_true", "y_pred", *probability_columns(protocol.labels)}
    if set(predictions.columns) != columns or predictions.columns.duplicated().any():
        raise ValueError("Prediction columns do not match the shared OOF format")
    if predictions["id"].duplicated().any():
        raise ValueError("Prediction IDs must be unique")
    if set(predictions["id"]) != set(reference["id"]):
        missing = set(reference["id"]) - set(predictions["id"])
        extra = set(predictions["id"]) - set(reference["id"])
        raise ValueError(f"Prediction ID coverage mismatch: {len(missing)} missing, {len(extra)} extra")
    if not predictions["protocol_id"].eq(protocol.protocol_id).all():
        raise ValueError("Predictions use a different protocol_id")
    predictions = predictions.sort_values("id").reset_index(drop=True)
    truth = reference.set_index("id").loc[predictions["id"]]
    expected_fold = truth["prompt_id"].map(protocol.fold_by_prompt).to_numpy()
    if not np.array_equal(pd.to_numeric(predictions["fold"], errors="raise").to_numpy(), expected_fold):
        raise ValueError("Prediction folds do not match prompt assignments")
    if not np.array_equal(predictions["y_true"].to_numpy(), truth["model"].to_numpy()):
        raise ValueError("y_true differs from the reference training labels")
    probabilities = _check_probabilities(predictions[probability_columns(protocol.labels)], len(truth), len(protocol.labels))
    predicted = np.asarray(protocol.labels)[probabilities.argmax(axis=1)]
    if not np.array_equal(predictions["y_pred"].to_numpy(), predicted):
        raise ValueError("y_pred must be argmax in the protocol label order")
    result = {"protocol_id": protocol.protocol_id, "data_fingerprint": protocol.metadata["data_fingerprint"],
              "scope": "oof" if fold is None else f"outer_fold_{fold}",
              **_metrics(truth["model"].to_numpy(), predicted, protocol.labels)}
    result["per_fold"] = []
    for number in sorted(set(expected_fold)):
        mask = expected_fold == number
        scores = _metrics(truth["model"].to_numpy()[mask], predicted[mask], protocol.labels)
        result["per_fold"].append({"fold": int(number), "n_rows": int(mask.sum()),
                                   "balanced_accuracy": scores["balanced_accuracy"], "macro_f1": scores["macro_f1"]})
    result["group_bootstrap_95ci"] = _group_intervals(
        truth["model"].to_numpy(), predicted, truth["prompt_id"].to_numpy(), protocol.labels,
        resamples=bootstrap_resamples, seed=bootstrap_seed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("protocol"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    predictions = pd.read_csv(args.predictions, dtype={"id": str, "y_true": str, "y_pred": str,
                                                     "protocol_id": str}, keep_default_na=False)
    result = evaluate_predictions(load_data(args.data), predictions, protocol, fold=args.fold,
                                  bootstrap_resamples=args.bootstrap_resamples, bootstrap_seed=args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"{result['scope']}: balanced_accuracy={result['balanced_accuracy']:.6f}, macro_f1={result['macro_f1']:.6f}, n={result['n_rows']}")


if __name__ == "__main__":
    main()
