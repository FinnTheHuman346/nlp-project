"""Evaluate sparse and stylometric baselines on the frozen team protocol."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from .protocol import load_data, load_protocol
from .evaluation import prediction_frame, evaluate_predictions
from .classical_features import transform


def build_tfidf(kind, C):
    def vectorizer(analyzer, grams):
        return TfidfVectorizer(analyzer=analyzer, ngram_range=grams,
                               min_df=2, lowercase=False, sublinear_tf=True)
    branches = [('word', vectorizer('word', (1, 2))), ('char', vectorizer('char', (2, 5)))]
    features = FeatureUnion(branches) if kind == 'combined' else dict(branches)[kind]
    return Pipeline([('features', features), ('clf', LogisticRegression(C=C, max_iter=1000, random_state=42))])


def build_catboost():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=500, depth=5, learning_rate=0.05,
                              loss_function='MultiClass', random_seed=42,
                              verbose=False, allow_writing_files=False, thread_count=4)


def aligned(model, X, labels):
    classes = list(model.classes_)
    return model.predict_proba(X)[:, [classes.index(label) for label in labels]]


def run(data, protocol, output, folds, sparse_only=False):
    labels = protocol.labels
    names = ['word', 'char', 'combined', 'combined_tuned']
    if not sparse_only:
        names += ['length', 'style', 'ensemble']
    parts = {name: [] for name in names}
    selection = []
    for fold in folds:
        split = protocol.split(data, fold)
        tr, va, te, full = split.train, split.valid, split.test, split.train_full
        print(f'Fold {fold}: train={len(tr)}, val={len(va)}, test={len(te)}', flush=True)
        val_probs = {}
        test_probs = {}
        for kind in ('word', 'char', 'combined'):
            model = build_tfidf(kind, 1)
            model.fit(full.text, full.model)
            test_probs[kind] = aligned(model, te.text, labels)
        candidates = []
        for C in (0.1, 1, 5, 10, 50):
            model = build_tfidf('combined', C).fit(tr.text, tr.model)
            p = aligned(model, va.text, labels)
            score = balanced_accuracy_score(va.model, np.asarray(labels)[p.argmax(axis=1)])
            candidates.append((score, C, p))
        score, C, val_probs['combined_tuned'] = max(candidates, key=lambda x: (x[0], -x[1]))
        model = build_tfidf('combined', C).fit(full.text, full.model)
        test_probs['combined_tuned'] = aligned(model, te.text, labels)
        choice = {'fold': fold, 'C': C, 'inner_balanced_accuracy': float(score)}
        if not sparse_only:
            Xtr, Xva, Xte, Xfull = map(lambda x: transform(x.text), (tr, va, te, full))
            style = build_catboost().fit(Xtr, tr.model)
            val_probs['style'] = aligned(style, Xva, labels)
            style = build_catboost().fit(Xfull, full.model)
            test_probs['style'] = aligned(style, Xte, labels)
            cols = ['n_chars', 'n_words']
            length = build_catboost().fit(Xfull[cols], full.model)
            test_probs['length'] = aligned(length, Xte[cols], labels)
            def blend_score(a):
                p = a*val_probs['combined_tuned'] + (1-a)*val_probs['style']
                return balanced_accuracy_score(va.model, np.asarray(labels)[p.argmax(axis=1)])
            alpha = max(np.linspace(0, 1, 21), key=lambda a: (blend_score(a), -abs(a-0.5)))
            test_probs['ensemble'] = alpha*test_probs['combined_tuned'] + (1-alpha)*test_probs['style']
            choice.update(tfidf_weight=float(alpha), ensemble_inner_balanced_accuracy=float(blend_score(alpha)))
        selection.append(choice)
        for name in names:
            parts[name].append(prediction_frame(te, test_probs[name], labels, fold=fold, protocol=protocol))
        print(f'Fold {fold} finished; {choice}', flush=True)
    summary = []
    for name in names:
        dest = output / name
        dest.mkdir(parents=True, exist_ok=True)
        pred = pd.concat(parts[name], ignore_index=True)
        single = folds[0] if len(folds)==1 else None
        report = evaluate_predictions(data, pred, protocol, fold=single)
        pred.to_csv(dest / ('oof.csv' if single is None else f'fold_{single}.csv'), index=False)
        (dest / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
        summary.append({'model':name, 'scope':report['scope'], 'balanced_accuracy':report['balanced_accuracy'], 'macro_f1':report['macro_f1']})
    pd.DataFrame(summary).to_csv(output/'summary.csv', index=False)
    (output/'selection.json').write_text(json.dumps(selection, indent=2)+'\n')
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=Path('protocol'))
    parser.add_argument('--output', type=Path, default=Path('outputs/classical'))
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--sparse-only', action='store_true')
    args = parser.parse_args()
    run(load_data(args.data), load_protocol(args.protocol), args.output,
        list(range(5)) if args.fold is None else [args.fold], args.sparse_only)


if __name__ == '__main__':
    main()
