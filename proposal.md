# Project proposal

## Project title

Name That LLM: Which of 18 Leading Models Wrote Each Unlabeled Passage?

## Project direction and planned work

We will study authorship attribution of LLM-generated text using the data of the Kaggle "Name That LLM" competition: identifying which of 18 frontier models from 6 labs wrote a given passage. Our main research question is which signals make attribution possible (surface formatting and punctuation, lexical choice, or deeper content) and whether they differ between lab-level and within-family, model-level distinctions. We will compare a char/word TF-IDF baseline with interpretable stylometric features, a fine-tuned encoder (DeBERTa-v3 / ModernBERT) and, as a stretch goal, an LLM-based classifier, using balanced accuracy and macro-F1 under prompt-grouped cross-validation, with the Kaggle leaderboard as an additional held-out test. To test robustness, we will measure how much accuracy each approach loses when these signals are removed (markdown stripping, punctuation normalization, paraphrasing by a model outside the 18 candidates). The expected outcome is a comparison of attribution methods and an analysis of which stylistic fingerprints they rely on and how easily these fingerprints can be erased.
