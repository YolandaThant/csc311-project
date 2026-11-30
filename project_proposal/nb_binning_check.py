"""
Check whether Naive Bayes would gain from Ease of Entry and Willingness to Pay.

Multinomial Naive Bayes treats each feature value as a count, so these two
numeric features cannot be used raw (a $10,000 price would act like 10,000
occurrences). The standard fix is to bin them into one-hot categories. This
script compares, on the SAME 5 grouped folds used in methodology.py:
  - base:   the Naive Bayes features used by our final model
  - binned: base + quartile bins of Ease of Entry and Willingness to Pay
            (4 quartile bins + 1 "missing" bin each; quartiles learned on the
             training part of each fold only)

Run from the repo root:
    python3 project_proposal/nb_binning_check.py
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score

from preprocessing import load_split, build_preprocessor, clean_survey_features

train, val, test = load_split()
y_train = train["label"]

# Same folds as methodology.py
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
groups = train["id"]

BINNED = ["Ease of Entry", "Willingness to Pay"]


def quartile_bins(fold_train, fold_val):
    """One-hot quartile bins (+ missing bin) learned on the training fold only."""
    f_train = clean_survey_features(fold_train)
    f_val = clean_survey_features(fold_val)
    train_blocks, val_blocks = [], []
    for name in BINNED:
        edges = f_train[name].quantile([0.25, 0.5, 0.75]).to_numpy()

        def one_hot(values):
            # bins 0-3 = quartiles, bin 4 = missing
            idx = np.searchsorted(edges, values.fillna(0).to_numpy(), side="right")
            idx = np.where(values.isna().to_numpy(), 4, idx)
            return np.eye(5)[idx]

        train_blocks.append(one_hot(f_train[name]))
        val_blocks.append(one_hot(f_val[name]))
    return np.hstack(train_blocks), np.hstack(val_blocks)


alphas = [0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
rows = []
for alpha in alphas:
    base_scores, binned_scores = [], []
    for train_idx, val_idx in cv.split(train, y_train, groups):
        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]
        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        encoder = build_preprocessor("naive_bayes")
        X_fold_train = encoder.fit_transform(fold_train)
        X_fold_val = encoder.transform(fold_val)

        # Base: final-model features
        model = MultinomialNB(alpha=alpha).fit(X_fold_train, y_fold_train)
        base_scores.append(f1_score(y_fold_val, model.predict(X_fold_val), average="macro"))

        # Binned: add the two binned numeric features
        bins_train, bins_val = quartile_bins(fold_train, fold_val)
        X_bin_train = sp.hstack([X_fold_train, bins_train]).tocsr()
        X_bin_val = sp.hstack([X_fold_val, bins_val]).tocsr()
        model = MultinomialNB(alpha=alpha).fit(X_bin_train, y_fold_train)
        binned_scores.append(f1_score(y_fold_val, model.predict(X_bin_val), average="macro"))

    rows.append({
        "alpha": alpha,
        "base_f1": np.mean(base_scores), "base_sd": np.std(base_scores),
        "binned_f1": np.mean(binned_scores), "binned_sd": np.std(binned_scores),
    })

results = pd.DataFrame(rows)
results["difference"] = results["binned_f1"] - results["base_f1"]
print("5-fold grouped CV macro-F1, Naive Bayes with vs. without binned numeric features")
print(results.round(3).to_string(index=False))
print(f"\nLargest absolute difference across alpha: {results['difference'].abs().max():.3f}")
print(f"Typical fold-to-fold SD (base): {results['base_sd'].mean():.3f}")
results.to_csv("results_nb_binning.csv", index=False)
