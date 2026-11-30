"""
Print the supporting numbers quoted in the report that data_exploration.py,
methodology.py and tuning_curves.py do not print:
  A. Willingness to Pay after parsing (missingness, skew, outliers)
  B. Encoded feature counts (TF-IDF vocabularies, multi-hot columns, final fit)
  C. Naive Bayes validation errors (error-analysis examples)
  D. Standard error of the test-accuracy estimate
  E. Validation-split noise and cross-validation fold sizes
  F. Completely blank rows (all 12 features missing)

Uses the same split and preprocessing as the models (preprocessing.py), so all
numbers come from the training split unless stated otherwise.

Run from the repo root:
    python3 project_proposal/report_evidence.py
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression

from preprocessing import (load_split, build_preprocessor, clean_survey_features, TEXT,
                           RAW_TO_FEATURES, MISSING_MARKERS)
from sklearn.metrics import f1_score

SPORTS = ["Baseball", "Basketball", "Soccer"]
train, val, test = load_split()
y_train = train["label"].to_numpy()

# ------------------------------------------------------------------
# A. Willingness to Pay after parsing (training split)
# ------------------------------------------------------------------
print("=" * 60)
print("A. Willingness to Pay (training split)")
print("=" * 60)
features = clean_survey_features(train)
wtp = features["Willingness to Pay"]

# Missing after parsing = raw missing + answers parse_price could not read
missing = wtp.isna()
print(f"Missing after parsing: {missing.sum()} of {len(wtp)} ({missing.mean() * 100:.2f}%)")
rates = (missing.groupby(y_train).mean() * 100).reindex(SPORTS)
print("Missing rate by sport (%):", rates.round(1).to_dict())

# Is missingness related to the sport? (same test as data_exploration.py)
contingency = pd.crosstab(y_train, missing)
chi2, p, dof, expected = chi2_contingency(contingency)
print(f"Chi-square p-value: {p:.2f} (smallest expected count {expected.min():.1f}, needs >= 5)")

# Distribution of parsed prices
observed = wtp.dropna()
print(f"Median by sport ($):", observed.groupby(y_train[~missing.to_numpy()]).median().reindex(SPORTS).to_dict())
q1, q3 = observed.quantile([0.25, 0.75])
print(f"Overall median ${observed.median():.0f}, IQR ${q1:.0f}-${q3:.0f}, maximum ${observed.max():,.0f}")
print(f"Answers above $1,000: {(observed > 1000).sum()}")

# What softmax actually sees: training-median imputation, then standardization
softmax_encoder = build_preprocessor("softmax").fit(train)
numeric_pipe = softmax_encoder[-1].named_transformers_["numeric"]
imputer, scaler = numeric_pipe[0], numeric_pipe[1]
wtp_index = list(numeric_pipe.feature_names_in_).index("Willingness to Pay")
print(f"Imputation value (training median): ${imputer.statistics_[wtp_index]:.0f}")
z_max = (observed.max() - scaler.mean_[wtp_index]) / scaler.scale_[wtp_index]
print(f"Largest standardized value softmax sees: {z_max:.1f} SDs from the mean")

# ------------------------------------------------------------------
# B. Encoded feature counts
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("B. Encoded features")
print("=" * 60)
tree_encoder = build_preprocessor("tree").fit(train)
column_transformer = tree_encoder[-1]
for name in TEXT:
    vocab = column_transformer.named_transformers_[name].vocabulary_
    print(f"TF-IDF vocabulary, {name}: {len(vocab)} terms")
multihot = column_transformer.named_transformers_["multiselect"][-1].feature_names_
print(f"Multi-hot columns (Location, Seasons, Music): {len(multihot)}")

train_val = pd.concat([train, val])
nb_final_encoder = build_preprocessor("naive_bayes")
X_train_val = nb_final_encoder.fit_transform(train_val)
print(f"Final Naive Bayes fit (training + validation): {X_train_val.shape[0]} rows, "
      f"{X_train_val.shape[1]} features")

# ------------------------------------------------------------------
# C. Naive Bayes validation errors (model fit on the training split)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("C. Naive Bayes (alpha=0.6) validation errors")
print("=" * 60)
nb_encoder = build_preprocessor("naive_bayes")
X_train = nb_encoder.fit_transform(train)
X_val = nb_encoder.transform(val)
nb = MultinomialNB(alpha=0.6).fit(X_train, y_train)
val_pred = nb.predict(X_val)
y_val = val["label"].to_numpy()
print(f"Validation errors: {(val_pred != y_val).sum()} of {len(y_val)}")

val_features = clean_survey_features(val)
errors = val_features.loc[val_pred != y_val, ["Song", "Food/Drink", "Music", "Location"]].copy()
errors.insert(0, "Predicted", val_pred[val_pred != y_val])
errors.insert(0, "True", y_val[val_pred != y_val])
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 45)
print(errors.sort_values(["True", "Predicted"]).to_string(index=False))

bb = errors[(errors["True"] == "Baseball") & (errors["Predicted"] == "Basketball")]
print(f"\nBaseball predicted as Basketball: {len(bb)} rows")
print(f"  Song missing (no_response): {(bb['Song'] == 'no_response').sum()}")
print(f"  Song 'i don't know': {(bb['Song'] == 'i don' + chr(39) + 't know').sum()}")
print(f"  Selected hip-hop or rap: {bb['Music'].str.contains('hip-hop').sum()}")
print(f"  Food/Drink mentions hot dog(s): {bb['Food/Drink'].str.contains('hot dog').sum()}")

# ------------------------------------------------------------------
# D. Standard error of the test-accuracy estimate
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("D. Test-accuracy standard error")
print("=" * 60)
final_nb = MultinomialNB(alpha=0.6).fit(X_train_val, train_val["label"])
test_pred = final_nb.predict(nb_final_encoder.transform(test))
p_hat = accuracy_score(test["label"], test_pred)
n = len(test)
se = np.sqrt(p_hat * (1 - p_hat) / n)
print(f"Test accuracy {p_hat:.3f} on n={n}; standard error sqrt(p(1-p)/n) = {se * 100:.1f} points")

# ------------------------------------------------------------------
# E. Validation-split noise and cross-validation fold sizes
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("E. Validation noise and fold sizes")
print("=" * 60)
nb_val_acc = accuracy_score(y_val, val_pred)
softmax_encoder_v = build_preprocessor("softmax")
X_train_sm = softmax_encoder_v.fit_transform(train)
softmax = LogisticRegression(C=0.5, max_iter=100).fit(X_train_sm, y_train)
sm_val_acc = accuracy_score(y_val, softmax.predict(softmax_encoder_v.transform(val)))
n_val = len(y_val)
for name, acc in [("Naive Bayes", nb_val_acc), ("Softmax", sm_val_acc)]:
    se_val = np.sqrt(acc * (1 - acc) / n_val)
    print(f"{name}: validation accuracy {acc:.3f} on n={n_val}; standard error {se_val * 100:.1f} points")
print(f"Validation gap: {(nb_val_acc - sm_val_acc) * 100:.1f} points")

# Same folds as methodology.py
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
sizes = [len(train_idx) for train_idx, _ in cv.split(train, y_train, train["id"])]
print(f"Training rows per CV fold: {sizes} (mean {np.mean(sizes):.0f}, about {np.mean(sizes) / 3:.0f} per sport)")

# ------------------------------------------------------------------
# F. Completely blank rows (all 12 features missing)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("F. Completely blank rows")
print("=" * 60)


def n_missing(data):
    """Number of missing features per row, using the same missing markers as preprocessing.py."""
    raw = data.loc[:, list(RAW_TO_FEATURES)].rename(columns=RAW_TO_FEATURES)
    cleaned = raw.apply(lambda col: col.astype("string").str.strip().str.lower())
    cleaned = cleaned.apply(lambda col: col.mask(col.isin(MISSING_MARKERS)))
    return cleaned.isna().sum(axis=1).to_numpy(), cleaned


for name, data in [("Training", train), ("Validation", val), ("Test", test)]:
    counts, _ = n_missing(data)
    blank = counts == 12
    print(f"{name}: {blank.sum()} completely blank rows "
          f"(labels {data.loc[blank, 'label'].value_counts().to_dict()}, "
          f"{data.loc[blank, 'id'].nunique()} respondents); "
          f"rows missing 1-3 features: {((counts >= 1) & (counts <= 3)).sum()}, "
          f"4-11 features: {((counts >= 4) & (counts <= 11)).sum()}")

# How much of each structured feature's missingness the blank rows explain (training)
counts, cleaned = n_missing(train)
blank_train = counts == 12
structured = ["Ease of Entry", "Strategy", "Injury Risk", "Individual Brilliance",
              "Location", "Seasons", "Music"]
explained = {c: f"{int(cleaned.loc[blank_train, c].isna().sum())}/{int(cleaned[c].isna().sum())}"
             for c in structured}
print("Missing values in structured features that come from blank rows:", explained)

# Does keeping the blank rows matter? Same folds as methodology.py, Naive Bayes alpha=0.6
cv_folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
keep_scores, drop_scores = [], []
for train_idx, val_idx in cv_folds.split(train, y_train, train["id"]):
    fold_train, fold_val = train.iloc[train_idx], train.iloc[val_idx]
    fold_blank = n_missing(fold_train)[0] == 12
    for scores, rows in [(keep_scores, fold_train), (drop_scores, fold_train[~fold_blank])]:
        encoder = build_preprocessor("naive_bayes")
        X_fold = encoder.fit_transform(rows)
        model = MultinomialNB(alpha=0.6).fit(X_fold, rows["label"])
        scores.append(f1_score(fold_val["label"], model.predict(encoder.transform(fold_val)),
                               average="macro"))
print(f"CV macro-F1 keeping blank rows {np.mean(keep_scores):.4f}, dropping them "
      f"{np.mean(drop_scores):.4f} (change {np.mean(drop_scores) - np.mean(keep_scores):+.4f})")

# Final model refit without blank rows: do any test predictions change?
tv_blank = n_missing(train_val)[0] == 12
no_blank = train_val[~tv_blank]
encoder_nb = build_preprocessor("naive_bayes")
X_no_blank = encoder_nb.fit_transform(no_blank)
model_nb = MultinomialNB(alpha=0.6).fit(X_no_blank, no_blank["label"])
test_pred_no_blank = model_nb.predict(encoder_nb.transform(test))
print(f"Test predictions that change if blank rows are dropped from the final fit: "
      f"{int((test_pred_no_blank != test_pred).sum())} of {len(test)}")

# Test errors on blank rows
test_blank = n_missing(test)[0] == 12
y_test = test["label"].to_numpy()
errors_blank = int(((test_pred != y_test) & test_blank).sum())
acc_non_blank = accuracy_score(y_test[~test_blank], test_pred[~test_blank])
print(f"Test errors on blank rows: {errors_blank} of {int((test_pred != y_test).sum())}; "
      f"accuracy on the {int((~test_blank).sum())} non-blank test rows: {acc_non_blank:.3f}")
