"""
Specify and implement experiments for 3 model families, training/optimization, regularization, validation, hyperparameter tuning, & evaluation
"""

from preprocessing import load_split, build_preprocessor

import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

train, val, test = load_split()

y_train = train["label"]
y_val = val["label"]
y_test = test["label"]

#Split training observation into 5 folds, grouping observations to each respondent in same fold
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
groups = train["id"]

#Decision Tree
tree_encoder = build_preprocessor("tree")

r_dt = []
criterions = ["entropy", "gini"]
max_depths = [1, 5, 10, 15, 20, 25, 30]
min_samples_split = [2, 5, 10, 20]
min_samples_leaf = [1, 5, 10]

for criterion in criterions:
    for depth in max_depths:
        for split in min_samples_split:
            for leaf in min_samples_leaf:

                fold_scores = []

                for train_idx, val_idx in cv.split(train, y_train, groups):
                    fold_train = train.iloc[train_idx]
                    fold_val = train.iloc[val_idx]

                    X_fold_train = tree_encoder.fit_transform(fold_train)
                    X_fold_val = tree_encoder.transform(fold_val)

                    y_fold_train = y_train.iloc[train_idx]
                    y_fold_val = y_train.iloc[val_idx]

                    dt_mod = DecisionTreeClassifier(
                        criterion=criterion,
                        max_depth=depth,
                        min_samples_split=split,
                        min_samples_leaf=leaf,
                        random_state=42
                    )

                    dt_mod.fit(X_fold_train, y_fold_train)
                    y_pred_dt = dt_mod.predict(X_fold_val)

                    fold_scores.append({
                        "acc_dt": accuracy_score(y_fold_val, y_pred_dt),
                        "f1_dt": f1_score(y_fold_val, y_pred_dt, average = "macro")
                    })

                r_dt.append({
                    "criterion": criterion,
                    "max_depth": depth,
                    "min_samples_split": split,
                    "min_samples_leaf": leaf,
                    "avg_accuracy": sum(s["acc_dt"] for s in fold_scores) / len(fold_scores),
                    "avg_f1": sum(s["f1_dt"] for s in fold_scores) / len(fold_scores),
                    "std_f1": np.std([s["f1_dt"] for s in fold_scores]),
                })

r_dt_df = pd.DataFrame(r_dt)
best_dt_row = r_dt_df.loc[r_dt_df["avg_f1"].idxmax()]
best_dt_params = {
    "criterion": best_dt_row["criterion"],
    "max_depth": int(best_dt_row["max_depth"]),
    "min_samples_split": int(best_dt_row["min_samples_split"]),
    "min_samples_leaf": int(best_dt_row["min_samples_leaf"])
}
print(r_dt_df.to_string(index=False))
r_dt_df.to_csv("results_dt.csv", index=False)


#Softmax Regression
softmax_encoder = build_preprocessor("softmax")

r_sm = []
Cs = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,  1.1, 1.2, 1.5, 2.0, 3.0, 10.0, 100.0]
max_iter = [100, 500, 1000, 2000]

for C_val in Cs:
    for iter in max_iter:
        fold_scores = []

        for train_idx, val_idx in cv.split(train, y_train, groups):
            fold_train = train.iloc[train_idx]
            fold_val = train.iloc[val_idx]

            X_fold_train = softmax_encoder.fit_transform(fold_train)
            X_fold_val = softmax_encoder.transform(fold_val)

            y_fold_train = y_train.iloc[train_idx]
            y_fold_val = y_train.iloc[val_idx]


            sm_mod = LogisticRegression(
                C= C_val ,
                max_iter=iter
            )

            sm_mod.fit(X_fold_train, y_fold_train)
            y_pred_sm = sm_mod.predict(X_fold_val)

            fold_scores.append({
                "acc_sm": accuracy_score(y_fold_val, y_pred_sm),
                "f1_sm": f1_score(y_fold_val, y_pred_sm, average = "macro")
            })

        r_sm.append({
            "C": C_val,
            "max_iter": iter,
            "avg_acc": sum(s["acc_sm"] for s in fold_scores) / len(fold_scores),
            "avg_f1": sum(s["f1_sm"] for s in fold_scores) / len(fold_scores),
            "std_f1": np.std([s["f1_sm"] for s in fold_scores])
        })

r_sm_df = pd.DataFrame(r_sm)
best_sm_row = r_sm_df.loc[r_sm_df["avg_f1"].idxmax()]
best_sm_params = {
    "C": best_sm_row["C"],
    "max_iter": int(best_sm_row["max_iter"])
}
print(r_sm_df.to_string(index=False))
r_sm_df.to_csv("results_sm.csv", index=False)

# Naive Bayes
nb_encoder = build_preprocessor("naive_bayes")

r_nb = []
alpha_values = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0]
for alpha_value in alpha_values:
    fold_scores = []

    for train_idx, val_idx in cv.split(train, y_train, groups):
        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]

        X_fold_train = nb_encoder.fit_transform(fold_train)
        X_fold_val = nb_encoder.transform(fold_val)

        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        nb_mod = MultinomialNB(alpha=alpha_value)
        nb_mod.fit(X_fold_train, y_fold_train)
        y_pred_nb = nb_mod.predict(X_fold_val)

        fold_scores.append({
            "acc_nb": accuracy_score(y_fold_val, y_pred_nb),
            "f1_nb": f1_score(y_fold_val, y_pred_nb, average = "macro")
        })

    r_nb.append({
        "alpha": alpha_value,
        "avg_acc": sum(s["acc_nb"] for s in fold_scores) / len(fold_scores),
        "avg_f1": sum(s["f1_nb"] for s in fold_scores) / len(fold_scores),
        "std_f1": np.std([s["f1_nb"] for s in fold_scores])
    })

r_nb_df = pd.DataFrame(r_nb)
best_nb_row = r_nb_df.loc[r_nb_df["avg_f1"].idxmax()]
best_nb_params = {
    "alpha": best_nb_row["alpha"]
}
print(r_nb_df.to_string(index=False))
r_nb_df.to_csv("results_nb.csv", index=False)

X_train_tree = tree_encoder.fit_transform(train)
X_val_tree = tree_encoder.transform(val)

X_train_softmax = softmax_encoder.fit_transform(train)
X_val_softmax = softmax_encoder.transform(val)

X_train_nb = nb_encoder.fit_transform(train)
X_val_nb = nb_encoder.transform(val)

best_dt = DecisionTreeClassifier(
    criterion=best_dt_params["criterion"],
    max_depth=best_dt_params["max_depth"],
    min_samples_split=best_dt_params["min_samples_split"],
    min_samples_leaf=best_dt_params["min_samples_leaf"],
    random_state=42
)

best_dt.fit(X_train_tree, y_train)
dt_pred = best_dt.predict(X_val_tree)
dt_acc = accuracy_score(y_val, dt_pred)
dt_f1 = f1_score(y_val, dt_pred, average="macro")
# Training accuracy (to check for overfitting)
dt_train_acc = accuracy_score(y_train, best_dt.predict(X_train_tree))


best_sm = LogisticRegression(
    C=best_sm_params["C"],
    max_iter=best_sm_params["max_iter"]
)

best_sm.fit(X_train_softmax, y_train)
sm_pred = best_sm.predict(X_val_softmax)
sm_acc = accuracy_score(y_val, sm_pred)
sm_f1 = f1_score(y_val, sm_pred, average="macro")
sm_train_acc = accuracy_score(y_train, best_sm.predict(X_train_softmax))


best_nb = MultinomialNB(
    alpha=best_nb_params["alpha"]
)

best_nb.fit(X_train_nb, y_train)
nb_pred = best_nb.predict(X_val_nb)
nb_acc = accuracy_score(y_val, nb_pred)
nb_f1 = f1_score(y_val, nb_pred, average="macro")
nb_train_acc = accuracy_score(y_train, best_nb.predict(X_train_nb))


comparison = pd.DataFrame({
    'Model': ['Decision Tree' ,'Softmax Regression', 'Naive Bayes'],
    'Training Accuracy': [dt_train_acc, sm_train_acc, nb_train_acc],
    'Validation Accuracy': [dt_acc, sm_acc, nb_acc],
    'Validation F1': [dt_f1, sm_f1, nb_f1]
})
print(comparison.to_string(index=False))
comparison.to_csv("results_comparison.csv", index=False)

#Confusion Matrix
cm_dt = confusion_matrix(y_val, dt_pred)
cm_sm = confusion_matrix(y_val, sm_pred)
cm_nb = confusion_matrix(y_val, nb_pred)

fig, ax = plt.subplots(1, 3, figsize=(10, 3))

disp = ConfusionMatrixDisplay(confusion_matrix=cm_dt, display_labels=best_dt.classes_)
disp.plot(ax=ax[0], cmap='Blues', xticks_rotation=45)
ax[0].set_title("Decision Tree Classification", fontsize=9)

disp_xgb = ConfusionMatrixDisplay(confusion_matrix=cm_sm, display_labels=best_sm.classes_)
disp_xgb.plot(ax=ax[1], cmap='Blues', xticks_rotation=45)
ax[1].set_title("Softmax Regression Classification", fontsize=9)

disp_xgb = ConfusionMatrixDisplay(confusion_matrix=cm_nb, display_labels=best_nb.classes_)
disp_xgb.plot(ax=ax[2], cmap='Blues', xticks_rotation=45)
ax[2].set_title("Naive Bayes Classification", fontsize=9)

plt.tight_layout()
plt.savefig("plots/confusion_matrices.png", dpi=200, bbox_inches="tight")

# MODEL SELECTION

train_val = pd.concat([train, val], ignore_index=True)

X_train_val = train_val.drop(columns=["id", "label"])
y_train_val = train_val["label"]

X_test = test.drop(columns=["id", "label"])
y_test = test["label"]

encoder = build_preprocessor("naive_bayes")

X_train_val_encoded = encoder.fit_transform(train_val)
X_test_encoded = encoder.transform(test)

final_model = MultinomialNB(alpha=0.6)
final_model.fit(X_train_val_encoded, y_train_val)

np.savez(
    "nb_model.npz",
    classes=final_model.classes_,
    class_log_prior=final_model.class_log_prior_,
    feature_log_prob=final_model.feature_log_prob_
)

# f = open('nb_classifier.pickle', 'wb')
# pickle.dump(encoder, f)
# f.close()

y_test_pred = final_model.predict(X_test_encoded)

test_accuracy = accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred, average="macro")

print("Test Accuracy:", test_accuracy)
print("Test Macro-F1:", test_f1)

# Test-split confusion matrix (rows: true sport, columns: predicted sport)
print("Classes:", list(final_model.classes_))
print(confusion_matrix(y_test, y_test_pred, labels=final_model.classes_))
