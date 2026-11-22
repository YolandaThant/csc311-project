"""
Specify and implement experiments for 3 model families, training/optimization, regularization, validation, hyperparameter tuning, & evaluation
"""

from preprocessing import load_split, build_preprocessor

import matplotlib.pyplot as plt # For plotting 
import numpy as np              # Linear algebra library 
import pandas as pd 

from sklearn.tree import DecisionTreeClassifier 
from sklearn.linear_model import LogisticRegression 
from sklearn.naive_bayes import MultinomialNB 
from sklearn.metrics import accuracy_score, f1_score 

train, val, test = load_split()

y_train = train["label"]
y_val = val["label"]
y_test = test["label"]
 
#Decision Tree 
tree_encoder = build_preprocessor("tree")
X_train_tree = tree_encoder.fit_transform(train)
X_val_tree = tree_encoder.transform(val)

r_dt = [] 
criterions = ["entropy", "gini"] 
max_depths = [1, 5, 10, 15] 
min_samples_split = [2, 5, 10, 20] 
min_samples_leaf = [1, 5, 10] 

for criterion in criterions: 
    for depth in max_depths: 
        for split in min_samples_split: 
            for leaf in min_samples_leaf: 
                dt_mod = DecisionTreeClassifier( 
                    criterion=criterion, 
                    max_depth=depth, 
                    min_samples_split=split, 
                    min_samples_leaf=leaf 
                ) 

                dt_mod.fit(X_train_tree, y_train) 
                y_pred_dt = dt_mod.predict(X_val_tree) 

                acc_dt = accuracy_score(y_val, y_pred_dt) 
                f1_dt = f1_score(y_val, y_pred_dt, average = "macro") 

                r_dt.append({ 
                    "criterion": criterion, 
                    "max_depth": depth, 
                    "min_samples_split": split, 
                    "min_samples_leaf": leaf, 
                    "accuracy": acc_dt, 
                    "f1": f1_dt 
                }) 

r_dt_df = pd.DataFrame(r_dt) 
best_dt_row = r_dt_df.loc[r_dt_df["f1"].idxmax()]
best_dt_params = {
    "criterion": best_dt_row["criterion"],
    "max_depth": int(best_dt_row["max_depth"]),
    "min_samples_split": int(best_dt_row["min_samples_split"]),
    "min_samples_leaf": int(best_dt_row["min_samples_leaf"])
}
print(r_dt_df.to_string(index=False)) 


#Softmax Regression 
softmax_encoder = build_preprocessor("softmax")
X_train_softmax = softmax_encoder.fit_transform(train)
X_val_softmax = softmax_encoder.transform(val)

r_sm = [] 
Cs = [0.01, 0.1, 1.0, 10.0, 100.0] 
max_iter = [100, 500, 1000, 2000] 

for C_val in Cs: 
    for iter in max_iter: 
        sm_mod = LogisticRegression( 
            C= C_val , 
            max_iter=iter 
        )

        sm_mod.fit(X_train_softmax, y_train) 
        y_pred_sm = sm_mod.predict(X_val_softmax) 

        acc_sm = accuracy_score(y_val, y_pred_sm) 
        f1_sm = f1_score(y_val, y_pred_sm, average ="macro") 

        r_sm.append({ 
            "C": C_val, 
            "max_iter": iter, 
            "acc": acc_sm, 
            "f1": f1_sm 
        }) 

r_sm_df = pd.DataFrame(r_sm) 
best_sm_row = r_sm_df.loc[r_sm_df["f1"].idxmax()]
best_sm_params = {
    "C": best_sm_row["C"],
    "max_iter": int(best_sm_row["max_iter"])
}
print(r_sm_df.to_string(index=False)) 


# Naive Bayes
nb_encoder = build_preprocessor("naive_bayes")
X_train_nb = nb_encoder.fit_transform(train)
X_val_nb = nb_encoder.transform(val)

r_nb = [] 
alpha_values = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0] 
for alpha_value in alpha_values: 
    nb_mod = MultinomialNB(alpha=alpha_value) 
    nb_mod.fit(X_train_nb, y_train) 
    y_pred_nb = nb_mod.predict(X_val_nb) 

    acc_nb = accuracy_score(y_val, y_pred_nb) 
    f1_nb = f1_score(y_val, y_pred_nb, average = "macro") 

    r_nb.append({ 
        "alpha": alpha_value, 
        "acc": acc_nb, 
        "f1": f1_nb 
    }) 

r_nb_df = pd.DataFrame(r_nb)
best_nb_row = r_nb_df.loc[r_nb_df["f1"].idxmax()]
best_nb_params = {
    "alpha": best_nb_row["alpha"]
} 
print(r_nb_df.to_string(index=False)) 



best_dt = DecisionTreeClassifier( 
    criterion=best_dt_params["criterion"], 
    max_depth=best_dt_params["max_depth"], 
    min_samples_split=best_dt_params["min_samples_split"], 
    min_samples_leaf=best_dt_params["min_samples_leaf"] 
) 


best_dt.fit(X_train_tree, y_train) 
dt_pred = best_dt.predict(X_val_tree) 
dt_acc = accuracy_score(y_val, dt_pred) 
dt_f1 = f1_score(y_val, dt_pred, average="macro") 

 
best_sm = LogisticRegression( 
    C=best_sm_params["C"], 
    max_iter=best_sm_params["max_iter"] 
) 

best_sm.fit(X_train_softmax, y_train) 
sm_pred = best_sm.predict(X_val_softmax) 
sm_acc = accuracy_score(y_val, sm_pred) 
sm_f1 = f1_score(y_val, sm_pred, average="macro") 


best_nb = MultinomialNB( 
    alpha=best_nb_params["alpha"] 
) 

best_nb.fit(X_train_nb, y_train) 
nb_pred = best_nb.predict(X_val_nb) 
nb_acc = accuracy_score(y_val, nb_pred) 
nb_f1 = f1_score(y_val, nb_pred, average="macro") 


comparison = pd.DataFrame({ 
    'Model': ['Decision Tree' ,'Softmax Regression', 'Naive Bayes'], 
    'Validation Accuracy': [dt_acc, sm_acc, nb_acc], 
    'Validation F1': [dt_f1, sm_f1, nb_f1] 
}) 
print(comparison.to_string(index=False)) 


