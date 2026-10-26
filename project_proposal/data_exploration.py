# Data Exploration - 5. Missing Values
import pandas as pd
from sklearn.model_selection import train_test_split
from scipy.stats import chi2_contingency
import re
import os
os.makedirs("plots", exist_ok=True)
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load raw dataset
df = pd.read_csv("data/csc311_project_training_202609.csv")

# Exclude respondent ID & sport label
feature_cols = df.columns.drop(["id", "label"])

# Short names corresponding to 12 input features
short_names = ["Ease of Entry", "Strategy", "Injury Risk", "Individual Brilliance", "Location", "Seasons", "Music", "Food/Drink", "Colour", "Song", "Feeling", "Willingness to Pay"]

# Map short names to original CSV column names
feature_map = dict(zip(short_names, feature_cols))

# Part (a): Identify & Normalize Missing Values
# Define missing-value markers in lowercase. case-insensitive.
missing_markers = {"", "na", "n/a", "none", "null","nan", "-", "[]"}

def normalize_missing(value):
    # Handle strings, ignore capitalization & whitespace
    if isinstance(value, str):
        cleaned = value.strip().casefold()
        if cleaned in missing_markers:
            return pd.NA
        # Preserve valid responses
        return value

    # Handle actual empty lists/collections
    if isinstance(value, (list, tuple, set)):
        return pd.NA if len(value) == 0 else value

    # Handle existing null values
    if pd.isna(value):
        return pd.NA
    return value


# Normalize missing markers b4 counting.
# Rule-based cleaning & does't learn any stats from dataset.
df[feature_cols] = df[feature_cols].apply(lambda col: col.map(normalize_missing))

# Initial missing-value audit using all 870 rows
# missing_table = pd.DataFrame({
#     "Missing Count": df[feature_cols].isna().sum(),
#     "Missing (%)": (df[feature_cols].isna().mean() * 100).round(2)})

# # Use shorter names for readability
# missing_table.index = short_names
# print("\nMissing Values in Raw Dataset:")
# print(missing_table.to_string())


# Part (c): Missingness vs. Sport Label
# 1) Split by respondent ID (70/15/15)

# Each respondent answered questions about all three sports.
# Splitting by ID prevents same respondent from appearing in multiple datasets.

respondent_ids = df["id"].unique()

# 70% training, 30% temporary
train_ids, temp_ids = train_test_split(respondent_ids, test_size=0.30, random_state=1010165802, shuffle=True)

# Divide remaining 30% equally: 15% validation & 15% test
val_ids, test_ids = train_test_split(temp_ids, test_size=0.50, random_state=1010165802, shuffle=True)

# Create separate datasets
train_df = df[df["id"].isin(train_ids)].copy()
val_df = df[df["id"].isin(val_ids)].copy()
test_df = df[df["id"].isin(test_ids)].copy()

# Verify respondent & observation counts
print("\nDataset Split (70/15/15):")
for name, data in [("Training", train_df), ("Validation", val_df), ("Test", test_df)]:
    print(f"{name}: {data['id'].nunique()} respondents, " f"{len(data)} rows")


# Training-only counts, b4 imputation
missing_table = pd.DataFrame({
    "Missing Count": train_df[feature_cols].isna().sum(),
    "Missing (%)": (
        train_df[feature_cols].isna().mean() * 100
    ).round(2)
})

missing_table.index = short_names

print("\nMissing Values in Training Data:")
print(missing_table.to_string())



# 2) Compare missingness across sport labels
# Use training data only bc results may influence feature selection & preprocessing decisions
missingness_results = []
for feature, name in zip(feature_cols, short_names):
    # Binary missing indicator: 1 = missing, 0 = observed
    missing = train_df[feature].isna().astype(int)

    # Missing-value percentage for each sport
    missing_rates = (missing.groupby(train_df["label"]).mean() * 100).round(2)

    # Contingency table: Rows = sport labels. Columns = observed (0) & missing (1)
    contingency = pd.crosstab(train_df["label"], missing)
    print(f"\nFeature: {name}")
    print("Missing-value percentage by sport:")
    print(missing_rates.to_string())

    # Step 3: Chi-square test of independence
    # H0: Missingness is independent of the sport label.
    # H1: Missingness is associated with the sport label.
    p_value = None
    result = "Not tested"

    if contingency.shape == (3, 2):
        chi2, p, dof, expected = chi2_contingency(
            contingency
        )
        # Interpret only when expected counts are >= 5
        if (expected >= 5).all():
            p_value = p
            print(f"Chi-square statistic: {chi2:.4f}")
            print(f"p-value: {p_value:.4f}")
            if p_value < 0.05:
                result = "Exploratory association"
            else:
                result = "Insufficient evidence"
            print(f"Result: {result}")
        else:
            result = "Small expected counts"
            print(
                "Chi-square test not interpreted: "
                "some expected cell counts are below 5."
            )
    else:
        result = "Insufficient variation"

        print(
            "Chi-square test not applicable: "
            "insufficient variation in missingness."
        )

    # Summary table
    missingness_results.append({"Feature": name, "Baseball (%)": missing_rates.get("Baseball", 0), "Basketball (%)": missing_rates.get("Basketball", 0), 
                                "Soccer (%)": missing_rates.get("Soccer", 0), "p-value": p_value, "Result": result})
# Summary table for missingness by sport
missingness_table = pd.DataFrame(missingness_results)

print("\nMissingness by Sport - Training Data:")
print(missingness_table.to_string(index=False))


# Part (g): Handle Missing Values
# 1) Group features by type
# Numeric
numeric_cols = [feature_map["Ease of Entry"]]

# Ordinal Likert
likert_cols = [
    feature_map[name]
    for name in ["Strategy", "Injury Risk", "Individual Brilliance"]]

# Multi-select categorical
multiselect_cols = [feature_map[name] for name in ["Location", "Seasons", "Music"]]
# Open-ended text
text_cols = [feature_map[name] for name in ["Food/Drink", "Colour", "Song", "Feeling", "Willingness to Pay"]]

# 2) Learn imputation values from training data ONLY
# Validation & test data CANNOT be used to calc imputation parameters bc data leakage
imputation_values = {}
for col in numeric_cols:
    # Convert to numeric; invalid entries become missing
    numeric_train = pd.to_numeric(train_df[col], errors="coerce")
    # Calculate median via training data only
    imputation_values[col] = numeric_train.median()

# Ordinal Likert features: mode imputation
for col in likert_cols:
    mode = train_df[col].mode(dropna=True)
    imputation_values[col] = (mode.iloc[0] if not mode.empty else "Unknown")

# Step 3: Define missing-value handling function
def apply_missing_value_handling(data):
    # Preserve original df
    data = data.copy()
    # Add binary missingness indicators B4 imputation.
    for name in ["Food/Drink", "Song"]:
        col = feature_map[name]
        # 1 = originally missing, 0 = observed
        data[f"{name}_missing"] = (data[col].isna().astype(int))
    # Numeric: replace missing values w/ training median
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col],errors="coerce").fillna(imputation_values[col])
    # Likert: replace missing values w/ training mode
    for col in likert_cols:
        data[col] = data[col].fillna(imputation_values[col])
    # Multi-select: use a separate "Unknown" category
    for col in multiselect_cols:
        data[col] = data[col].fillna("Unknown")
    # Text: use consistent "No Response" placeholder
    for col in text_cols:
        data[col] = data[col].fillna("No Response")
    return data

# Step 4: Apply preprocessing to all 3 splits
# Same training-derived imputation values are used for training, validation, & test data.
train_processed = apply_missing_value_handling(train_df)
val_processed = apply_missing_value_handling(val_df)
test_processed = apply_missing_value_handling(test_df)

# 5) Verify no missing values left
print("\nMissing Values After Preprocessing:")
for name, data in [("Training", train_processed), ("Validation", val_processed), ("Test", test_processed)]:
    remaining_missing = (data[feature_cols].isna().sum().sum())
    print(f"{name}: {remaining_missing} missing values")

# 6) Display training-derived imputation values
print("\nTraining-Set Imputation Values:")
for col, value in imputation_values.items():
    print(f"{col}: {value}")

# 7) Verify binary missingness indicators
print("\nMissingness Indicators (Training Data):")
indicator_cols = ["Food/Drink_missing", "Song_missing"]
print(train_processed[indicator_cols].sum())

# Data Exploration - 6. Outliers
# Part (a): Identify Potential Numerical Outliers
# Ease of Entry's the only numerical feature. Ratings' collected on 0-10 scale
ease_col = feature_map["Ease of Entry"]
# Use original training data b4 imputation.
# Invalid numeric entries' converted to NaN.
ease = pd.to_numeric(train_df[ease_col], errors="coerce")
print("\nEase of Entry - Summary Statistics:")
print(ease.describe())

print("\nEase of Entry - Rating Frequencies:")
print(ease.value_counts().sort_index())

# Part (b): Determine Whether Values Are Potential Outliers
q1 = ease.quantile(0.25)
q3 = ease.quantile(0.75)
iqr = q3 - q1

# Std 1.5 x IQR rule
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

# Flag ratings outside IQR bounds.
# These are potential statistical outliers, not necessarily errors.
potential_outliers = (ease.notna() & ((ease < lower_bound) | (ease > upper_bound)))

print("\nOverall IQR Outlier Analysis:")
print(f"Q1: {q1:.2f}")
print(f"Q3: {q3:.2f}")
print(f"IQR: {iqr:.2f}")
print(f"Lower bound: {lower_bound:.2f}")
print(f"Upper bound: {upper_bound:.2f}")
print(f"Potential outliers: {potential_outliers.sum()}")

print("\nPotential Outlier Values:")
print(ease[potential_outliers].value_counts().sort_index())

# 2) IQR by sport
sport_iqr_results = []
print("\nEase of Entry - IQR Analysis by Sport:")
for sport, group in train_df.groupby("label"):

    ratings = pd.to_numeric(group[ease_col], errors="coerce").dropna()
    # Sport-specific quartiles
    sport_q1 = ratings.quantile(0.25)
    sport_q3 = ratings.quantile(0.75)
    sport_iqr = sport_q3 - sport_q1

    # IQR bounds
    sport_lower = sport_q1 - 1.5 * sport_iqr
    sport_upper = sport_q3 + 1.5 * sport_iqr

    # Potential outliers
    sport_outliers = ratings[(ratings < sport_lower) | (ratings > sport_upper)]
    print(f"\nSport: {sport}")
    print(f"Q1: {sport_q1:.2f}")
    print(f"Q3: {sport_q3:.2f}")
    print(f"IQR: {sport_iqr:.2f}")
    print(f"Lower bound: {sport_lower:.2f}")
    print(f"Upper bound: {sport_upper:.2f}")
    print(f"Potential outliers: {len(sport_outliers)}")

    print("Flagged ratings:")
    print(sport_outliers.value_counts().sort_index())
    sport_iqr_results.append({"Sport": sport, "Q1": sport_q1, "Q3": sport_q3, "IQR": sport_iqr, "Lower Bound": sport_lower, "Upper Bound": sport_upper, "Potential Outliers": len(sport_outliers)})

# 3) Summarize numerical outlier results
sport_iqr_table = pd.DataFrame(sport_iqr_results)
print("\nIQR Outlier Summary by Sport:")
print(sport_iqr_table.round(2).to_string(index=False))

# Part (b): Examine Categorical Response Consistency
likert_names = ["Strategy", "Injury Risk", "Individual Brilliance"]
print("\nLikert Response Frequencies:")
for name in likert_names:
    col = feature_map[name]
    print(f"\nFeature: {name}")
    print(train_df[col].value_counts(dropna=False).to_string())

# Part (b): Examine Open-Ended Responses
text_names = ["Food/Drink", "Colour", "Song", "Feeling", "Willingness to Pay"]
text_summary_results = []
print("\nOpen-Ended Response Exploration:")
for name in text_names:
    col = feature_map[name]
    # Exclude missing responses & std-ize whitespace.
    responses = (train_df[col].dropna().astype(str).str.strip())
    # Count frequency of each response
    frequencies = responses.value_counts()
    # Identify responses appearing only once
    rare_responses = frequencies[frequencies == 1]

    print(f"\nFeature: {name}")
    print(f"Non-missing responses: {len(responses)}")
    print(f"Unique responses: {responses.nunique()}")
    print(f"Responses appearing once: {len(rare_responses)}")

    print("\n10 Most Common Responses:")
    print(frequencies.head(10).to_string())
    print("\nExamples of Rare Responses:")
    print(rare_responses.head(10).to_string())

    text_summary_results.append({"Feature": name, "Non-Missing Responses": len(responses), "Unique Responses": responses.nunique(), "Responses Appearing Once": len(rare_responses)})

# 2) Summarize open-ended response exploration
text_summary_table = pd.DataFrame(text_summary_results)
print("\nOpen-Ended Response Summary:")
print(text_summary_table.to_string(index=False))

# Data Exploration - 9. Which Features Are Predictive?
SPORTS = ["Baseball", "Basketball", "Soccer"]
LIKERT_MAP = {"strongly disagree": 1, "disagree": 2, "neutral": 3, "agree": 4, "strongly agree": 5,}

# (a) Numerical and Likert features vs sport
numeric_feature_names = ["Ease of Entry"]
likert_feature_names = ["Strategy", "Injury Risk", "Individual Brilliance"]

# Willingness to Pay isn't included yet: raw col contains currencies, ranges, & non-price answers=
feature_separation = []
for name in numeric_feature_names + likert_feature_names:
    col = feature_map[name]
    if name in likert_feature_names:
        values = train_df[col].astype("string").str.strip().str.casefold().map(LIKERT_MAP)
    else:
        values = pd.to_numeric(train_df[col], errors="coerce")

    temp = pd.DataFrame({"Sport": train_df["label"], "Value": values})
    stats = temp.groupby("Sport")["Value"].agg(["count", "mean", "median", "std"])
    print(f"\n{name} — training-only summary by sport:")
    print(stats.round(3).to_string())

    # Pairwise standardized mean differences, SD.
    for i, sport_a in enumerate(SPORTS):
        for sport_b in SPORTS[i + 1:]:
            a = temp.loc[temp["Sport"] == sport_a, "Value"].dropna()
            b = temp.loc[temp["Sport"] == sport_b, "Value"].dropna()
            if len(a) < 2 or len(b) < 2:
                continue
            pooled_var = ((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2)
            pooled_sd = np.sqrt(pooled_var)
            score = abs(a.mean()-b.mean())/pooled_sd if pooled_sd > 0 else np.nan
            feature_separation.append({"Feature": name, "Class A": sport_a, "Class B": sport_b, "Mean difference": abs(a.mean()-b.mean()), "Pooled within-class SD": pooled_sd,"Separation ratio": score})

    groups = [temp.loc[temp["Sport"] == sport, "Value"].dropna().to_numpy(dtype=float) for sport in SPORTS]
    plt.figure(figsize=(7, 4))
    plt.boxplot(groups, tick_labels=SPORTS)
    plt.title(f"{name} by sport (training split)")
    plt.ylabel("Likert score (1–5)" if name in likert_feature_names else "Ease of Entry (0–10)")
    plt.tight_layout()
    plt.savefig(f"plots/{name.replace(' ', '_')}_boxplot.png")
    plt.close()

separation_df = pd.DataFrame(feature_separation)
print("\nPairwise mean separation relative to within-class SD:")
print(separation_df.round(3).to_string(index=False))

# (b) Multi-select features vs sport
multiselect_feature_names = ["Location", "Seasons", "Music"]
for name in multiselect_feature_names:
    col = feature_map[name]
    # Raw survey stores selected choices separated by commas.
    # Count each choice once per response, even if repeated.
    rows = []
    for sport, response in zip(train_df["label"], train_df[col]):
        if pd.isna(response) or not str(response).strip():
            continue
        choices = {item.strip() for item in str(response).split(",") if item.strip()}
        for choice in choices:
            rows.append((sport, choice))

    if not rows:
        continue
    selected = pd.DataFrame(rows, columns=["Sport", "Option"])
    counts = pd.crosstab(selected["Option"], selected["Sport"])
    counts = counts.reindex(columns=SPORTS, fill_value=0)
    # Denominator's ALL training ex for each sport, including who left Q unanswered
    sport_totals = train_df["label"].value_counts().reindex(SPORTS)
    percentages = counts.div(sport_totals, axis="columns") * 100
    percentages["Max–min gap (pp)"] = percentages.max(axis=1) - percentages.min(axis=1)
    percentages = percentages.sort_values("Max–min gap (pp)", ascending=False)

    print(f"\n{name} — percent selecting each option, by sport:")
    print(percentages.round(1).to_string())
    print("Note: Missing answers count in the denominator; options can sum above 100%.")

    percentages[SPORTS].head(10).plot(kind="bar", figsize=(9, 4))
    plt.title(f"{name}: selection percentages by sport (training split)")
    plt.ylabel("Percent of sport responses")
    plt.xlabel("Option")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(f"plots/{name}barplot.png")
    plt.close()

# (b) Free-text features vs sport
text_feature_names = ["Food/Drink", "Colour", "Song", "Feeling"]
# Exclude common connecting words from displayed top terms.
STOPWORDS = {"and", "the", "a", "an", "of", "to", "in", "on", "for", "with", "or", "i", "it", "is", "my", "this", "that", "at", "by", "me"}
for name in text_feature_names:
    col = feature_map[name]
    token_counts = {sport: Counter() for sport in SPORTS}
    doc_counts = {sport: Counter() for sport in SPORTS}
    sport_totals = train_df["label"].value_counts().reindex(SPORTS)

    for sport, response in zip(train_df["label"], train_df[col]):
        if pd.isna(response):
            continue
        # (e.g. "hot dog" vs "hotdog").
        tokens = [t for t in re.findall(r"[a-z]+", str(response).casefold())
                  if len(t) >= 2 and t not in STOPWORDS]
        token_counts[sport].update(tokens)
        doc_counts[sport].update(set(tokens))

    # Proportion of sport responses containing each word, regardless of repeated #s
    vocabulary = set().union(*(set(doc_counts[s]) for s in SPORTS))
    records = []
    for word in vocabulary:
        total_docs = sum(doc_counts[s][word] for s in SPORTS)
        if total_docs < 3:
            continue
        record = {"Word": word, "Total documents": total_docs}
        for sport in SPORTS:
            record[f"{sport} (%)"] = 100 * doc_counts[sport][word] / sport_totals[sport]
        record["Max–min gap (pp)"] = max(record[f"{s} (%)"] for s in SPORTS) - min(record[f"{s} (%)"] for s in SPORTS)
        records.append(record)
    if not records:
        print(f"\n{name}: no words reached the minimum document frequency of 3.")
        continue
    word_table = pd.DataFrame(records).sort_values(
        ["Max–min gap (pp)", "Total documents"], ascending=False
    )
    print(f"\n{name} — top words with differing sport frequencies (min 3 documents):")
    print(word_table.head(15).round(1).to_string(index=False))

print("\nInterpretation: Larger between-sport gaps/separation ratios suggest candidate features.")
print("Keep/drop decisions must also consider all 3 sports & validation performance.")
