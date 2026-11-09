"""
Data Encoding step for - Decision Trees, Softmax Regression, Multinomial Naive-Bayes
"""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import re
import numpy as np

DATASET = (Path(__file__).resolve().parents[1] / "data" / "csc311_project_training_202609.csv")
SET_SEED = 1010165802

# Encoding requirements
RAW_TO_FEATURES = {"How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? "
"Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy.": "Ease of Entry", 
                   "Success in this sport depends heavily on strategy and planning.": "Strategy", 
                   "Players must be comfortable with a high risk of injury.": "Injury Risk", 
                   "Individual brilliance can outweigh teamwork in this sport.": "Individual Brilliance", 
                   "Where might you play this sport?": "Location", 
                   "During which seasons would you be most likely to play this sport recreationally in Toronto?": "Seasons", 
                   "What types of music do you most associate with this sport?": "Music", 
                   "What foods and drinks do you associate with watching this sport in the place or culture you know best?": "Food/Drink", 
                   "What colour do you associate with this sport?": "Colour", 
                   "Which song do you associate with this sport?": "Song", 
                   "How do you feel when you watch this sport?": "Feeling", 
                   "How much would you be willing to pay for a decent seat at a professional competition of this sport?": "Willingness to Pay"}

NUMERIC = ["Ease of Entry", "Willingness to Pay"]
LIKERT = ["Strategy", "Injury Risk", "Individual Brilliance"]
MULTISELECT = ["Location", "Seasons", "Music"]
TEXT = ["Food/Drink", "Colour", "Song", "Feeling"]
MISSING_FLAG = ["Food/Drink_missing", "Song_missing"]

LIKERT_MAP = {
    "strongly disagree": 1,
    "disagree": 2,
    "neutral": 3,
    "agree": 4,
    "strongly agree": 5
}

MISSING_MARKERS = {"", "na", "n/a", "none", "null","nan", "-", "[]"}
# Exact written-out amts observed in training split
SPELLED_PRICES = {"twenty five": 25, "thirty": 30, "forty five": 45}
AMOUNT = r"\d+(?:\.\d+)?"
AMOUNT_START = r"(?<![\w.+-])"
AMOUNT_END = r"(?!\w|\.\d)"
PRICE_RANGE = re.compile(
    rf"{AMOUNT_START}({AMOUNT})\s*(?:-|to)\s*({AMOUNT}){AMOUNT_END}"
)
ONE_AMOUNT = re.compile(rf"{AMOUNT_START}({AMOUNT}){AMOUNT_END}")
CURRENCY = re.compile(
    r"\$|\b(?:cad|usd|(?:canadian\s+)?dollars?|bucks)\b|(?<=\d)(?:cad|usd)\b"
)

def load_split(path=DATASET):
    """
    Return raw train/val/test df in raw CSV ordered rows.
    """
    data = pd.read_csv(path)
    response_ids = data["id"].unique()

    # Put 30% of response_ids to remaining_ids & other 70% to training_ids.
    training_ids, remaining_ids = train_test_split(response_ids, test_size=0.3, random_state=SET_SEED)

    # Split 30% remaining_ids by 1/2.
    validation_ids, test_ids = train_test_split(remaining_ids, test_size=0.5, random_state=SET_SEED)

    return tuple(data.loc[data["id"].isin(ids)].copy() for ids in (training_ids, validation_ids, test_ids))


def parse_price(payment):
    """
    Convert amount/range to a number.
    """
    # Imputation will handle thi
    if pd.isna(payment):
        return np.nan

    # Standardize - so that price ranges "100-200" match w/ "100-200"
    response = payment.replace("-", "-").replace("-", "-")

    # Remove separators, like "2,000" "10 000" to digits like "2000" "10000"
    response = re.sub(r"(?<=\d)[, ](?=\d{3}\b)", "", response)

    # Remove currency markers/extra spaces
    response = " ".join(CURRENCY.sub(" ", response).split())

    # Match spelled prices with SPELLED_PRICES dictionary.
    spelled_prices = response.strip(".!").replace("-", " ")
    if spelled_prices in SPELLED_PRICES:
        return float(SPELLED_PRICES[spelled_prices])

    # Payment: 0
    if re.match(r"^none\b|^i (?:would not|wouldn't|wouldnt) pay (?:to watch|for)\b",
                response,
    ):
        return 0.0

    # Ignore responses that didn't provide price. 
    # e.g. "1 to 10 scale i will put a 2 as the ticket price is too high and i prefer to watch it online instead of in person." 
    if re.search(r"\bscale\b", response):
        return np.nan

    # Find price ranges, then remove those ranges from text b4
    # Look for standalone amounts so that endpoints aren't re-counted.
    price_range = list(PRICE_RANGE.finditer(response))
    other_amounts = ONE_AMOUNT.findall(PRICE_RANGE.sub(" ", response))

    # Get midpt for price range
    if len(price_range) == 1 and not other_amounts:
        low, high = price_range[0].groups()
        return (float(low) + float(high)) / 2

    # Use direct standalone amnt
    if not price_range and len(other_amounts) == 1:
        return float(other_amounts[0])

    # When response's still missing
    return np.nan

def clean_survey_features(data):
    """
    Clean survey responses before applying fitted encoders.
    """
    # Select only the col names, then rename 'em. This excludes respondence ID & sport label from model inputs.
    features = data.loc[:, list(RAW_TO_FEATURES)].rename(columns=RAW_TO_FEATURES)

    for name in features:
        # Convert responses -> lowercase, strings, trim spaces
        cleaned_name = features[name].astype("string").str.strip().str.lower()

        # Label "none" "n/a" placeholders as missing
        features[name] = cleaned_name.mask(cleaned_name.isin(MISSING_MARKERS))

    # Convert 'Ease of Entry' ratings to #s. Invalid value -> NaN
    features["Ease of Entry"] = pd.to_numeric(features["Ease of Entry"], errors="coerce").astype(float)

    # Parse the price respnses.
    features["Willingness to Pay"] = features["Willingness to Pay"].map(parse_price)

    # Map LIKERT to scores 1-5.
    for name in LIKERT:
        features[name] = features[name].map(LIKERT_MAP)

    # 1 for missing, 0 OW.
    for name in ("Food/Drink", "Song"):
        features[f"{name}_missing"] = features[name].isna().astype(int)

    # Give missing text single token so that TF-IDF sees it as 1 term
    for name in TEXT:
        features[name] = features[name].fillna("no_response")

    # Give missing multi-select ans their own category for multi-hot encoding 
    features[MULTISELECT] = features[MULTISELECT].fillna("unknown")

    return features

def build_multiselect_features(data):
    """
    Create binary features from comma-separated survery seelctions.
    """
    records = []
    # Each row has 1 answer per multi-seleect question
    for row in data.itertuples(index=False, name=None):
        row_features = {}

        # Pair each ques name w/ its answer in this row
        for question, response in zip(data.columns, row):
            options = response.split(",")

            for option in options:
                option = option.strip()

                if not option:
                    continue

                feature_name = f"{question}={option}"
                # 1 -> Option was chosen
                row_features[feature_name] = 1

        records.append(row_features)
    return records


def build_preprocessor(model_family, *, likert_encoding="ordinal"):
    """
    Build unfitted preprocessing pipeling for 1 model fam.
    """
    if model_family not in {"tree", "softmax", "naive_bayes"}:
        raise ValueError(f"Unknown Likert encoding: {likert_encoding}")

    # (name for curr step, transformer to apply, cols to transform)
    column_transformers = []

    # 1. Turn multi-select ans into dictionaries of selected options.
    # Then DictVectorizer turns those into dictionaries into cols of 0s & 1s.
    multiselect_pipeline = make_pipeline(
        FunctionTransformer(build_multiselect_features),DictVectorizer(),
        )
    column_transformers.append(("multiselect", multiselect_pipeline, MULTISELECT))

    # 2. Keep 'Food/Drink' & 'Song' missingness flags as is
    column_transformers.append(("missing_flags", "passthrough", MISSING_FLAG))

    # 3. Assign each text ques its own TF-IDF vocab. Keep terms that appear >= 2 training respnoses for that question, w/ <= 500 terms/ques
    for name in TEXT:
        text_encoder = TfidfVectorizer(min_df=2, max_features=500)
        column_transformers.append((name, text_encoder, name))

    # 4. Add 'Ease of Entry' & 'Willingness to Pay' for Decision Tree & Softmax Regression
    # Fill missing vals w/ each col's training median.
    # Softmax regression also standardizes these cols via training stats.
    if model_family != "naive_bayes":
        numeric_steps = [SimpleImputer(strategy="median")]

        if model_family == "softmax":
            numeric_steps.append(StandardScaler())

        numeric_pipeline = make_pipeline(*numeric_steps)
        column_transformers.append(("numeric", numeric_pipeline, NUMERIC))

    # 5. Filling missing Likert ans w/ each ques' most frequent training ans.
    likert_steps = [SimpleImputer(strategy="most_frequent")]

    if model_family == "naive_bayes" or likert_encoding == "onehot":
        likert_steps.append(OneHotEncoder(handle_unknown="ignore"))

    # W/ ordinal encoding, softmax regression standardizes scores 1-5.
    # Decision Tree uses scores directly.
    elif model_family == "softmax":
        likert_steps.append(StandardScaler())

    likert_pipeline = make_pipeline(*likert_steps)
    column_transformers.append(("likert", likert_pipeline, LIKERT))

    # 6. Apply each transformer to its assigned cols & combine results into 1 feature matrix
    encoder = ColumnTransformer(column_transformers, sparse_threshold=1.0)

    # 1st: Clean raw survey ans. 2nd: Encode cleaned cols
    survey_cleaner = FunctionTransformer(clean_survey_features)
    preprocessor = make_pipeline(survey_cleaner, encoder)

    return preprocessor

def main():
    # Load the 3 splis. All rows from 1 respondent stay in same split.
    train, val, test = load_split()

    # Print the # of unique respondents & total survey rows in each split
    for name, data in [("Train", train), ("Validation", val), ("Test", test)]:
        print(f"{name}: {data['id'].nunique()} respondents, {len(data)} rows")

    # Check that preprocessing pipeline works for each model fam
    for model_family in ("tree", "softmax", "naive_bayes"):
        encoder = build_preprocessor(model_family)

        # Learn preprocessing settings from traiing data & encode 'em
        X_train = encoder.fit_transform(train)

        # Encode validation data via the same settings learned from training.
        # Save test encoding for final evaluation
        X_val = encoder.transform(val)

        print(f"{model_family}: X_train {X_train.shape}, X_val {X_val.shape}")

if __name__ == "__main__":
    main()

# Train: 203 respondents, 609 rows
# Validation: 43 respondents, 129 rows
# Test: 44 respondents, 132 rows

# tree: X_train (609, 748), X_val (129, 748)
# softmax: X_train (609, 748), X_val (129, 748)
# naive_bayes: X_train (609, 758), X_val (129, 758)

# 1. (609, 748): 609 training rows & 748 encoded features
# 2. tree & softmax both produce 748 features. Softmax scales some columns, which changes their values but keeps same # of cols.
# 3. Naive Bayes produces 758 features bc it replaces 3 ordinal Likert columns w/ 15 one-hot columns & drops 2 numeric columns: 748 − 3 + 15 − 2 = 758.