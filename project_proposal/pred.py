import sys
import csv
import random

import numpy as np
import pandas as pd
import json
import re

# Load final selected model
model = np.load("nb_model.npz")

classes = model["classes"]
class_log_prior = model["class_log_prior"]
feature_log_prob = model["feature_log_prob"]

with open("nb_preprocessing.json", "r") as f:
    preprocessing = json.load(f)

# preprocessing.py
RAW_TO_FEATURES = {
#     "How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? "
# "Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy.": "Ease of Entry", 
                   "Success in this sport depends heavily on strategy and planning.": "Strategy", 
                   "Players must be comfortable with a high risk of injury.": "Injury Risk", 
                   "Individual brilliance can outweigh teamwork in this sport.": "Individual Brilliance", 
                   "Where might you play this sport?": "Location", 
                   "During which seasons would you be most likely to play this sport recreationally in Toronto?": "Seasons", 
                   "What types of music do you most associate with this sport?": "Music", 
                   "What foods and drinks do you associate with watching this sport in the place or culture you know best?": "Food/Drink", 
                   "What colour do you associate with this sport?": "Colour", 
                   "Which song do you associate with this sport?": "Song", 
                   "How do you feel when you watch this sport?": "Feeling"
                #    "How much would you be willing to pay for a decent seat at a professional competition of this sport?": "Willingness to Pay"
                   }

# NUMERIC = ["Ease of Entry", "Willingness to Pay"]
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

def clean_survey_features(data):
    """
    Clean survey columns used by the Naive Bayes model.
    """
    # Select only the col names, then rename 'em. This excludes respondence ID & sport label from model inputs.
    features = data.loc[:, list(RAW_TO_FEATURES)].rename(columns=RAW_TO_FEATURES)

    for name in features:
        # Convert responses -> lowercase, strings, trim spaces
        cleaned_name = features[name].astype("string").str.strip().str.lower()

        # Label "none" "n/a" placeholders as missing
        features[name] = cleaned_name.mask(cleaned_name.isin(MISSING_MARKERS))

    # # Convert 'Ease of Entry' ratings to #s. Invalid value -> NaN
    # features["Ease of Entry"] = pd.to_numeric(features["Ease of Entry"], errors="coerce").astype(float)

    # # Parse the price respnses.
    # features["Willingness to Pay"] = features["Willingness to Pay"].map(parse_price)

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

def transform_multiselect(data):
    """
    Convert multi-select responses into binary features using the same feature order as the trained encoder.
    """

    records = build_multiselect_features(data[MULTISELECT])

    feature_names = preprocessing["multiselect"]["feature_names"]

    features = []

    for name in feature_names:
        features.append(records[0].get(name, 0))

    return np.array(features, dtype=float)

def transform_missing_flags(features):
    """
    Create binary missing-value flags.
    """

    return features[MISSING_FLAG].iloc[0].to_numpy(dtype=float)

def transform_tfidf(text, column_name):
    """
    Manually reproduce sklearn's TfidfVectorizer transformation.
    """

    vocab = preprocessing[column_name]["vocabulary"]
    idf = np.array(preprocessing[column_name]["idf"])

    vector = np.zeros(len(vocab))

    # Tokenize text using sklearn's default token pattern
    tokens = re.findall(r"(?u)\b\w\w+\b", str(text).lower())

    # Count each word
    for token in tokens:
        if token in vocab:
            vector[vocab[token]] += 1

    # Apply IDF weighting
    vector *= idf

    # L2 normalization
    norm = np.linalg.norm(vector)

    if norm > 0:
        vector /= norm

    return vector

def transform_likert(features):
    """
    Manually reproduce Likert imputation and one-hot encoding.
    """

    statistics = preprocessing["likert"]["imputer_statistics"]
    categories = preprocessing["likert"]["categories"]

    encoded = []

    for i, name in enumerate(LIKERT):
        value = features[name].iloc[0]

        # Replace missing values with training-set imputation statistic
        if pd.isna(value):
            value = statistics[i]

        # One-hot encode using the saved categories
        for category in categories[i]:
            encoded.append(1 if value == category else 0)

    return np.array(encoded, dtype=float)

def transform_features(data):
    """
    Transform one raw survey response into the 838 features
    expected by the trained Naive Bayes model.
    """

    # Clean the raw survey response
    features = clean_survey_features(data)

    # 1. Multi-select features (24)
    multiselect = transform_multiselect(features)

    # 2. Missing-value flags (2)
    missing_flags = transform_missing_flags(features)

    # 3. TF-IDF features (193 + 66 + 242 + 296)
    text_features = []

    for name in TEXT:
        text_features.append(
            transform_tfidf(features[name].iloc[0], name)
        )

    text_features = np.concatenate(text_features)

    # 4. Likert features (15)
    likert = transform_likert(features)

    # Combine everything in training order
    X = np.concatenate([
        multiselect,
        missing_flags,
        text_features,
        likert
    ])

    return X


def predict(row):
    data = pd.DataFrame([row])

    X = transform_features(data)

    X = X.reshape(1, -1)

    scores = class_log_prior + X @ feature_log_prob.T

    prediction = classes[np.argmax(scores)]
    print("Feature shape:", X.shape)

    return str(prediction)

def predict_all(filename):
    df = pd.read_csv(filename)

    predictions = []

    for idx, row in df.iterrows():
        pred = predict(row)
        predictions.append(pred)

    return predictions

if __name__ == "__main__":
    print(predict_all(sys.argv[1])[:10])