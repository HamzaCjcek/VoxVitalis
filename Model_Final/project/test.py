import os
import joblib
import warnings

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_PATH = "eski/alzheimer_final_model.pkl"
OUTPUT_PATH = "model_columns.pkl"

# Feature definitions (Must match the training logic exactly)
SEARCH_TERMS = {
    "fillers": ["um", "uh", "er", "ah", "like", "you know", "hmm"],
    "empty_words": ["thing", "stuff", "something", "that", "it"],
    "target_words": ["cookie", "jar", "stool", "sink", "water", "overflow", "curtain", "boy", "girl", "woman"]
}

warnings.filterwarnings("ignore")


def generate_feature_names():
    """
    Reconstructs the feature names list based on the training pipeline's logic.
    This does not analyze audio; it strictly recreates the column order.
    """
    features = []

    # 1. Linguistic Features
    features.append("Kelime_Sayisi")
    features.append("TTR_Orani")

    # 2. Word Categories (Dictionary iteration order)
    # Python 3.7+ guarantees insertion order for dicts
    for category in SEARCH_TERMS.keys():
        features.append(f"Total_{category}")

    # 3. Acoustic Features (Time/Speech)
    features.extend([
        "Sure_Toplam",
        "Sure_Konusma",
        "Oran_Sessizlik",
        "Duraksama_Sayisi",
        "Konusma_Hizi"
    ])

    # 4. Pitch Features
    features.extend(["Pitch_Mean", "Pitch_Std"])

    # 5. MFCC Features (13 Mean, 13 Std)
    for i in range(13):
        features.append(f"MFCC_Mean_{i + 1}")
    for i in range(13):
        features.append(f"MFCC_Std_{i + 1}")

    # 6. RMS
    features.append("RMS_Mean")

    return features


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # 1. Validation
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    # 2. Load Model
    print(f"Loading model from {MODEL_PATH}...")
    clf = joblib.load(MODEL_PATH)
    columns = []

    # 3. Attempt Extraction
    # Method A: Built-in feature names (Scikit-learn 1.0+)
    if hasattr(clf, "feature_names_in_"):
        print("Found built-in feature names inside the model.")
        columns = list(clf.feature_names_in_)
    else:
        print("Built-in names not found. Reconstructing manually based on logic...")

        # Method B: Manual reconstruction
        columns = generate_feature_names()

        # Validate against model expectation
        if hasattr(clf, "n_features_in_"):
            expected = clf.n_features_in_
            found = len(columns)

            if expected == found:
                print(f"Validation successful: {found} features matched.")
            else:
                raise ValueError(f"Feature count mismatch! Model expects {expected}, but generated {found}.")

    # 4. Save
    if columns:
        joblib.dump(columns, OUTPUT_PATH)
        print(f"Success. Feature columns saved to: {OUTPUT_PATH}")
        print(f"First 5 features: {columns[:5]}")
    else:
        print("Failed to determine columns.")