"""
Project 2: Data Classification Using AI
DecodeLabs - Industrial Training Kit (Batch 2026)

Goal:
Build a basic classification model using a small dataset (Iris).
Pipeline: Input -> Process -> Output (the IPO framework)

Key Requirements:
- Load and understand a dataset
- Split data into training and testing sets
- Apply a simple classification algorithm (K-Nearest Neighbors)
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
)
import pandas as pd

# -----------------------------------------------------------------------
# PHASE 1: INPUT (Raw Feed) -- The Iris Benchmark
# 150 samples, 3 classes (Setosa, Versicolor, Virginica), 4 features
# -----------------------------------------------------------------------
def load_data():
    """Load the Iris dataset and return features (X), labels (y), and names."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names


def explore_data(X, y, feature_names, target_names):
    """Print a quick summary so we 'understand the dataset' before modeling."""
    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = [target_names[i] for i in y]

    print("=" * 60)
    print(" DATASET OVERVIEW")
    print("=" * 60)
    print(f"Samples: {len(df)}  |  Classes: {len(target_names)}  |  Features: {len(feature_names)}")
    print(f"Classes: {list(target_names)}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nClass distribution:")
    print(df["species"].value_counts())
    print()


# -----------------------------------------------------------------------
# PHASE 2: PROCESS (The Logic Skeleton)
# Scale -> Split -> Train (fit) -- this is Supervised Learning:
# we provide history (labeled data), the machine derives the logic.
# -----------------------------------------------------------------------
def build_and_train_model(X, y, k=5, test_size=0.2, random_state=42):
    """
    Scales features, splits into train/test sets, and trains a KNN classifier.
    Returns the trained model, the scaler, and the test data (for evaluation).
    """
    # The Gatekeeper Rule: scale first so no feature dominates due to units
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Structural Integrity: shuffle + split to remove order bias
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Instantiate -> Fit -> (Predict happens in evaluate_model)
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    return model, scaler, X_test, y_test


# -----------------------------------------------------------------------
# PHASE 3: OUTPUT (Response Generation / Validation)
# Never trust accuracy alone -- confusion matrix + F1 score tell the real story
# -----------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, target_names):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")
    cm = confusion_matrix(y_test, predictions)

    print("=" * 60)
    print(" MODEL EVALUATION")
    print("=" * 60)
    print(f"Accuracy: {accuracy:.2%}")
    print(f"F1 Score (weighted): {f1:.2%}")
    print("\nConfusion Matrix:")
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    print(cm_df)
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=target_names))

    return accuracy, f1


# -----------------------------------------------------------------------
# BONUS: Predict a brand-new, unseen flower sample
# -----------------------------------------------------------------------
def predict_new_sample(model, scaler, target_names, sample):
    """
    sample: list of 4 values [sepal_length, sepal_width, petal_length, petal_width]
    """
    sample_scaled = scaler.transform([sample])
    prediction = model.predict(sample_scaled)[0]
    probabilities = model.predict_proba(sample_scaled)[0]

    print("=" * 60)
    print(" NEW SAMPLE PREDICTION")
    print("=" * 60)
    print(f"Input: {sample}")
    print(f"Predicted species: {target_names[prediction]}")
    for name, prob in zip(target_names, probabilities):
        print(f"  {name}: {prob:.1%}")
    print()


def run_pipeline():
    print("\n" + "=" * 60)
    print(" Project 2: Data Classification Using AI (KNN + Iris)")
    print(" DecodeLabs Industrial Training Kit")
    print("=" * 60 + "\n")

    # INPUT
    X, y, feature_names, target_names = load_data()
    explore_data(X, y, feature_names, target_names)

    # PROCESS
    model, scaler, X_test, y_test = build_and_train_model(X, y, k=5)

    # OUTPUT
    evaluate_model(model, X_test, y_test, target_names)

    # BONUS: try a new, unseen flower
    example_sample = [5.1, 3.5, 1.4, 0.2]  # looks like a Setosa
    predict_new_sample(model, scaler, target_names, example_sample)


if __name__ == "__main__":
    run_pipeline()
