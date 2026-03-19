"""Training pipeline for AgriVision crop recommendation models."""

from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "xgboost is required for module1_train.py. Install requirements first."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "crop_recommendation.csv"
MODELS_DIR = PROJECT_ROOT / "models"
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"


def load_dataset(path: Path) -> pd.DataFrame:
    """Load and validate the crop recommendation dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download it into data/crop_recommendation.csv"
        )

    df = pd.read_csv(path)
    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected.difference(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")
    if df.empty:
        raise ValueError("Dataset is empty. Please provide valid crop data rows.")
    return df


def build_search_spaces() -> Dict[str, Tuple[object, Dict[str, list]]]:
    """Define model objects and hyperparameter grids for GridSearchCV."""
    models_and_params = {
        "RandomForest": (
            RandomForestClassifier(random_state=42),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [None, 10, 15],
                "min_samples_split": [2, 5],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=42,
                eval_metric="mlogloss",
                objective="multi:softprob",
            ),
            {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.05, 0.1],
                "max_depth": [4, 6, 8],
            },
        ),
        "SVM": (
            SVC(),
            {
                "C": [0.1, 1, 10],
                "kernel": ["rbf", "linear"],
                "gamma": ["scale", "auto"],
            },
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=42),
            {
                "max_depth": [5, 10, None],
                "criterion": ["gini", "entropy"],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
    }
    return models_and_params


def run_training() -> None:
    """Train, compare, and persist the best crop recommendation model."""
    df = load_dataset(DATA_PATH)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    search_spaces = build_search_spaces()
    results = []
    best_name = None
    best_model = None
    best_test_acc = -1.0

    for algo_name, (model, params) in search_spaces.items():
        grid = GridSearchCV(
            estimator=model,
            param_grid=params,
            scoring="accuracy",
            cv=5,
            n_jobs=-1,
            verbose=1,
        )
        grid.fit(X_train_scaled, y_train)

        y_pred = grid.best_estimator_.predict(X_test_scaled)
        test_acc = accuracy_score(y_test, y_pred)

        results.append(
            {
                "Algorithm": algo_name,
                "Best CV Params": grid.best_params_,
                "Test Accuracy": round(test_acc, 4),
            }
        )

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_name = algo_name
            best_model = grid.best_estimator_

    results_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False)
    print("\nModel Comparison Table")
    print(results_df.to_string(index=False))

    if best_model is None or best_name is None:
        raise RuntimeError("Training failed to produce a best model.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "crop_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.pkl")

    print(f"\nSelected Best Model: {best_name}")
    print(f"Best Test Accuracy: {best_test_acc:.4f}")
    print("Saved artifacts: crop_model.pkl, scaler.pkl, label_encoder.pkl")


if __name__ == "__main__":
    run_training()
