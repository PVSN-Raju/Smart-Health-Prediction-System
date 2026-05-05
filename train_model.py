from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "diabetes.csv"
MODEL_PATH = BASE_DIR / "model" / "diabetes_model.pkl"
TARGET_COLUMN = "Outcome"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Add diabetes.csv inside the data folder before training."
        )

    df = pd.read_csv(DATASET_PATH)

    if TARGET_COLUMN not in df.columns:
        raise KeyError(
            f"'{TARGET_COLUMN}' column not found. Found columns: {df.columns.tolist()}"
        )

    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Diabetes model trained successfully. Accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions))
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
