from pathlib import Path
from zipfile import ZipFile

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "heart.csv"
STATLOG_ZIP_PATH = BASE_DIR / "data" / "statlog+heart.zip"
MODEL_PATH = BASE_DIR / "model" / "heart_model.pkl"
TARGET_COLUMN = "target"
EXPECTED_COLUMNS = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_blood_pressure",
    "cholesterol",
    "fasting_blood_sugar",
    "rest_ecg",
    "max_heart_rate",
    "exercise_angina",
    "oldpeak",
    "st_slope",
    "major_vessels",
    "thal",
    TARGET_COLUMN,
]

COLUMN_ALIASES = {
    "cp": "chest_pain_type",
    "chest_pain": "chest_pain_type",
    "restbp": "resting_blood_pressure",
    "trestbps": "resting_blood_pressure",
    "chol": "cholesterol",
    "fbs": "fasting_blood_sugar",
    "restecg": "rest_ecg",
    "thalach": "max_heart_rate",
    "exang": "exercise_angina",
    "slope": "st_slope",
    "ca": "major_vessels",
    "thalassemia": "thal",
    "goal": TARGET_COLUMN,
    "num": TARGET_COLUMN,
}


def normalize_name(name):
    cleaned = name.strip().lower().replace("-", "_").replace(" ", "_")
    return COLUMN_ALIASES.get(cleaned, cleaned)


def load_statlog_zip():
    with ZipFile(STATLOG_ZIP_PATH) as zip_file:
        with zip_file.open("heart.dat") as heart_data:
            df = pd.read_csv(
                heart_data,
                sep=r"\s+",
                header=None,
                names=EXPECTED_COLUMNS,
            )
    df = df.copy()
    df.loc[:, TARGET_COLUMN] = (df[TARGET_COLUMN] == 2).astype(int)
    return df


def load_heart_dataset():
    if DATASET_PATH.exists():
        df = pd.read_csv(DATASET_PATH)
        return df.rename(columns={column: normalize_name(column) for column in df.columns})
    if STATLOG_ZIP_PATH.exists():
        return load_statlog_zip()
    raise FileNotFoundError(
        "Dataset not found. Add heart.csv or statlog+heart.zip inside the data folder."
    )


def main():
    df = load_heart_dataset()

    if TARGET_COLUMN not in df.columns:
        raise KeyError(
            f"'{TARGET_COLUMN}' column not found. Found columns: {df.columns.tolist()}"
        )

    missing_columns = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise KeyError(
            "Missing expected columns for the heart model: "
            f"{missing_columns}. Found columns: {df.columns.tolist()}"
        )

    X = df.drop(TARGET_COLUMN, axis=1)[EXPECTED_COLUMNS[:-1]]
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

    print(f"Heart disease model trained successfully. Accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions))
    print(f"Training columns: {X.columns.tolist()}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
