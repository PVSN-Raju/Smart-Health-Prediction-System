from pathlib import Path
from zipfile import ZipFile

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "liver.csv"
ILPD_PATH = BASE_DIR / "data" / "Indian Liver Patient Dataset (ILPD).csv"
ZIP_PATH = BASE_DIR / "data" / "ilpd+indian+liver+patient+dataset.zip"
MODEL_PATH = BASE_DIR / "model" / "liver_model.pkl"

FEATURE_COLUMNS = [
    "age",
    "gender",
    "total_bilirubin",
    "direct_bilirubin",
    "alkaline_phosphotase",
    "alamine_aminotransferase",
    "aspartate_aminotransferase",
    "total_proteins",
    "albumin",
    "albumin_and_globulin_ratio",
]
TARGET_COLUMN = "target"
CSV_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]
NUMERIC_COLUMNS = [column for column in FEATURE_COLUMNS if column != "gender"]


def read_liver_frame(source):
    return pd.read_csv(source, header=None, names=CSV_COLUMNS)


def load_dataset():
    if CSV_PATH.exists():
        return read_liver_frame(CSV_PATH)
    if ILPD_PATH.exists():
        return read_liver_frame(ILPD_PATH)
    if ZIP_PATH.exists():
        with ZipFile(ZIP_PATH) as zip_file:
            with zip_file.open("Indian Liver Patient Dataset (ILPD).csv") as liver_file:
                return read_liver_frame(liver_file)
    raise FileNotFoundError(
        "Liver dataset not found. Add liver.csv, Indian Liver Patient Dataset (ILPD).csv, "
        "or ilpd+indian+liver+patient+dataset.zip inside the data folder."
    )


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                NUMERIC_COLUMNS,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                ["gender"],
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(n_estimators=300, random_state=42)),
        ]
    )


def main():
    df = load_dataset().copy()
    df.loc[:, "gender"] = df["gender"].astype(str).str.strip()
    df.loc[:, TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    df.loc[:, TARGET_COLUMN] = (df[TARGET_COLUMN].astype(int) == 1).astype(int)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"Liver model trained successfully. Accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions))
    print(f"Training columns: {FEATURE_COLUMNS}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
