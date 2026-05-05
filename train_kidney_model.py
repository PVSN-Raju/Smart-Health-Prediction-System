from io import StringIO
from pathlib import Path
import subprocess
import csv
import numpy as np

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
CSV_PATH = BASE_DIR / "data" / "kidney.csv"
RAR_PATH = BASE_DIR / "data" / "Chronic_Kidney_Disease.rar"
ZIP_PATH = BASE_DIR / "data" / "chronic+kidney+disease.zip"
MODEL_PATH = BASE_DIR / "model" / "kidney_model.pkl"

FEATURE_COLUMNS = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "rbc",
    "pc",
    "pcc",
    "ba",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wbcc",
    "rbcc",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
]
TARGET_COLUMN = "class"
NUMERIC_COLUMNS = ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]
CATEGORICAL_COLUMNS = [column for column in FEATURE_COLUMNS if column not in NUMERIC_COLUMNS]
ARFF_MEMBER = "Chronic_Kidney_Disease/chronic_kidney_disease.arff"


def parse_kidney_rows(csv_text):
    rows = []
    reader = csv.reader(StringIO(csv_text))
    expected_length = len(FEATURE_COLUMNS) + 1
    for row in reader:
        if not row:
            continue
        while row and row[-1] == "":
            row = row[:-1]
        if len(row) != expected_length:
            continue
        rows.append(row)
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS + [TARGET_COLUMN])


def load_from_rar():
    result = subprocess.run(
        ["bsdtar", "-xOf", str(RAR_PATH), ARFF_MEMBER],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line for line in result.stdout.splitlines() if line and not line.startswith("%")]
    data_start = next(index for index, line in enumerate(lines) if line.strip().lower() == "@data")
    csv_text = "\n".join(lines[data_start + 1 :])
    return parse_kidney_rows(csv_text)


def load_from_zip():
    result = subprocess.run(
        ["bsdtar", "-xOf", str(ZIP_PATH), "Chronic_Kidney_Disease.rar"],
        capture_output=True,
        check=True,
    )
    temp_rar = BASE_DIR / "data" / "_kidney_temp.rar"
    temp_rar.write_bytes(result.stdout)
    try:
        result = subprocess.run(
            ["bsdtar", "-xOf", str(temp_rar), ARFF_MEMBER],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        temp_rar.unlink(missing_ok=True)
    lines = [line for line in result.stdout.splitlines() if line and not line.startswith("%")]
    data_start = next(index for index, line in enumerate(lines) if line.strip().lower() == "@data")
    csv_text = "\n".join(lines[data_start + 1 :])
    return parse_kidney_rows(csv_text)


def load_dataset():
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
    elif RAR_PATH.exists():
        df = load_from_rar()
    elif ZIP_PATH.exists():
        df = load_from_zip()
    else:
        raise FileNotFoundError(
            "Kidney dataset not found. Add kidney.csv, Chronic_Kidney_Disease.rar, "
            "or chronic+kidney+disease.zip inside the data folder."
        )

    df.columns = [str(column).strip().lower().replace(" ", "_") for column in df.columns]
    df = df.replace({"?": np.nan, "\t?": np.nan, "\tyes": "yes", "\tno": "no", " yes": "yes", " no": "no"})
    for column in FEATURE_COLUMNS:
        if column in NUMERIC_COLUMNS:
            df.loc[:, column] = pd.to_numeric(df[column], errors="coerce")
        else:
            df.loc[:, column] = (
                df[column].astype(str).str.strip().str.replace("\t", "", regex=False).replace("nan", np.nan)
            )
    df.loc[:, TARGET_COLUMN] = (
        df[TARGET_COLUMN]
        .astype(str)
        .str.strip()
        .str.replace("\t", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    return df


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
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
                CATEGORICAL_COLUMNS,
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
    df = load_dataset()
    missing_columns = [column for column in FEATURE_COLUMNS + [TARGET_COLUMN] if column not in df.columns]
    if missing_columns:
        raise KeyError(f"Kidney dataset is missing columns: {missing_columns}")

    df = df[df[TARGET_COLUMN].isin(["ckd", "notckd"])].copy()
    df.loc[:, TARGET_COLUMN] = (df[TARGET_COLUMN] == "ckd").astype(int)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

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

    print(f"Kidney model trained successfully. Accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions))
    print(f"Training columns: {FEATURE_COLUMNS}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
