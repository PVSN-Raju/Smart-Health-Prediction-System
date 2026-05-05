import json
import os
import sqlite3
from functools import wraps
from pathlib import Path

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, session, url_for
import pandas as pd
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import joblib
except ImportError:  # pragma: no cover - handled during setup
    joblib = None


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
INSTANCE_DIR = BASE_DIR / "instance"
DB_PATH = INSTANCE_DIR / "predictions.db"


def number_field(name, label):
    return {"name": name, "label": label, "type": "number"}


def select_field(name, label, options):
    return {"name": name, "label": label, "type": "select", "options": options}


def mapped_select_field(name, label, options, value_map):
    return {
        "name": name,
        "label": label,
        "type": "select",
        "options": options,
        "value_map": value_map,
    }


DISEASE_CONFIG = {
    "diabetes": {
        "name": "Diabetes",
        "description": "Estimate diabetes risk from common clinical indicators.",
        "model_path": MODEL_DIR / "diabetes_model.pkl",
        "dataset_paths": [BASE_DIR / "data" / "diabetes.csv"],
        "model_features": [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ],
        "fields": [
            number_field("pregnancies", "Pregnancies"),
            number_field("glucose", "Glucose"),
            number_field("blood_pressure", "Blood Pressure"),
            number_field("skin_thickness", "Skin Thickness"),
            number_field("insulin", "Insulin"),
            number_field("bmi", "BMI"),
            number_field("diabetes_pedigree", "Diabetes Pedigree Function"),
            number_field("age", "Age"),
        ],
        "positive_message": "Higher diabetes risk detected.",
        "negative_message": "Lower diabetes risk detected.",
        "training_hint": "Run python train_model.py after adding data/diabetes.csv.",
    },
    "heart": {
        "name": "Heart Disease",
        "description": "Estimate heart disease risk using cardiovascular health signals.",
        "model_path": MODEL_DIR / "heart_model.pkl",
        "dataset_paths": [
            BASE_DIR / "data" / "heart.csv",
            BASE_DIR / "data" / "statlog+heart.zip",
        ],
        "model_features": [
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
        ],
        "fields": [
            number_field("age", "Age"),
            mapped_select_field(
                "sex",
                "Gender",
                ["Male", "Female"],
                {"Male": 1.0, "Female": 0.0},
            ),
            number_field("chest_pain_type", "Chest Pain Type"),
            number_field("resting_blood_pressure", "Resting Blood Pressure"),
            number_field("cholesterol", "Cholesterol"),
            number_field("fasting_blood_sugar", "Fasting Blood Sugar"),
            number_field("rest_ecg", "Resting ECG"),
            number_field("max_heart_rate", "Max Heart Rate"),
            number_field("exercise_angina", "Exercise Induced Angina"),
            number_field("oldpeak", "Oldpeak"),
            number_field("st_slope", "ST Slope"),
            number_field("major_vessels", "Number of Major Vessels"),
            number_field("thal", "Thal"),
        ],
        "positive_message": "Higher heart disease risk detected.",
        "negative_message": "Lower heart disease risk detected.",
        "training_hint": (
            "Run python train_heart_model.py after adding data/heart.csv "
            "or placing statlog+heart.zip in the data folder."
        ),
    },
    "kidney": {
        "name": "Chronic Kidney Disease",
        "description": "Estimate chronic kidney disease risk from lab values and symptoms.",
        "model_path": MODEL_DIR / "kidney_model.pkl",
        "dataset_paths": [
            BASE_DIR / "data" / "kidney.csv",
            BASE_DIR / "data" / "Chronic_Kidney_Disease.rar",
            BASE_DIR / "data" / "chronic+kidney+disease.zip",
        ],
        "model_features": [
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
        ],
        "fields": [
            number_field("age", "Age"),
            number_field("bp", "Blood Pressure"),
            select_field("sg", "Specific Gravity", ["1.005", "1.010", "1.015", "1.020", "1.025"]),
            select_field("al", "Albumin", ["0", "1", "2", "3", "4", "5"]),
            select_field("su", "Sugar", ["0", "1", "2", "3", "4", "5"]),
            select_field("rbc", "Red Blood Cells", ["normal", "abnormal"]),
            select_field("pc", "Pus Cell", ["normal", "abnormal"]),
            select_field("pcc", "Pus Cell Clumps", ["present", "notpresent"]),
            select_field("ba", "Bacteria", ["present", "notpresent"]),
            number_field("bgr", "Blood Glucose Random"),
            number_field("bu", "Blood Urea"),
            number_field("sc", "Serum Creatinine"),
            number_field("sod", "Sodium"),
            number_field("pot", "Potassium"),
            number_field("hemo", "Hemoglobin"),
            number_field("pcv", "Packed Cell Volume"),
            number_field("wbcc", "White Blood Cell Count"),
            number_field("rbcc", "Red Blood Cell Count"),
            select_field("htn", "Hypertension", ["yes", "no"]),
            select_field("dm", "Diabetes Mellitus", ["yes", "no"]),
            select_field("cad", "Coronary Artery Disease", ["yes", "no"]),
            select_field("appet", "Appetite", ["good", "poor"]),
            select_field("pe", "Pedal Edema", ["yes", "no"]),
            select_field("ane", "Anemia", ["yes", "no"]),
        ],
        "positive_message": "Higher chronic kidney disease risk detected.",
        "negative_message": "Lower chronic kidney disease risk detected.",
        "training_hint": (
            "Run python train_kidney_model.py after adding kidney.csv or "
            "placing the chronic kidney disease archive in the data folder."
        ),
    },
    "liver": {
        "name": "Liver Disease",
        "description": "Estimate liver disease risk from clinical chemistry values.",
        "model_path": MODEL_DIR / "liver_model.pkl",
        "dataset_paths": [
            BASE_DIR / "data" / "liver.csv",
            BASE_DIR / "data" / "Indian Liver Patient Dataset (ILPD).csv",
            BASE_DIR / "data" / "ilpd+indian+liver+patient+dataset.zip",
        ],
        "model_features": [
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
        ],
        "fields": [
            number_field("age", "Age"),
            select_field("gender", "Gender", ["Male", "Female"]),
            number_field("total_bilirubin", "Total Bilirubin"),
            number_field("direct_bilirubin", "Direct Bilirubin"),
            number_field("alkaline_phosphotase", "Alkaline Phosphotase"),
            number_field("alamine_aminotransferase", "Alamine Aminotransferase"),
            number_field("aspartate_aminotransferase", "Aspartate Aminotransferase"),
            number_field("total_proteins", "Total Proteins"),
            number_field("albumin", "Albumin"),
            number_field("albumin_and_globulin_ratio", "Albumin and Globulin Ratio"),
        ],
        "positive_message": "Higher liver disease risk detected.",
        "negative_message": "Lower liver disease risk detected.",
        "training_hint": (
            "Run python train_liver_model.py after adding liver.csv or "
            "placing the ILPD dataset file in the data folder."
        ),
    },
}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret-change-me")


def get_db_connection():
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_db_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                disease_key TEXT NOT NULL,
                disease_name TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
            """
        )
        prediction_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "user_id" not in prediction_columns:
            connection.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")
        connection.commit()


def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    with get_db_connection() as connection:
        return connection.execute(
            "SELECT id, full_name, email FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if current_user() is None:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required"}), 401
            flash("Please log in to access the dashboard.", "error")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


@app.context_processor
def inject_auth_context():
    return {"current_user": current_user()}


def serialize_prediction(row):
    return {
        "id": row["id"],
        "disease_key": row["disease_key"],
        "disease_name": row["disease_name"],
        "inputs": json.loads(row["inputs_json"]),
        "prediction": row["prediction"],
        "probability": row["probability"],
        "created_at": row["created_at"],
    }


def create_user(full_name, email, password):
    with get_db_connection() as connection:
        connection.execute(
            """
            INSERT INTO users (full_name, email, password_hash)
            VALUES (?, ?, ?)
            """,
            (full_name, email.lower(), generate_password_hash(password)),
        )
        connection.commit()


def authenticate_user(email, password):
    with get_db_connection() as connection:
        user = connection.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.lower(),),
        ).fetchone()
    if user and check_password_hash(user["password_hash"], password):
        return user
    return None


def save_prediction(disease_key, disease_name, inputs, prediction, probability):
    user = current_user()
    with get_db_connection() as connection:
        connection.execute(
            """
            INSERT INTO predictions (user_id, disease_key, disease_name, inputs_json, prediction, probability)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"] if user else None,
                disease_key,
                disease_name,
                json.dumps(inputs),
                int(prediction),
                probability,
            ),
        )
        connection.commit()


def fetch_recent_predictions(limit=6):
    user = current_user()
    with get_db_connection() as connection:
        if user:
            rows = connection.execute(
                """
                SELECT id, disease_key, disease_name, inputs_json, prediction, probability, created_at
                FROM predictions
                WHERE user_id = ?
                ORDER BY datetime(created_at) DESC, id DESC
                LIMIT ?
                """,
                (user["id"], limit),
            ).fetchall()
        else:
            rows = []
    return [serialize_prediction(row) for row in rows]


def load_model(model_path):
    if joblib is None or not model_path.exists():
        return None
    return joblib.load(model_path)


def parse_input_value(raw_value, field):
    if field["type"] == "select" and "value_map" in field:
        mapped_value = field["value_map"].get(str(raw_value).strip())
        if mapped_value is None:
            raise ValueError("Invalid mapped select value")
        return mapped_value
    if field["type"] == "number":
        return float(raw_value)
    return str(raw_value).strip()


def get_form_values(form, fields):
    values = []
    input_snapshot = {}
    for field in fields:
        raw_value = form[field["name"]].strip()
        parsed_value = parse_input_value(raw_value, field)
        values.append(parsed_value)
        input_snapshot[field["name"]] = parsed_value
    return values, input_snapshot


def get_json_values(payload, fields):
    values = []
    input_snapshot = {}
    for field in fields:
        if field["name"] not in payload:
            raise KeyError(field["name"])
        parsed_value = parse_input_value(payload[field["name"]], field)
        values.append(parsed_value)
        input_snapshot[field["name"]] = parsed_value
    return values, input_snapshot


def dataset_ready(disease):
    return any(path.exists() for path in disease["dataset_paths"])


def build_disease_overview():
    diseases = {}
    for disease_key, disease in DISEASE_CONFIG.items():
        disease_copy = disease.copy()
        disease_copy["dataset_ready"] = dataset_ready(disease)
        disease_copy["model_ready"] = disease["model_path"].exists()
        diseases[disease_key] = disease_copy
    return diseases


def run_prediction(disease_key, disease, values, input_snapshot):
    model = load_model(disease["model_path"])
    if model is None:
        raise FileNotFoundError(
            f"The {disease['name']} model is not trained yet. {disease['training_hint']}"
        )

    feature_names = disease.get("model_features", [field["name"] for field in disease["fields"]])
    input_frame = pd.DataFrame([values], columns=feature_names)

    prediction = int(model.predict(input_frame)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(input_frame)[0][1] * 100)

    save_prediction(disease_key, disease["name"], input_snapshot, prediction, probability)
    return prediction, probability


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user() is not None:
        return redirect(url_for("index"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not email or not password:
            flash("Please fill in all required signup fields.", "error")
        elif password != confirm_password:
            flash("Passwords do not match.", "error")
        else:
            try:
                create_user(full_name, email, password)
                user = authenticate_user(email, password)
                session["user_id"] = user["id"]
                flash("Account created successfully.", "success")
                return redirect(url_for("index"))
            except sqlite3.IntegrityError:
                flash("An account with that email already exists.", "error")

    return render_template("auth.html", mode="signup")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user() is not None:
        return redirect(url_for("index"))

    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        user = authenticate_user(email, password)
        if user is None:
            flash("Invalid email or password.", "error")
        else:
            session["user_id"] = user["id"]
            flash("Welcome back.", "success")
            return redirect(url_for("index"))

    return render_template("auth.html", mode="login")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    return render_template(
        "index.html",
        diseases=build_disease_overview(),
        recent_predictions=fetch_recent_predictions(),
    )


@app.route("/history")
@login_required
def history():
    return render_template(
        "history.html",
        recent_predictions=fetch_recent_predictions(limit=30),
    )


@app.route("/predict/<disease_key>", methods=["GET", "POST"])
@login_required
def predict_disease(disease_key):
    disease = DISEASE_CONFIG.get(disease_key)
    if disease is None:
        abort(404)

    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            values, input_snapshot = get_form_values(request.form, disease["fields"])
            prediction, probability = run_prediction(disease_key, disease, values, input_snapshot)
        except ValueError:
            error = "Please enter valid values in every field."
        except FileNotFoundError as exc:
            error = str(exc)

    return render_template(
        "disease_form.html",
        disease_key=disease_key,
        disease=disease,
        prediction=prediction,
        probability=probability,
        error=error,
    )


@app.route("/api/health")
def api_health():
    return jsonify(
        {
            "status": "ok",
            "service": "smart-health-prediction",
            "models": {
                disease_key: disease["model_path"].exists()
                for disease_key, disease in DISEASE_CONFIG.items()
            },
        }
    )


@app.route("/api/predictions/recent")
@login_required
def api_recent_predictions():
    return jsonify({"predictions": fetch_recent_predictions(limit=20)})


@app.route("/api/predict/<disease_key>", methods=["POST"])
@login_required
def api_predict_disease(disease_key):
    disease = DISEASE_CONFIG.get(disease_key)
    if disease is None:
        return jsonify({"error": "Unknown disease key"}), 404

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON body required"}), 400

    try:
        values, input_snapshot = get_json_values(payload, disease["fields"])
        prediction, probability = run_prediction(disease_key, disease, values, input_snapshot)
    except KeyError as exc:
        return jsonify({"error": f"Missing field: {exc.args[0]}"}), 400
    except ValueError:
        return jsonify({"error": "Invalid field values"}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 400

    message = disease["positive_message"] if prediction == 1 else disease["negative_message"]
    return jsonify(
        {
            "disease": disease["name"],
            "prediction": prediction,
            "probability": probability,
            "message": message,
            "inputs": input_snapshot,
        }
    )


init_db()


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
